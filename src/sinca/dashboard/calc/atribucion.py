"""Atribución de las redes `rl-*` por gradientes integrados (design 2).

Para cada modelo visible (`<carpeta>` y `<carpeta>@x5`) se reparte el aporte de
cada grupo de entrada a cada una de las 6 salidas sobre las horas usables del
tramo `test`: senda recta de `(0, 0)` a `(x, c)` (media del train), 32 pasos
midpoint, red de cada una de las 3 semillas y promedio firmado de las semillas.
Los grupos son los de `dmd_shap`: MP por serie y grupo de retardo, meteo por
serie (sumando sus `m` retardos) y calendario por grupo.

`f_s(x, c)` es la predicción media de 24 h en µg/m³: encoder, 24 pasos
`z_k = A z_{k-1} + B c_{t+k}` y las 6 primeras salidas del decoder (las del
instante `t`), promediadas. Solo se calcula ese bloque del decoder.

Puro salvo la lectura de `validated/`, las redes del corte final y las
predicciones del test (guardia de reconstrucción).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn

from ...ingest.store import DATA_FILE, Store
from ...train import aedmd, dmd, dmdc, koopman_hp, zona_frame
from . import campaigns, dmd_shap, precalc

# Salidas de MP y horizonte de la predicción (media de 24 h).
SALIDAS = 6
HORIZONTE = aedmd.HORIZONTE
# Cuadratura de gradientes integrados (design 2).
PASOS = 32
BASE_TEXTO = "x=0, c=0 (media del train)"
METODO = "gradientes integrados"
# Semillas y corte final del precálculo.
SEMILLAS: tuple[int, ...] = (0, 1, 2)
CORTE_FINAL = 30
# Combos fijos por clave visible en Koopman HP.
COMBO_X1 = "x1_sigmoide"
COMBO_X5 = "x5_sigmoide"
# Modelos con redes del corte final.
FAMILIAS: tuple[str, ...] = ("ae_dmd", "koopman_hp")
# Guardias (design 2).
ATOL_RECON = 1e-3
MAX_COMPLETITUD_MEDIA = 1.0
MAX_COMPLETITUD_MAX = 3.0
# Tamaño de lote de la cuadratura (filas).
LOTE = 1024
# Artefactos que escribe el precálculo en `data/precalc/<clave>/`.
ATRIBUCION_FILE = "atribucion.parquet"
META_FILE = "atribucion.json"
ARCHIVOS: tuple[str, ...] = (ATRIBUCION_FILE, META_FILE)
# Predicciones del job por serie, según la clave visible.
PREDICCIONES = {False: "predictions.parquet", True: "predictions_x5.parquet"}


class GuardiaError(ValueError):
    """No se cumple una guardia de la atribución (reconstrucción o completitud)."""


@dataclass(frozen=True)
class Campana:
    """Lo que la campaña `rl-*` aporta a la atribución y a la dinámica."""

    clave: str
    carpeta: Path
    modelo: str
    combo: str | None
    h: int
    m: int
    retardos_meteo: int
    entradas: tuple[str, ...]
    meteo: tuple[str, ...]
    control: tuple[str, ...]
    x5: bool = False


@dataclass(frozen=True)
class Filas:
    """Horas usables del test, sus estados y el plan de grupos."""

    ventana: zona_frame.Ventana
    pos: np.ndarray
    x: np.ndarray
    c: np.ndarray | None
    salidas: tuple[str, ...]
    grupos: tuple[dmd_shap.Grupo, ...]
    indices: tuple[np.ndarray, ...]
    dim_x: int


def _tupla(valor) -> tuple[str, ...]:
    """Lista de strings; vacío si no es lista."""
    if not isinstance(valor, (list, tuple)):
        return ()
    return tuple(str(item) for item in valor)


def _params_zona(folder: Path) -> dict:
    """Documento de `zona/params.json`; `{}` si falta o no es legible."""
    path = folder / campaigns.ZONA_DIR / campaigns.PARAMS_FILE
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return doc if isinstance(doc, dict) else {}


def info_campana(directory: str | Path, clave: str) -> Campana:
    """Lee `zona/params.json` y arma la info de una clave visible `rl-*`.

    `h` y `m` salen de `params` (p. ej. 144 y 24/48); `entradas`, `meteo`,
    `control` y `retardos_meteo` de arriba, con `zona_info` de relleno. El combo
    de Koopman HP queda fijado por la clave: `x5_sigmoide` con `@x5`,
    `x1_sigmoide` sin él.
    """
    directory = Path(directory)
    clave = str(clave)
    base = campaigns.base_campana(clave)
    x5 = clave != base
    if x5 and not clave.endswith("@x5"):
        raise ValueError(f"clave desconocida: {clave!r} (se espera <carpeta> o <carpeta>@x5)")
    folder = directory / campaigns.TRAINING_DIR / base
    if not folder.is_dir():
        raise FileNotFoundError(f"sin carpeta de campaña: {base}")
    doc = _params_zona(folder)
    params = doc.get("params") if isinstance(doc.get("params"), dict) else {}
    modelo = campaigns.modelo(folder) or str(doc.get("modelo") or "")
    if modelo not in FAMILIAS:
        raise ValueError(f"{clave}: modelo {modelo!r} sin redes del corte final")
    zona = campaigns.zona_info(folder)
    h = params.get("h")
    if not isinstance(h, (int, float)) or not h:
        h = zona.h
    m = params.get("m")
    if not isinstance(m, (int, float)) or not m:
        m = zona.retardos_meteo
    if not h or not m:
        raise ValueError(f"{clave}: zona/params.json sin h o m")
    entradas = _tupla(params.get("entradas") or doc.get("entradas")) or zona.entradas
    meteo = _tupla(params.get("meteo") or doc.get("meteo")) or zona.meteo
    control = _tupla(params.get("control") or doc.get("control")) or zona.control
    retardos = params.get("retardos_meteo") or doc.get("retardos_meteo")
    if not isinstance(retardos, (int, float)) or not retardos:
        retardos = zona.retardos_meteo or int(m)
    combo = None
    if modelo == "koopman_hp":
        combo = COMBO_X5 if x5 else COMBO_X1
    return Campana(
        clave=clave,
        carpeta=folder,
        modelo=modelo,
        combo=combo,
        h=int(h),
        m=int(m),
        retardos_meteo=int(retardos),
        entradas=tuple(entradas),
        meteo=tuple(meteo),
        control=tuple(control),
        x5=x5,
    )


def archivo_red(campana: Campana, ventana: str, semilla: int) -> str:
    """Nombre del archivo de red del corte final para una ventana y semilla."""
    if campana.modelo == "koopman_hp":
        return koopman_hp.nombre_red_busqueda(
            ventana, campana.combo, semilla, CORTE_FINAL
        )
    return aedmd.nombre_red_ae(ventana, semilla, CORTE_FINAL)


def cargar_semilla(campana: Campana, ventana: str = "test", semilla: int = 0) -> dict:
    """Red del corte final de una semilla: `red`, `A`, `B` y `V_r` (o `None`).

    Koopman HP: `koopman_hp.cargar_red` (red, `dinamica.matriz()`, `B` y `V`).
    AE: `aedmd.cargar_red_ae` y `A`/`B` de `zona/operadores.npz`. Sin calendario
    en las entradas, `B` es `None`.
    """
    zona = campana.carpeta / campaigns.ZONA_DIR
    camino = zona / "redes" / archivo_red(campana, ventana, semilla)
    if not camino.is_file():
        raise FileNotFoundError(f"falta la red {archivo_red(campana, ventana, semilla)}")
    con_control = "calendario" in campana.entradas
    if campana.modelo == "koopman_hp":
        with camino.open("rb") as fh:
            doc = koopman_hp.cargar_red(fh)
        dinamica = doc["dinamica"]
        A = np.asarray(
            dinamica.matriz().detach().double().cpu().numpy(), dtype=float
        )
        B = None
        if con_control:
            B = np.asarray(
                dinamica.B.detach().double().cpu().numpy(), dtype=float
            )
        return {"red": doc["red"], "A": A, "B": B, "V": doc["V"]}
    with camino.open("rb") as fh:
        doc = aedmd.cargar_red_ae(fh)
    operadores = zona / campaigns.OPERADORES_FILE
    if not operadores.is_file():
        raise FileNotFoundError(f"falta zona/{campaigns.OPERADORES_FILE}")
    prefijo = f"{ventana}_s{int(semilla)}"
    with np.load(operadores) as data:
        if f"{prefijo}_A" not in data.files:
            raise KeyError(f"operadores.npz sin {prefijo}_A")
        A = np.asarray(data[f"{prefijo}_A"], dtype=float)
        B = None
        if con_control and f"{prefijo}_B" in data.files:
            B = np.asarray(data[f"{prefijo}_B"], dtype=float)
    return {"red": doc["red"], "A": A, "B": B, "V": None}


# --- Plan de grupos e IG ------------------------------------------------------
def plan_grupos(
    salidas: tuple[str, ...],
    h: int,
    m: int,
    meteo: tuple[str, ...],
    control_cols: tuple[str, ...],
    pasos_horizonte: int = HORIZONTE,
) -> tuple[tuple[dmd_shap.Grupo, ...], tuple[np.ndarray, ...], int]:
    """Grupos de `dmd_shap` e índices de cada grupo en el vector `[x ; c]`.

    `x` es el estado (MP `h·6` y meteo `m·5`, instante `t` primero); `c` son
    los `pasos_horizonte` controles aplanados `(k, columna)`. Los grupos MP
    son serie × grupo de retardo; meteo, un grupo por serie con sus `m`
    retardos; calendario, uno por nombre de `CALENDARIO_GRUPOS`.
    """
    h = int(h)
    m = int(m)
    mp = h * len(salidas)
    n_meteo = len(meteo)
    dim_x = mp + m * n_meteo
    grupos: list[dmd_shap.Grupo] = []
    indices: list[np.ndarray] = []
    n_sal = len(salidas)
    for ini, fin in dmd_shap.retardos(h):
        lags = np.arange(ini, min(fin, h - 1) + 1)
        for j, serie in enumerate(salidas):
            grupos.append(dmd_shap.Grupo(serie=serie, ini=ini, fin=fin))
            indices.append(lags * n_sal + j)
    if n_meteo and m > 0:
        lags = np.arange(m)
        for j, serie in enumerate(meteo):
            grupos.append(
                dmd_shap.Grupo(
                    serie=serie, ini=0, fin=m - 1, tipo=dmd_shap.TIPO_METEO
                )
            )
            indices.append(mp + lags * n_meteo + j)
    if control_cols:
        q = len(control_cols)
        columnas_grupo = dict(dmd_shap.CALENDARIO_GRUPOS)
        k = np.arange(int(pasos_horizonte))
        for grupo in dmd_shap.grupos_calendario(tuple(control_cols)):
            conocidas = columnas_grupo.get(grupo.serie, ())
            cols = [
                i for i, col in enumerate(control_cols) if col in conocidas
            ]
            if not cols:
                continue
            coords = (dim_x + k[:, None] * q + np.asarray(cols)[None, :]).ravel()
            grupos.append(grupo)
            indices.append(coords)
    return tuple(grupos), tuple(indices), dim_x


def filas_de(
    ventana: zona_frame.Ventana,
    h: int,
    m: int,
    salidas: tuple[str, ...],
    meteo: tuple[str, ...],
    control_cols: tuple[str, ...] = (),
) -> Filas:
    """Horas usables del tramo `test`, estados y control (como el job).

    Igual que `aedmd.predict_range_ae`: estado completo, fila `t` observada y,
    con calendario, los 24 controles `c_{t+k}` finitos.
    """
    h = int(h)
    m = int(m)
    grupos, indices, dim_x = plan_grupos(
        salidas, h, m, meteo, control_cols if ventana.c is not None else ()
    )
    ini, fin = ventana.tramos["test"]
    meteo_lo = m - 1 if ventana.meteo is not None else 0
    lo = max(ini, h - 1, meteo_lo)
    if lo > fin:
        vacio = np.empty(0, dtype=int)
        return Filas(
            ventana=ventana,
            pos=vacio,
            x=np.empty((0, dim_x)),
            c=(
                None
                if ventana.c is None
                else np.empty((0, HORIZONTE, ventana.c.shape[1]))
            ),
            salidas=tuple(salidas),
            grupos=grupos,
            indices=indices,
            dim_x=dim_x,
        )
    pos = np.arange(lo, fin + 1)
    states = dmdc.states_in(ventana, h, lo, fin, m)
    mask = dmd.state_mask(states, ventana.observado[lo : fin + 1])
    cseq = None
    if ventana.c is not None:
        c = np.asarray(ventana.c, dtype=float)
        cseq = np.full((len(pos), HORIZONTE, c.shape[1]), np.nan)
        for k in range(HORIZONTE):
            idx = pos + k
            ok = idx < len(c)
            cseq[ok, k] = c[idx[ok]]
        mask &= np.isfinite(cseq).all(axis=(1, 2))
    pos = pos[mask]
    x = states[mask]
    c = None if cseq is None else cseq[mask]
    return Filas(
        ventana=ventana,
        pos=pos,
        x=x,
        c=c,
        salidas=tuple(salidas),
        grupos=grupos,
        indices=indices,
        dim_x=dim_x,
    )


def preparar(
    directory: str | Path,
    campana: Campana,
    frames: dict | None = None,
) -> Filas:
    """Lee `validated/`, arma la ventana `test` y sus horas usables.

    `frames` comparte el `ZonaFrame` ya leído entre modelos con las mismas
    entradas (la meteo imputada se calcula una vez por ventana).
    """
    directory = Path(directory)
    zona = campana.carpeta / campaigns.ZONA_DIR
    meteo_test = None
    entradas = list(campana.entradas)
    camino = zona / campaigns.METEO_TEST_FILE
    if "meteo" in entradas and camino.is_file():
        meteo_test = pd.read_parquet(camino)
        entradas = [entrada for entrada in entradas if entrada != "meteo"]
    clave_frame = (tuple(entradas), meteo_test is not None)
    frame = None if frames is None else frames.get(clave_frame)
    if frame is None:
        frame = zona_frame.load(Store(str(directory)), entradas=entradas)
        if frames is not None:
            frames[clave_frame] = frame
    ventana = zona_frame.ventana_data(
        frame, campaigns.VENTANA_TEST, meteo=meteo_test
    )
    meteo_series = (
        tuple(meteo_test.columns)
        if meteo_test is not None
        else tuple(frame.meteo.columns if frame.meteo is not None else ())
    )
    control = (
        tuple(frame.calendario.columns) if frame.calendario is not None else ()
    )
    return filas_de(
        ventana,
        campana.h,
        campana.m,
        frame.slugs,
        meteo_series,
        control,
    )


def _decodificador(red) -> tuple[nn.Module | None, torch.Tensor, torch.Tensor | None]:
    """Capas previas y última capa recortada a las 6 primeras salidas."""
    dec = red.dec
    if isinstance(dec, nn.Linear):
        pre = None
        last = dec
    else:
        modulos = list(dec)
        pre = nn.Sequential(*modulos[:-1])
        last = modulos[-1]
    bias = None if last.bias is None else last.bias[:SALIDAS]
    return pre, last.weight[:SALIDAS], bias


def funcion_red(
    red,
    A: np.ndarray,
    B: np.ndarray | None,
    dim_x: int,
    desv: np.ndarray | None = None,
    media: np.ndarray | None = None,
    pasos_horizonte: int = HORIZONTE,
) -> Callable:
    """`f(x, c)` en µg/m³ de una red: media de 24 pasos y 6 salidas.

    Recibe un tensor `(n, dim_x + horizonte·q)` por fila `[x ; c aplanado]` y
    devuelve `(n, 6)`. Con `B`, cada paso suma `c_{t+k} Bᵀ`; el decoder solo
    calcula las 6 primeras salidas de la última capa.
    """
    dtype = torch.float32
    A_t = torch.as_tensor(np.asarray(A, dtype=float), dtype=dtype)
    B_t = None if B is None else torch.as_tensor(np.asarray(B, dtype=float), dtype=dtype)
    desv_t = (
        None
        if desv is None
        else torch.as_tensor(np.asarray(desv, dtype=float)[:SALIDAS], dtype=dtype)
    )
    media_t = (
        None
        if media is None
        else torch.as_tensor(np.asarray(media, dtype=float)[:SALIDAS], dtype=dtype)
    )
    pre, peso, bias = _decodificador(red)
    q = None if B_t is None else int(B_t.shape[1])
    pasos = int(pasos_horizonte)

    def dec6(z):
        h = z if pre is None else pre(z)
        return torch.nn.functional.linear(h, peso, bias)

    def func(z):
        x = z[:, :dim_x]
        zl = red.encode(x)
        acc = None
        if B_t is not None:
            c = z[:, dim_x:].reshape(-1, pasos, q)
            for k in range(pasos):
                zl = zl @ A_t.T + c[:, k] @ B_t.T
                val = dec6(zl)
                acc = val if acc is None else acc + val
        else:
            for _ in range(pasos):
                zl = zl @ A_t.T
                val = dec6(zl)
                acc = val if acc is None else acc + val
        out = acc / pasos
        if desv_t is not None:
            out = out * desv_t
        if media_t is not None:
            out = out + media_t
        return out

    return func


def evaluar(
    func, z: np.ndarray, lote: int = LOTE, dtype=torch.float32
) -> np.ndarray:
    """`func(z)` por lotes, en numpy float64 y sin gradiente."""
    z = np.asarray(z, dtype=float)
    if z.ndim != 2:
        raise ValueError("se espera una matriz (filas, coordenadas)")
    if len(z) == 0:
        with torch.no_grad():
            vacio = torch.zeros((1, z.shape[1]), dtype=dtype)
            salidas = func(vacio).shape[1]
        return np.zeros((0, salidas), dtype=float)
    partes: list[np.ndarray] = []
    with torch.no_grad():
        for ini in range(0, len(z), int(lote)):
            zb = torch.as_tensor(z[ini : ini + lote], dtype=dtype)
            partes.append(func(zb).to(torch.float64).cpu().numpy())
    return np.concatenate(partes, axis=0)


def integrados(
    func,
    z: np.ndarray,
    *,
    pasos: int = PASOS,
    lote: int = LOTE,
    salidas: int = SALIDAS,
    grupos: tuple[np.ndarray, ...] | None = None,
    dtype=torch.float32,
) -> tuple[np.ndarray, np.ndarray]:
    """Gradientes integrados de `func` en `z`, senda recta desde 0 y midpoint.

    Devuelve `(atribuciones, base)`: con `grupos`, `(n, salidas, grupos)`
    sumando las coordenadas de cada grupo; sin `grupos`, `(n, salidas, dim)`.
    Cada aporte es `z_j · (1/pasos) Σ_t ∂f/∂z_j(t·z)`; la base es `f(0)`.
    """
    z = np.asarray(z, dtype=float)
    if z.ndim != 2:
        raise ValueError("se espera una matriz (filas, coordenadas)")
    n, dim = z.shape
    n_grupos = dim if grupos is None else len(grupos)
    salida = np.zeros((n, int(salidas), n_grupos), dtype=float)
    base = evaluar(
        func, np.zeros((1, dim)), lote=1, dtype=dtype
    )[0]
    if n == 0 or pasos <= 0:
        return salida, base
    def fila(zr):
        return func(zr.unsqueeze(0))[0]

    jacobiano = torch.func.jacrev(fila)
    alfas = (np.arange(int(pasos), dtype=float) + 0.5) / float(pasos)
    for ini in range(0, n, int(lote)):
        zb = z[ini : ini + lote]
        acc = np.zeros_like(salida[ini : ini + lote])
        for alfa in alfas:
            punto = torch.as_tensor(alfa * zb, dtype=dtype)
            jac = torch.func.vmap(jacobiano)(punto)
            jac_np = jac.detach().to(torch.float64).cpu().numpy()
            contrib = jac_np * zb[:, None, :]
            if grupos is None:
                acc += contrib
            else:
                for g, idx in enumerate(grupos):
                    if len(idx):
                        acc[:, :, g] += contrib[:, :, idx].sum(axis=2)
        salida[ini : ini + lote] = acc / float(pasos)
    return salida, base


def error_completitud(
    atribucion: np.ndarray, base: np.ndarray, predicho: np.ndarray
) -> tuple[float, float]:
    """Error de completitud `|Σ grupos + f(0) − f(x)|`: medio y máximo."""
    suma = np.asarray(atribucion, dtype=float).sum(axis=2) + np.asarray(
        base, dtype=float
    )[None, :]
    error = np.abs(np.asarray(predicho, dtype=float) - suma)
    if not error.size:
        return 0.0, 0.0
    return float(error.mean()), float(error.max())


# --- Guardia de reconstrucción ------------------------------------------------
def reconstruccion(
    campana: Campana,
    filas: Filas,
    predicho: np.ndarray,
) -> float:
    """Diferencia máxima (µg/m³) contra `predictions*.parquet` del test.

    Compara la predicción del ensamble en las horas guardadas por el job (las
    que tienen target y `y_pred` finitos). Si la reconstrucción no cubre una
    hora guardada, falla.
    """
    archivo = PREDICCIONES[bool(campana.x5)]
    horas = filas.ventana.index[filas.pos]
    predicho = np.asarray(predicho, dtype=float)
    maximo = 0.0
    for i, salida in enumerate(filas.salidas):
        path = campana.carpeta / salida / archivo
        if not path.is_file():
            raise FileNotFoundError(f"falta {salida}/{archivo}")
        doc = pd.read_parquet(
            path, columns=["ventana", "tramo", "timestamp", "y_pred"]
        )
        doc = doc[(doc["ventana"] == "test") & (doc["tramo"] == "test")]
        index = pd.DatetimeIndex(pd.to_datetime(doc["timestamp"]))
        if index.duplicated().any():
            raise ValueError(f"{salida}/{archivo}: timestamps duplicados")
        faltan = index.difference(horas)
        if len(faltan):
            raise ValueError(
                f"{salida}/{archivo}: la reconstrucción no cubre {len(faltan)} horas"
            )
        propios = pd.Series(predicho[:, i], index=horas).reindex(index)
        valores = doc["y_pred"].to_numpy(dtype=float)
        our = propios.to_numpy(dtype=float)
        if not np.isfinite(our).all() or not np.isfinite(valores).all():
            raise ValueError(f"{salida}/{archivo}: valores no finitos")
        if len(valores):
            maximo = max(maximo, float(np.abs(our - valores).max()))
    return maximo


# --- Cálculo completo ---------------------------------------------------------
def calcular(
    directory: str | Path,
    clave: str,
    frames: dict | None = None,
) -> tuple[dmd_shap.Shap, dict]:
    """Atribución de una clave visible y el documento de `atribucion.json`.

    Guardias: la predicción del ensamble reproduce `predictions*.parquet` en el
    test (≤ 1e-3 µg/m³) y la completitud queda en medio ≤ 1 y máximo ≤ 3. Si
    alguna falla, lanza `GuardiaError` y no se escribe nada.
    """
    directory = Path(directory)
    campana = info_campana(directory, clave)
    filas = preparar(directory, campana, frames=frames)
    if filas.c is None:
        z = filas.x
    else:
        z = np.hstack([filas.x, filas.c.reshape(len(filas.x), -1)])
    desv = np.asarray(filas.ventana.desv, dtype=float)[:SALIDAS]
    media = np.asarray(filas.ventana.media, dtype=float)[:SALIDAS]
    funciones = []
    for semilla in SEMILLAS:
        red = cargar_semilla(campana, semilla=semilla)
        if filas.c is not None and red["B"] is None:
            raise ValueError(
                f"{clave}: hay calendario pero la red s{semilla} no trae B"
            )
        B = None if filas.c is None else red["B"]
        funciones.append(
            funcion_red(
                red["red"], red["A"], B, filas.dim_x, desv=desv, media=media
            )
        )
    predicho = np.mean([evaluar(func, z) for func in funciones], axis=0)
    recon = reconstruccion(campana, filas, predicho)
    if recon > ATOL_RECON:
        raise GuardiaError(
            f"reconstrucción del test difiere en {recon:.4f} µg/m³ "
            f"(tope {ATOL_RECON})"
        )
    atribuciones = []
    bases = []
    for func in funciones:
        atribucion, base = integrados(func, z, grupos=filas.indices)
        atribuciones.append(atribucion)
        bases.append(base)
    attr = np.mean(atribuciones, axis=0)
    base = np.mean(bases, axis=0)
    medio, maximo = error_completitud(attr, base, predicho)
    if medio > MAX_COMPLETITUD_MEDIA or maximo > MAX_COMPLETITUD_MAX:
        raise GuardiaError(
            f"completitud fuera de tolerancia (medio {medio:.3f}, "
            f"máximo {maximo:.3f} µg/m³)"
        )
    shap = dmd_shap.Shap(
        campana=campana.clave,
        horas=filas.ventana.index[filas.pos],
        shap=attr,
        media=base,
        desv=desv,
        predicho=predicho,
        grupos=filas.grupos,
        salidas=filas.salidas,
        target=np.asarray(filas.ventana.target, dtype=float)[filas.pos],
    )
    meta = {
        "metodo": METODO,
        "pasos": PASOS,
        "base": BASE_TEXTO,
        "horas": int(len(filas.pos)),
        "semillas": list(SEMILLAS),
        "error_completitud_medio": medio,
        "error_completitud_max": maximo,
        "recon_max": float(recon),
    }
    return shap, meta


def fuentes(directory: str | Path, clave: str) -> dict:
    """Huellas de las fuentes del precálculo de una clave visible.

    `campaign.json`, `zona/params.json`, `zona/operadores.npz` (si existe), las
    redes del test usadas y `validated/`.
    """
    directory = Path(directory)
    campana = info_campana(directory, clave)
    zona = campana.carpeta / campaigns.ZONA_DIR
    rutas: dict[str, Path] = {
        "campaign.json": campana.carpeta / "campaign.json",
        "params": zona / campaigns.PARAMS_FILE,
        "operadores": zona / campaigns.OPERADORES_FILE,
    }
    for semilla in SEMILLAS:
        nombre = archivo_red(campana, campaigns.VENTANA_TEST, semilla)
        rutas[f"red_{semilla}"] = zona / "redes" / nombre
    store = Store(str(directory))
    for key in store.list("validated/"):
        if key.endswith(DATA_FILE):
            rutas[key] = directory / key
    return precalc.fuentes(directory, rutas)
