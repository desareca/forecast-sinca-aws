"""SHAP exacto del DMD lineal sobre la ventana `test` (design 2).

La predicción es `z = V[:6]·(P·x̃_t + Σ_{j=0}^{23} Q_j·c_{t+j})`, con
`x̃ = Vᵀx`, `P` y `Q_j` de `dmdc.rollout_regressors` (la misma función del
job). Es lineal, así que cada grupo aporta de forma exacta:
- **Estado** (MP y meteo): `A = V·(V[:6]·P)ᵀ` (D×6). Aporte del grupo `g` a
  la salida `k` = `desv_k · (x_g · A_gk)`.
- **Calendario:** `R_j = V[:6]·Q_j` (6×6). Aporte del grupo `g` =
  `desv_k · Σ_j Σ_{m∈g} c_{t+j,m}·R_j[k,m]`.
El valor base es el estado 0 y `c` = 0 en z-score (la media del train de la
ventana): Σ SHAP + media = `predicho` sin aproximación (D36).

Grupos: MP (`serie × retardo` 0-5, 6-23, 24-47, 48-71, 72-95, 96-119 y 120-143 h;
los que no existen con `h` menor se recortan), meteo (uno por serie, sumando
sus `m` retardos, `retardos_meteo` de `zona/params.json`; 24 si falta) y
calendario (hora, día de la semana, feriado y GEC, por
nombre en `control`). El estado apila las 6 series con la hora `t` primero, así
que la columna `j` de MP es `lag * 6 + serie`.

Lee `data/validated/` con el `Store`, el código del job (`zona_frame`,
`ventana_data`) y la normalización de `operadores.npz`; no escribe nada.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ...ingest.store import Store
from ...train import dmd, dmdc, partition, zona_frame
from .campaigns import METEO_TEST_FILE, OPERADORES_FILE, zona_info

# Grupos de retardo (horas), del estado más reciente al más viejo (design 2).
RETARDOS: tuple[tuple[int, int], ...] = (
    (0, 5),
    (6, 23),
    (24, 47),
    (48, 71),
    (72, 95),
    (96, 119),
    (120, 143),
)

# Entradas que este SHAP sabe repartir; las demás campañas se avisan (design 4).
ENTRADAS_SOPORTADAS: tuple[str, ...] = ("meteo", "calendario")

# Tipos de grupo, en el orden de la matriz.
TIPO_MP = "mp"
TIPO_METEO = "meteo"
TIPO_CALENDARIO = "calendario"

# Grupos de calendario, por nombre de columna en el control (design 2).
CALENDARIO_GRUPOS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("hora", ("fourier_daily_sin", "fourier_daily_cos")),
    ("día de la semana", ("dow_sin", "dow_cos")),
    ("feriado", ("is_holiday",)),
    ("GEC", ("gec_window",)),
)

# Tolerancia de la guardia de calce (design 3).
ATOL_CALCE = 1e-6


@dataclass(frozen=True)
class Grupo:
    """Un grupo de aportes: tipo, serie de entrada y rango de retardos."""

    serie: str
    ini: int
    fin: int
    tipo: str = TIPO_MP

    @property
    def nombre(self) -> str:
        if self.tipo == TIPO_CALENDARIO:
            return self.serie
        return f"{self.serie} {self.ini}-{self.fin} h"


@dataclass(frozen=True)
class Shap:
    """Descomposición del test: aportes por grupo, media y `y_pred`."""

    campana: str
    horas: pd.DatetimeIndex
    shap: np.ndarray  # (horas, salidas, grupos)
    media: np.ndarray  # (salidas,)
    desv: np.ndarray  # (salidas,)
    predicho: np.ndarray  # (horas, salidas), predicción sobre las mismas filas
    grupos: tuple[Grupo, ...]
    salidas: tuple[str, ...]
    target: np.ndarray | None = None  # (horas, salidas), target de la ventana

    def suma(self) -> np.ndarray:
        """Σ SHAP de los grupos + media; debe igualar `predicho`."""
        return self.shap.sum(axis=2) + self.media


def retardos(h: int) -> tuple[tuple[int, int], ...]:
    """Grupos de retardo que existen con `h` retardos."""
    return tuple((ini, fin) for ini, fin in RETARDOS if ini < int(h))


def grupos(salidas: tuple[str, ...], h: int) -> tuple[Grupo, ...]:
    """Grupos MP en el orden de la matriz: por retardo y, dentro, por serie."""
    return tuple(
        Grupo(serie=serie, ini=ini, fin=fin)
        for ini, fin in retardos(h)
        for serie in salidas
    )


def grupos_calendario(control: tuple[str, ...]) -> tuple[Grupo, ...]:
    """Grupos de calendario por nombre en `control`, en el orden del design."""
    return tuple(
        Grupo(serie=nombre, ini=0, fin=0, tipo=TIPO_CALENDARIO)
        for nombre, columnas in CALENDARIO_GRUPOS
        if any(columna in control for columna in columnas)
    )


def grupos_meteo(
    meteo: tuple[str, ...], m: int | None = None
) -> tuple[Grupo, ...]:
    """Un grupo por serie de meteo, sumando sus `m` retardos."""
    m = dmdc.METEO_DELAYS if m is None else int(m)
    return tuple(
        Grupo(serie=serie, ini=0, fin=m - 1, tipo=TIPO_METEO) for serie in meteo
    )


def matriz_aporte(
    K: np.ndarray, U: np.ndarray, salidas: int, steps: int = dmd.STEPS
) -> np.ndarray:
    """`A = U @ (U[:salidas] · P)^T`, de forma (dim, salidas).

    `P` sale de `dmdc.rollout_regressors` (la del job), así que la suma de los
    grupos no depende de la aproximación de `dmd.operator_sum`.
    """
    K = np.asarray(K, dtype=float)
    U = np.asarray(U, dtype=float)
    P, _ = dmdc.rollout_regressors(K, None, steps)
    return U @ (U[: int(salidas)] @ P).T


def shap_grupos(
    estados: np.ndarray, aporte: np.ndarray, desv: np.ndarray, h: int
) -> np.ndarray:
    """Aporte de cada grupo MP a cada salida, `(filas, salidas, grupos)`.

    `estados` va en z-score `(filas, h * series)` y `aporte` es la matriz de
    `matriz_aporte`; el aporte sale en µg/m³ (multiplicado por `desv`).
    """
    estados = np.asarray(estados, dtype=float)
    aporte = np.asarray(aporte, dtype=float)
    desv = np.asarray(desv, dtype=float)
    filas, dim = estados.shape
    series = aporte.shape[1]
    h = int(h)
    if dim != h * series or aporte.shape[0] != h * series:
        raise ValueError("estados y aporte no calzan con h y las series")

    bloques = estados.reshape(filas, h, series)
    matriz = aporte.reshape(h, series, series)
    partes: list[np.ndarray] = []
    for ini, fin in retardos(h):
        for serie in range(series):
            parte = np.einsum(
                "nl,lk->nk", bloques[:, ini : fin + 1, serie], matriz[ini : fin + 1, serie, :]
            )
            partes.append(parte * desv)
    if not partes:
        return np.zeros((filas, series, 0))
    return np.stack(partes, axis=2)


def shap_meteo(
    estados: np.ndarray,
    aporte: np.ndarray,
    desv: np.ndarray,
    h: int,
    series: int,
    m: int | None = None,
) -> np.ndarray:
    """Aporte de cada grupo de meteo, `(filas, salidas, n_meteo)`.

    El estado aumentado va `[MP h*series ; meteo m*n_meteo]`; cada grupo suma
    sus `m` retardos. El aporte sale en µg/m³ (multiplicado por `desv`).
    """
    m = dmdc.METEO_DELAYS if m is None else int(m)
    estados = np.asarray(estados, dtype=float)
    aporte = np.asarray(aporte, dtype=float)
    desv = np.asarray(desv, dtype=float)
    filas = estados.shape[0]
    mp = int(h) * int(series)
    ancho = estados.shape[1] - mp
    if ancho <= 0 or ancho % m:
        return np.zeros((filas, len(desv), 0))

    n_meteo = ancho // m
    bloque = estados[:, mp:].reshape(filas, m, n_meteo)
    matriz = aporte[mp:].reshape(m, n_meteo, aporte.shape[1])
    partes: list[np.ndarray] = []
    for k in range(n_meteo):
        parte = np.einsum("nl,lk->nk", bloque[:, :, k], matriz[:, k, :])
        partes.append(parte * desv)
    return np.stack(partes, axis=2)


def shap_calendario(
    control: np.ndarray,
    R: list[np.ndarray],
    desv: np.ndarray,
    columnas: tuple[str, ...],
) -> np.ndarray:
    """Aporte de cada grupo de calendario, `(filas, salidas, grupos)`.

    `control` cubre las mismas filas que el estado más `steps-1` horas al final
    (fila `i+j` es `c_{t+j}`) y `R_j = V[:salidas]·Q_j`. El aporte sale en
    µg/m³ y es relativo a `c` = 0 (media del train).
    """
    control = np.asarray(control, dtype=float)
    desv = np.asarray(desv, dtype=float)
    filas = len(control) - len(R) + 1
    if filas <= 0:
        return np.zeros((0, len(desv), 0))
    partes: list[np.ndarray] = []
    for _, grupo in CALENDARIO_GRUPOS:
        columnas_grupo = [
            columnas.index(columna) for columna in grupo if columna in columnas
        ]
        if not columnas_grupo:
            continue
        aporte = np.zeros((filas, len(desv)))
        for j, Rj in enumerate(R):
            bloque = control[j : j + filas][:, columnas_grupo]
            aporte += bloque @ Rj[:, columnas_grupo].T
        partes.append(aporte * desv)
    if not partes:
        return np.zeros((filas, len(desv), 0))
    return np.stack(partes, axis=2)


# --- Agregados de importancia (design 5) --------------------------------------
APORTES_COLUMNS: tuple[str, ...] = (
    "salida",
    "entrada",
    "tipo",
    "ini",
    "fin",
    "retardo",
    "valor",
    "pct",
)
ENTRADA_COLUMNS: tuple[str, ...] = ("salida", "entrada", "valor", "pct")
RETARDO_COLUMNS: tuple[str, ...] = ("salida", "ini", "fin", "retardo", "valor", "pct")
PROPIA_COLUMNS: tuple[str, ...] = (
    "salida",
    "propia",
    "otras",
    "pct_propia",
    "pct_otras",
)


def _retardo(ini: int, fin: int) -> str:
    return f"{ini}-{fin} h"


def aportes(shap: Shap) -> pd.DataFrame:
    """`mean|SHAP|` por salida, serie de entrada y grupo de retardo.

    `valor` va en µg/m³ (promedio de los aportes absolutos sobre las horas) y
    `pct` sobre el total de la salida: suma 100 por salida, meteo y calendario
    incluidos.
    """
    if shap.shap.size == 0 or not shap.grupos:
        return pd.DataFrame(columns=list(APORTES_COLUMNS))
    medio = np.abs(np.asarray(shap.shap, dtype=float)).mean(axis=0)
    total = medio.sum(axis=1)
    filas: list[dict] = []
    for i, salida in enumerate(shap.salidas):
        for j, grupo in enumerate(shap.grupos):
            valor = float(medio[i, j])
            filas.append(
                {
                    "salida": str(salida),
                    "entrada": str(grupo.serie),
                    "tipo": str(grupo.tipo),
                    "ini": int(grupo.ini),
                    "fin": int(grupo.fin),
                    "retardo": (
                        grupo.serie
                        if grupo.tipo == TIPO_CALENDARIO
                        else _retardo(grupo.ini, grupo.fin)
                    ),
                    "valor": valor,
                    "pct": 100.0 * valor / float(total[i]) if total[i] > 0 else 0.0,
                }
            )
    return pd.DataFrame(filas, columns=list(APORTES_COLUMNS))


def por_entrada(tabla: pd.DataFrame) -> pd.DataFrame:
    """Aporte por salida y serie de entrada, sumando los retardos."""
    if tabla.empty:
        return pd.DataFrame(columns=list(ENTRADA_COLUMNS))
    out = tabla.groupby(["salida", "entrada"], sort=False, as_index=False)[
        ["valor", "pct"]
    ].sum()
    return out[list(ENTRADA_COLUMNS)].reset_index(drop=True)


def _solo_mp(tabla: pd.DataFrame) -> pd.DataFrame:
    """Filas de MP; el resto (meteo y calendario) no tiene serie propia."""
    if tabla.empty or "tipo" not in tabla.columns:
        return tabla
    return tabla[tabla["tipo"] == TIPO_MP]


def por_retardo(tabla: pd.DataFrame) -> pd.DataFrame:
    """Aporte por salida y grupo de retardo, sumando las series de MP.

    El `pct` es sobre el total de la salida (sin reescalar): con meteo o
    calendario, MP suma menos de 100.
    """
    mp = _solo_mp(tabla)
    if mp.empty:
        return pd.DataFrame(columns=list(RETARDO_COLUMNS))
    out = mp.groupby(
        ["salida", "ini", "fin", "retardo"], sort=False, as_index=False
    )[["valor", "pct"]].sum()
    return out[list(RETARDO_COLUMNS)].reset_index(drop=True)


def propia_vs_otras(tabla: pd.DataFrame) -> pd.DataFrame:
    """Aporte de la serie propia frente a las otras cinco, solo sobre MP."""
    mp = _solo_mp(tabla)
    if mp.empty:
        return pd.DataFrame(columns=list(PROPIA_COLUMNS))
    filas: list[dict] = []
    for salida, grupo in mp.groupby("salida", sort=False):
        propia = grupo[grupo["entrada"] == salida]
        otras = grupo[grupo["entrada"] != salida]
        filas.append(
            {
                "salida": str(salida),
                "propia": float(propia["valor"].sum()),
                "otras": float(otras["valor"].sum()),
                "pct_propia": float(propia["pct"].sum()),
                "pct_otras": float(otras["pct"].sum()),
            }
        )
    return pd.DataFrame(filas, columns=list(PROPIA_COLUMNS))


def reparto(tabla: pd.DataFrame) -> pd.Series:
    """Aporte absoluto por tipo de entrada (%), sobre el total de la tabla."""
    if tabla.empty:
        return pd.Series(dtype=float)
    total = float(tabla["valor"].sum())
    suma = tabla.groupby("tipo", sort=False)["valor"].sum()
    if total <= 0:
        return suma * 0.0
    return 100.0 * suma / total


def _opcional(data, nombre: str) -> np.ndarray | None:
    """Array de `operadores.npz` o `None` si la campaña no lo trae."""
    return np.asarray(data[nombre], dtype=float) if nombre in data.files else None


def _validar_calce(
    media: np.ndarray,
    desv: np.ndarray,
    cmedia: np.ndarray | None,
    cdesv: np.ndarray | None,
    ventana: "zona_frame.Ventana",
) -> None:
    """`validated/` debe dar las mismas cifras que `operadores.npz` (design 3).

    Detecta datos locales distintos de los del entrenamiento: si la media o la
    desviación de MP (o la del control) no calzan, el SHAP no sumaría a
    `y_pred` del job.
    """
    if not (
        np.allclose(media, ventana.media, rtol=0, atol=ATOL_CALCE)
        and np.allclose(desv, ventana.desv, rtol=0, atol=ATOL_CALCE)
    ):
        raise ValueError("validated/ cambió desde el entrenamiento")
    if cmedia is None or ventana.c_media is None:
        return
    if not (
        np.allclose(cmedia, ventana.c_media, rtol=0, atol=ATOL_CALCE)
        and np.allclose(cdesv, ventana.c_desv, rtol=0, atol=ATOL_CALCE)
    ):
        raise ValueError("validated/ cambió desde el entrenamiento")


def cargar(
    store: Store,
    zona_dir: str | Path,
    campana: str = "",
    frame: zona_frame.ZonaFrame | None = None,
) -> Shap:
    """Lee `validated/` y `operadores.npz` y arma el SHAP del test.

    Con `frame`, usa ese `ZonaFrame` ya leído (el script de precálculo lo
    comparte con el empuje y la meteo imputada se calcula una vez por ventana).
    """
    zona_dir = Path(zona_dir)
    info = zona_info(zona_dir.parent)
    no_soportadas = [
        entrada for entrada in info.entradas if entrada not in ENTRADAS_SOPORTADAS
    ]
    if no_soportadas:
        raise ValueError(
            "SHAP sin soporte para las entradas: "
            + ", ".join(no_soportadas)
            + " (design 4)"
        )
    nombre = partition.TEST_WINDOW
    m = int(info.retardos_meteo)
    with np.load(zona_dir / OPERADORES_FILE) as data:
        K = np.asarray(data[f"{nombre}_K"], dtype=float)
        U = np.asarray(data[f"{nombre}_U"], dtype=float)
        media = np.asarray(data[f"{nombre}_media"], dtype=float)
        desv = np.asarray(data[f"{nombre}_desv"], dtype=float)
        B = _opcional(data, f"{nombre}_B")
        cmedia = _opcional(data, f"{nombre}_cmedia")
        cdesv = _opcional(data, f"{nombre}_cdesv")

    if int(info.dim_estado) != int(U.shape[0]):
        raise ValueError(
            f"dim_estado de zona/params.json ({info.dim_estado}) no calza con "
            f"U de operadores.npz ({U.shape[0]})"
        )

    meteo_test = None
    camino_meteo = zona_dir / METEO_TEST_FILE
    if "meteo" in info.entradas and camino_meteo.is_file():
        meteo_test = pd.read_parquet(camino_meteo)
        entradas_frame = [e for e in info.entradas if e != "meteo"]
    else:
        entradas_frame = list(info.entradas)
    if frame is None:
        frame = zona_frame.load(store, entradas=entradas_frame)
    ventana = zona_frame.ventana_data(frame, nombre, meteo=meteo_test)
    series = len(media)
    if frame.values.shape[1] != series:
        raise ValueError("operadores.npz no calza con las series de validated/")
    _validar_calce(media, desv, cmedia, cdesv, ventana)

    salidas = frame.slugs
    meteo_series = (
        tuple(meteo_test.columns)
        if meteo_test is not None
        else (() if frame.meteo is None else tuple(frame.meteo.columns))
    )
    meteo = 0 if ventana.meteo is None else m * ventana.meteo.shape[1]
    h = int(info.h) if info.h > 0 else max(int(U.shape[0] - meteo) // series, 0)

    grupos_totales = list(grupos(salidas, h))
    if ventana.meteo is not None:
        grupos_totales += list(grupos_meteo(meteo_series, m))
    if ventana.c is not None:
        grupos_totales += list(
            grupos_calendario(tuple(frame.calendario.columns))
        )

    meteo_lo = m - 1 if ventana.meteo is not None else 0
    ini, fin = ventana.tramos["test"]
    lo = max(ini, h - 1, meteo_lo)
    if lo > fin:
        estados = np.empty((0, h * series))
        horas = frame.index[:0]
        target = np.empty((0, series))
        shap = np.zeros((0, series, len(grupos_totales)))
        predicho = np.empty((0, series))
    else:
        estados = dmdc.states_in(ventana, h, lo, fin, m)
        mask = dmd.state_mask(
            estados, frame.observado.to_numpy(dtype=bool)[lo : fin + 1]
        )
        horas = frame.index[lo : fin + 1][mask]
        target = frame.targets.to_numpy(dtype=float)[lo : fin + 1][mask]
        estados = estados[mask]

        aporte = matriz_aporte(K, U, series)
        mp = h * series
        partes = [shap_grupos(estados[:, :mp], aporte[:mp], desv, h)]
        if ventana.meteo is not None:
            partes.append(shap_meteo(estados, aporte, desv, h, series, m))
        if ventana.c is not None and B is not None:
            _, Q = dmdc.rollout_regressors(K, B)
            R = [U[:series] @ Qj for Qj in Q]
            control = ventana.c[lo : fin + 1 + dmd.STEPS - 1]
            partes.append(
                shap_calendario(
                    control, R, desv, tuple(frame.calendario.columns)
                )[mask]
            )
        shap = np.concatenate(partes, axis=2)

        predicho = dmdc.predict_range(ventana, K, B, U, h, ini, fin, m=m)[
            lo - ini : fin - ini + 1
        ][mask]

    return Shap(
        campana=campana,
        horas=horas,
        shap=shap,
        media=media,
        desv=desv,
        predicho=predicho,
        grupos=tuple(grupos_totales),
        salidas=salidas,
        target=target,
    )


# --- Guardado y lectura del precálculo (design 8) -----------------------------
def _cadenas(valores) -> np.ndarray:
    """Array de strings sin objetos (npz sin pickle)."""
    return np.array([str(valor) for valor in valores], dtype=str)


def guardar(shap: Shap, destino) -> None:
    """Guarda el `Shap` en un `.npz` sin pickle (lo escribe el precálculo).

    `destino` es una ruta o un archivo abierto; `target` solo va si existe.
    """
    arrays: dict[str, np.ndarray] = {
        "campana": _cadenas([shap.campana]),
        "horas": np.asarray(shap.horas.asi8, dtype=np.int64),
        "tz": _cadenas(["" if shap.horas.tz is None else str(shap.horas.tz)]),
        "shap": np.asarray(shap.shap, dtype=float),
        "media": np.asarray(shap.media, dtype=float),
        "desv": np.asarray(shap.desv, dtype=float),
        "predicho": np.asarray(shap.predicho, dtype=float),
        "salidas": _cadenas(shap.salidas),
        "grupos_serie": _cadenas([grupo.serie for grupo in shap.grupos]),
        "grupos_ini": np.array([grupo.ini for grupo in shap.grupos], dtype=np.int64),
        "grupos_fin": np.array([grupo.fin for grupo in shap.grupos], dtype=np.int64),
        "grupos_tipo": _cadenas([grupo.tipo for grupo in shap.grupos]),
    }
    if shap.target is not None:
        arrays["target"] = np.asarray(shap.target, dtype=float)
    np.savez(destino, **arrays)


def leer(origen) -> Shap:
    """Reconstruye el `Shap` guardado por `guardar`."""
    with np.load(origen) as data:
        tz = str(data["tz"][0]) or None
        horas = pd.DatetimeIndex(pd.to_datetime(data["horas"], utc=True))
        if tz is not None:
            horas = horas.tz_convert(tz)
        grupos = tuple(
            Grupo(
                serie=str(data["grupos_serie"][i]),
                ini=int(data["grupos_ini"][i]),
                fin=int(data["grupos_fin"][i]),
                tipo=str(data["grupos_tipo"][i]),
            )
            for i in range(len(data["grupos_serie"]))
        )
        target = np.asarray(data["target"], dtype=float) if "target" in data.files else None
        return Shap(
            campana=str(data["campana"][0]),
            horas=horas,
            shap=np.asarray(data["shap"], dtype=float),
            media=np.asarray(data["media"], dtype=float),
            desv=np.asarray(data["desv"], dtype=float),
            predicho=np.asarray(data["predicho"], dtype=float),
            grupos=grupos,
            salidas=tuple(str(valor) for valor in data["salidas"]),
            target=target,
        )
