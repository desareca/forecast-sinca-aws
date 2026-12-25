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

from typing import Callable

import numpy as np
import torch
from torch import nn

from ...train import aedmd
from . import dmd_shap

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
