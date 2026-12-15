"""Medicion de rho del DMDc (design 3-8, D62).

Funciones puras sobre arreglos (sin `torch`, sin leer disco ni S3):

- rollout reducido con control una sola vez hasta k = 24, guardando los pasos
  de `K_PASOS`;
- estado completo `x_hat = U x~` y medidas por fila `num` y `quieto` en las
  dos versiones: estado completo y bloque MP (6 primeras columnas, instante
  `t`);
- seleccion de filas y zona GEC / fuera por la hora local de `t`;
- agregacion por (ventana, tramo, k, zona, version), rho = sqrt(sum num /
  sum quieto), mediana entre ventanas y regla D62.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import dmd, gec

# Pasos que se guardan del rollout (design 3) y pasos de la regla D62.
K_PASOS: tuple[int, ...] = (1, 4, 8, 12, 16, 20, 24)
K_REGLA: tuple[int, ...] = (4, 8, 12, 16, 20, 24)
MAX_K = max(K_PASOS)
MP_SERIES = 6
VERSIONES: tuple[str, ...] = ("completo", "mp")
ZONAS: tuple[str, ...] = (gec.ZONA_GEC, gec.ZONA_FUERA)

# Veredictos de D62 (design 8).
VEREDICTO_SIGUE = "Koopman sigue"
VEREDICTO_CIERRA = "se cierra la linea Koopman"
VEREDICTO_PARADA = "parada y consulta"

CLAVES_SUMAS: tuple[str, ...] = ("ventana", "tramo", "k", "zona", "version")
COLUMNAS_SUMAS: tuple[str, ...] = (*CLAVES_SUMAS, "num", "quieto", "n")
CLAVES_VENTANA: tuple[str, ...] = ("campana", "ventana", "tramo", "k", "version")
CLAVES_MEDIANA: tuple[str, ...] = ("campana", "tramo", "k", "version")


# --- Rollout y medidas por fila (design 3 y 5) -------------------------------
def control_pasos(
    control: np.ndarray | None, posiciones: np.ndarray, pasos: int = MAX_K
) -> np.ndarray | None:
    """Control `(n, pasos, q)` con `c_{t+j}` en la columna `j`; NaN fuera de rango."""
    if control is None:
        return None
    control = np.asarray(control, dtype=float)
    if control.ndim == 1:
        control = control[:, None]
    pos = np.asarray(posiciones, dtype=int)
    idx = pos[:, None] + np.arange(int(pasos))[None, :]
    ok = (idx >= 0) & (idx < len(control))
    out = np.full((len(pos), int(pasos), control.shape[1]), np.nan)
    out[ok] = control[idx[ok]]
    return out


def rollout(
    states: np.ndarray,
    K: np.ndarray,
    U: np.ndarray,
    B: np.ndarray | None = None,
    control: np.ndarray | None = None,
    pasos: tuple[int, ...] | list[int] = K_PASOS,
) -> dict[int, np.ndarray]:
    """Rollout reducido `x~_k = K x~_{k-1} + B c_{k-1}`, en un solo avance.

    `states` es `(n, dim)`; `K` `(r, r)`; `U` `(dim, r)`; `B` `(r, q)` o `None`;
    `control` `(n, max_k, q)` con `c_{t+j}` en la columna `j`. Devuelve
    `{k: x_hat}` con `x_hat = U x~_k` `(n, dim)` solo para los `k` pedidos.
    """
    states = np.asarray(states, dtype=float)
    K = np.asarray(K, dtype=float)
    U = np.asarray(U, dtype=float)
    if B is not None:
        B = np.asarray(B, dtype=float)
        if control is None:
            raise ValueError("con B se necesita el control")
        control = np.asarray(control, dtype=float)

    pasos_pedidos = tuple(int(k) for k in pasos)
    if not pasos_pedidos:
        return {}
    max_paso = max(pasos_pedidos)
    guardar = set(pasos_pedidos)

    reducido = states @ U
    salida: dict[int, np.ndarray] = {}
    for k in range(1, max_paso + 1):
        reducido = reducido @ K.T
        if B is not None:
            reducido = reducido + control[:, k - 1] @ B.T
        if k in guardar:
            salida[k] = reducido @ U.T
    return salida


def medidas(
    x_t: np.ndarray,
    x_hat: np.ndarray,
    x_futuro: np.ndarray,
    mp_series: int = MP_SERIES,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """`num` y `quieto` por fila en estado completo y bloque MP.

    Estado completo sobre todas las columnas; bloque MP sobre las
    `mp_series` primeras (instante `t`, design 5).
    """
    x_t = np.asarray(x_t, dtype=float)
    x_hat = np.asarray(x_hat, dtype=float)
    x_futuro = np.asarray(x_futuro, dtype=float)
    mp = int(mp_series)
    return {
        "completo": (
            ((x_hat - x_futuro) ** 2).sum(axis=1),
            ((x_t - x_futuro) ** 2).sum(axis=1),
        ),
        "mp": (
            ((x_hat[:, :mp] - x_futuro[:, :mp]) ** 2).sum(axis=1),
            ((x_t[:, :mp] - x_futuro[:, :mp]) ** 2).sum(axis=1),
        ),
    }


# --- Seleccion de filas y zona (design 4) ------------------------------------
def mascara_filas(
    t_pos: np.ndarray,
    lo: int,
    fin: int,
    k: int,
    estado_t: np.ndarray,
    estado_tk: np.ndarray,
    observado_t: np.ndarray,
    observado_tk: np.ndarray,
    real_mp_tk: np.ndarray,
    control: np.ndarray | None = None,
) -> np.ndarray:
    """Filas que entran para un `k` (design 4).

    `t` en `[lo, fin - k]`; estado completo finito y observado en `t` y `t+k`;
    control de `t .. t+k-1` finito (si hay `control` `(n, >=k, q)` o
    `(n, >=k)`); real de MP en `t+k` finito.
    """
    t_pos = np.asarray(t_pos, dtype=int)
    k = int(k)
    ok = (t_pos >= int(lo)) & (t_pos <= int(fin) - k)
    ok &= dmd.state_mask(estado_t, observado_t)
    ok &= dmd.state_mask(estado_tk, observado_tk)
    if control is not None:
        ctrl = np.asarray(control, dtype=float)
        if ctrl.ndim == 2:
            ctrl = ctrl[:, :, None]
        if ctrl.shape[1] < k:
            raise ValueError(f"control con {ctrl.shape[1]} pasos; se piden {k}")
        ok &= np.isfinite(ctrl[:, :k]).all(axis=(1, 2))
    real_mp_tk = np.asarray(real_mp_tk, dtype=float)
    ok &= np.isfinite(real_mp_tk).all(axis=1)
    return ok


def zona_de(timestamps) -> np.ndarray:
    """Zona de cada fila por la hora local de `t`: `gec` o `fuera` (D50)."""
    return np.where(gec.zone_mask(timestamps), gec.ZONA_GEC, gec.ZONA_FUERA)


