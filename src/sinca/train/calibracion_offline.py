"""Calibracion offline sin reentrenar (D67, design 2-4).

Nucleo puro (numpy y pandas, sin `torch`): ajusta y aplica V0 y V2+V4+V1
por (ventana, serie) con `calibracion.py`.
"""
from __future__ import annotations

import numpy as np

from . import calibracion, config

ALPHA = calibracion.ALPHA
SERIES: tuple[str, ...] = config.ALL_SERIES


# --- Ajuste y aplicacion (design 2) ------------------------------------------
def ajustar_v0(y, yhat, umbral, alpha: float = ALPHA) -> tuple[float, float, int]:
    """`(a, b, n)` de V0; `n` cuenta las filas finitas de `y` y `yhat`."""
    y = np.asarray(y, dtype=float).reshape(-1)
    yhat = np.asarray(yhat, dtype=float).reshape(-1)
    n = int(np.sum(np.isfinite(y) & np.isfinite(yhat)))
    a, b = calibracion.ajustar(y, yhat, umbral, alpha)
    return float(a), float(b), n


def aplicar_v0(yhat, a: float, b: float) -> np.ndarray:
    """V0 con recorte `max(0, a + b*yhat)`."""
    return calibracion.aplicar(yhat, a, b)


def ajustar_v241(
    y,
    yhat,
    x_t,
    umbral,
    mask_gec,
    alpha: float = ALPHA,
) -> tuple[float, float, float, int]:
    """`(a, b, c, n)` de V2+V4+V1; `n` cuenta las filas finitas de `y` y `yhat`."""
    y = np.asarray(y, dtype=float).reshape(-1)
    yhat = np.asarray(yhat, dtype=float).reshape(-1)
    n = int(np.sum(np.isfinite(y) & np.isfinite(yhat)))
    a, b, c = calibracion.ajustar_v241(y, yhat, x_t, umbral, mask_gec, alpha)
    return float(a), float(b), float(c), n


def aplicar_v241(
    yhat,
    x_t,
    umbral,
    mask_gec,
    a: float,
    b: float,
    c: float,
) -> np.ndarray:
    """V2+V4+V1 con recorte `max(0, ·)` despues de aplicar."""
    salida = calibracion.aplicar_v241(yhat, x_t, umbral, mask_gec, a, b, c)
    return np.maximum(0.0, salida)
