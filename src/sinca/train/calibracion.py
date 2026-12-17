"""Calibracion local de la salida `y = a + b*yhat` (D65, design 1 y 2).

Modulo puro (numpy y pandas, sin `torch`): pesos ponderados por episodio,
formula cerrada por serie, salida no negativa, actualizacion suave por epoca
y bloques de 2 semanas apartados del train cada ciclo de 14 semanas.

Los pesos usan `alpha = 0.02` (constante propia, no la de `metrics`).
"""
from __future__ import annotations

import numpy as np

# Constantes de la calibracion (design 1 y 2).
ALPHA = 0.02
EPOCAS_IDENTIDAD = 3
RHO = 0.3
B_MIN = 0.5
B_MAX = 2.0


# --- Formula de calibracion (design 1) ---------------------------------------
def pesos(y, umbral, alpha: float = ALPHA) -> np.ndarray:
    """Peso de cada fila: `1 + alpha * max(0, y - umbral)`."""
    y = np.asarray(y, dtype=float)
    return 1.0 + float(alpha) * np.maximum(0.0, y - np.asarray(umbral, dtype=float))


def ajustar(y, yhat, umbral, alpha: float = ALPHA) -> tuple[float, float]:
    """`(a, b)` de minimos cuadrados ponderados por serie (formula cerrada).

    Ignora las filas con `y` o `yhat` no finitos. Sin filas finitas, o con
    `yhat` constante, devuelve `(0, 1)`.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    yhat = np.asarray(yhat, dtype=float).reshape(-1)
    if y.shape != yhat.shape:
        raise ValueError("y y yhat deben tener el mismo largo")
    umbral = np.broadcast_to(np.asarray(umbral, dtype=float), y.shape)
    ok = np.isfinite(y) & np.isfinite(yhat)
    if not ok.any():
        return 0.0, 1.0
    y_ok = y[ok]
    yhat_ok = yhat[ok]
    w = pesos(y_ok, umbral[ok], alpha)
    suma = float(np.sum(w))
    if not np.isfinite(suma) or suma <= 0:
        return 0.0, 1.0
    yw = float(np.sum(w * y_ok) / suma)
    yhatw = float(np.sum(w * yhat_ok) / suma)
    dy = yhat_ok - yhatw
    den = float(np.sum(w * dy * dy))
    if not np.isfinite(den) or den <= 0:
        return 0.0, 1.0
    b = float(np.sum(w * dy * (y_ok - yw)) / den)
    a = yw - b * yhatw
    if not (np.isfinite(a) and np.isfinite(b)):
        return 0.0, 1.0
    return float(a), float(b)


def aplicar(yhat, a: float, b: float) -> np.ndarray:
    """Salida calibrada `max(0, a + b*yhat)` (los NaN se conservan)."""
    yhat = np.asarray(yhat, dtype=float)
    return np.maximum(0.0, float(a) + float(b) * yhat)


def actualizar(
    ab_vigente,
    ab_ajustado,
    epoca: int,
    n_inicial: int = EPOCAS_IDENTIDAD,
    rho: float = RHO,
    b_min: float = B_MIN,
    b_max: float = B_MAX,
) -> tuple[float, float]:
    """Actualizacion suave y acotada del par `(a, b)` por epoca.

    Las primeras `n_inicial` epocas (1..3) dejan `(0, 1)`; despues mezcla
    `x <- (1-rho)*x + rho*x_ajustado` y acota `b` a `[b_min, b_max]`.
    """
    if int(epoca) <= int(n_inicial):
        return 0.0, 1.0
    a_prev, b_prev = ab_vigente
    a_aj, b_aj = ab_ajustado
    a = (1.0 - rho) * float(a_prev) + rho * float(a_aj)
    b = (1.0 - rho) * float(b_prev) + rho * float(b_aj)
    b = min(max(b, float(b_min)), float(b_max))
    return float(a), float(b)
