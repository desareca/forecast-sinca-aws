"""Metricas de evaluacion de una serie (D17, D21).

Registro `nombre -> funcion` para agregar metricas sin tocar el resto. Cada
funcion recibe `(y_true, y_pred, umbral)` y devuelve un float; `n` va aparte,
en `evaluate` (filas evaluadas, o filas con pico en las metricas de picos).

`rmse_pond = sqrt(sum(w*e^2) / sum(w))` con `w = 1 + alpha*max(0, y - umbral)`;
`alpha = 1` y el umbral es el ancla ICAP 100 de `ingest.icap` (MP10 150,
MP2.5 50), de modo que los episodios pesan mas. `rmse_picos` y `sesgo_picos`
solo miran las filas con `y > umbral` (estricto).
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..ingest.icap import ICAP_ANCHORS

ALPHA = 1.0
ICAP_EPISODIO = 100.0

# Metricas que solo evalúan las horas con pico (`y > umbral`).
PEAK_METRICS: tuple[str, ...] = ("rmse_picos", "sesgo_picos")


def icap_threshold(pollutant: str) -> float:
    """Concentracion del ancla ICAP 100 (umbral de episodio) del contaminante."""
    for concentration, icap in ICAP_ANCHORS[pollutant]:
        if icap == ICAP_EPISODIO:
            return concentration
    raise KeyError(f"Sin ancla ICAP {ICAP_EPISODIO:g} para {pollutant}")


def _valid(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    return y_true[mask], y_pred[mask]


def _peaks(y_true, y_pred, umbral: float) -> tuple[np.ndarray, np.ndarray]:
    y, pred = _valid(y_true, y_pred)
    if np.isnan(umbral):
        return y[:0], pred[:0]
    mask = y > umbral
    return y[mask], pred[mask]


def weights(y, umbral: float) -> np.ndarray:
    """Peso de cada fila en `rmse_pond`: `1 + alpha*max(0, y - umbral)`."""
    y = np.asarray(y, dtype=float)
    return 1.0 + ALPHA * np.maximum(0.0, y - umbral)


def rmse(y_true, y_pred, umbral: float = float("nan")) -> float:
    y, pred = _valid(y_true, y_pred)
    if y.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def rmse_pond(y_true, y_pred, umbral: float = float("nan")) -> float:
    y, pred = _valid(y_true, y_pred)
    if y.size == 0:
        return float("nan")
    w = weights(y, umbral)
    return float(np.sqrt(np.sum(w * (pred - y) ** 2) / np.sum(w)))


def mae(y_true, y_pred, umbral: float = float("nan")) -> float:
    y, pred = _valid(y_true, y_pred)
    if y.size == 0:
        return float("nan")
    return float(np.mean(np.abs(pred - y)))


def sesgo(y_true, y_pred, umbral: float = float("nan")) -> float:
    y, pred = _valid(y_true, y_pred)
    if y.size == 0:
        return float("nan")
    return float(np.mean(pred - y))


def rmse_picos(y_true, y_pred, umbral: float = float("nan")) -> float:
    y, pred = _peaks(y_true, y_pred, umbral)
    if y.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def sesgo_picos(y_true, y_pred, umbral: float = float("nan")) -> float:
    y, pred = _peaks(y_true, y_pred, umbral)
    if y.size == 0:
        return float("nan")
    return float(np.mean(pred - y))


METRICS: dict[str, Callable[..., float]] = {
    "rmse": rmse,
    "rmse_pond": rmse_pond,
    "mae": mae,
    "sesgo": sesgo,
    "rmse_picos": rmse_picos,
    "sesgo_picos": sesgo_picos,
}


def evaluate(
    y_true, y_pred, pollutant: str
) -> dict[str, tuple[float, int]]:
    """`{metrica: (valor, n)}` con el `n` propio de cada metrica."""
    y, pred = _valid(y_true, y_pred)
    umbral = icap_threshold(pollutant)
    result: dict[str, tuple[float, int]] = {}
    for name, function in METRICS.items():
        value = function(y, pred, umbral)
        if name in PEAK_METRICS:
            n = 0 if np.isnan(umbral) else int(np.sum(y > umbral))
        else:
            n = int(y.size)
        result[name] = (value, n)
    return result
