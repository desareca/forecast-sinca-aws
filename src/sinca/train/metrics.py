"""Metricas de evaluacion de una serie (D17).

Registro `nombre -> funcion` para agregar metricas sin tocar el resto. Cada
funcion recibe `(y_true, y_pred, umbral)` y devuelve un float; `n` (filas
evaluadas) va aparte, en `evaluate`.

`rmse_pond = sqrt(sum(w*e^2) / sum(w))` con `w = 1 + alpha*max(0, y - umbral)`;
`alpha = 1` y el umbral es el ancla ICAP 100 de `ingest.icap` (MP10 150,
MP2.5 50), de modo que los episodios pesan mas.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

from ..ingest.icap import ICAP_ANCHORS

ALPHA = 1.0
ICAP_EPISODIO = 100.0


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


def rmse(y_true, y_pred, umbral: float = float("nan")) -> float:
    y, pred = _valid(y_true, y_pred)
    if y.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((pred - y) ** 2)))


def rmse_pond(y_true, y_pred, umbral: float = float("nan")) -> float:
    y, pred = _valid(y_true, y_pred)
    if y.size == 0:
        return float("nan")
    weights = 1.0 + ALPHA * np.maximum(0.0, y - umbral)
    return float(np.sqrt(np.sum(weights * (pred - y) ** 2) / np.sum(weights)))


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


METRICS: dict[str, Callable[..., float]] = {
    "rmse": rmse,
    "rmse_pond": rmse_pond,
    "mae": mae,
    "sesgo": sesgo,
}


def evaluate(
    y_true, y_pred, pollutant: str
) -> tuple[dict[str, float], int]:
    """Metricas del registro y `n` de filas con real y predicho."""
    y, pred = _valid(y_true, y_pred)
    umbral = icap_threshold(pollutant)
    values = {name: function(y, pred, umbral) for name, function in METRICS.items()}
    return values, int(y.size)
