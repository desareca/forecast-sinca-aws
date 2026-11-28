"""Modelo de persistencia: `y_hat(t) = mean(y(t-23) ... y(t))`.

Sobre la grilla horaria completa: si falta alguna de las 24 horas de la
ventana, no hay prediccion (la fila no se evalua). No hay ajuste.
"""
from __future__ import annotations

import pandas as pd

WINDOW_HOURS = 24
PREDICTION_COLUMN = "y_pred"


def hourly_grid(index: pd.DatetimeIndex, freq: str = "h") -> pd.DatetimeIndex:
    """Grilla horaria continua entre el primer y el ultimo timestamp."""
    if len(index) == 0:
        return index
    return pd.date_range(index.min(), index.max(), freq=freq, tz=index.tz)


def hourly_series(
    frame: pd.DataFrame, column: str, timestamp: str = "timestamp"
) -> pd.Series:
    """Serie de una columna reindexada a la grilla horaria (huecos en NaN)."""
    if frame is None or frame.empty:
        return pd.Series(dtype=float)
    values = (
        frame[[timestamp, column]]
        .dropna(subset=[timestamp])
        .drop_duplicates(timestamp, keep="last")
        .sort_values(timestamp)
        .set_index(timestamp)[column]
        .astype(float)
    )
    return values.reindex(hourly_grid(values.index))


def persistence_prediction(
    values: pd.Series, hours: int = WINDOW_HOURS
) -> pd.Series:
    """Promedio de las ultimas `hours` horas de la grilla (24 completas)."""
    values = values.sort_index().astype(float)
    regular = values.reindex(hourly_grid(values.index))
    prediction = regular.rolling(hours, min_periods=hours).mean()
    return prediction.rename(PREDICTION_COLUMN)


def window_predictions(
    prediction: pd.Series, table: pd.DataFrame
) -> dict[tuple[str, str], pd.Series]:
    """Recorta una prediccion unica a cada `(ventana, tramo)` de la particion.

    `ref` queda fuera: el runner lo recorta del bloque `test`.
    """
    result: dict[tuple[str, str], pd.Series] = {}
    for row in table.itertuples(index=False):
        if row.tramo == "ref":
            continue
        result[(row.ventana, row.tramo)] = prediction.loc[
            (prediction.index >= row.ini) & (prediction.index <= row.fin)
        ]
    return result
