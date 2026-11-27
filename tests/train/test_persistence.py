"""Tests del modelo de persistencia (`sinca.train.persistence`)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sinca.train.persistence import (
    PREDICTION_COLUMN,
    hourly_series,
    persistence_prediction,
)

TZ = "America/Santiago"
START = pd.Timestamp("2025-05-10 00:00", tz=TZ)


def _values(hours: int = 72) -> pd.Series:
    index = pd.date_range(START, periods=hours, freq="h")
    return pd.Series(np.arange(float(hours)), index=index, name="pm25")


def test_prediccion_completa() -> None:
    values = _values()
    prediction = persistence_prediction(values)

    # Las primeras 23 horas no tienen la ventana completa.
    assert prediction.iloc[:23].isna().all()
    assert prediction.name == PREDICTION_COLUMN
    # La hora 23 promedia t=0..23.
    assert prediction.iloc[23] == np.mean(np.arange(0.0, 24.0))
    assert prediction.iloc[-1] == np.mean(np.arange(48.0, 72.0))
    assert prediction.notna().sum() == 72 - 23


def test_hueco_sin_prediccion() -> None:
    hueco_ts = pd.Timestamp("2025-05-11 06:00", tz=TZ)
    values = _values().drop(hueco_ts)
    prediction = persistence_prediction(values)

    hueco = int((hueco_ts - START) / pd.Timedelta(1, unit="h"))
    assert hueco == 30
    assert np.isnan(prediction.iloc[hueco])
    # La ventana que contiene el hueco no predice: 24 horas desde el hueco.
    assert prediction.iloc[hueco : hueco + 24].isna().all()
    assert not np.isnan(prediction.iloc[hueco - 1])
    assert not np.isnan(prediction.iloc[hueco + 24])


def test_hourly_series_rellena_la_grilla() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": [START, START + pd.Timedelta(3, unit="h")],
            "pm25": [10.0, 30.0],
        }
    )
    series = hourly_series(frame, "pm25")
    assert len(series) == 4
    assert series.iloc[0] == 10.0
    assert series.iloc[1:3].isna().all()
    assert series.iloc[3] == 30.0
