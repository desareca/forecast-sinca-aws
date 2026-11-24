"""Tests de `dashboard/calc/relations.py` (design 6)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc import to_long
from sinca.dashboard.calc.relations import (
    acf,
    cross_correlation,
    feature_target_correlations,
    series_correlation,
)

TZ = "America/Santiago"


def _series_values(index: pd.DatetimeIndex) -> np.ndarray:
    h = np.arange(len(index), dtype=float)
    return np.sin(2 * np.pi * h / 24.0)


def test_acf_con_pico_en_24_horas():
    index = pd.date_range("2025-01-01 00:00", periods=24 * 30, freq="h", tz=TZ)
    wide = pd.DataFrame({"estacion": "Nielol", "timestamp": index, "pm25": _series_values(index)})
    long = to_long(wide, ["pm25"])

    out = acf(long, "Nielol|pm25").set_index("lag")

    assert out.loc[0, "correlacion"] == 1.0
    assert out.loc[24, "correlacion"] > 0.99
    assert out.loc[25, "correlacion"] < 0.99
    positivos = out[out.index > 0]
    assert np.isclose(out.loc[24, "correlacion"], positivos["correlacion"].max())
    assert int(positivos["correlacion"].idxmax()) % 24 == 0


def test_correlacion_cruzada_con_desfase_conocido():
    index = pd.date_range("2025-01-01 00:00", periods=500, freq="h", tz=TZ)
    h = np.arange(len(index), dtype=float)
    mp = pd.Series(
        np.sin(1.7 * h) + np.cos(0.31 * h) + 0.01 * h,
        index=index,
        name="mp",
    )
    driver = mp.shift(-3)  # driver(t) = MP(t + 3): el driver va 3 h adelante

    out = cross_correlation(mp, driver).set_index("lag")

    assert int(out["correlacion"].idxmax()) == 3
    assert out.loc[3, "correlacion"] > 0.99
    assert out.loc[3, "pares"] == 497


def test_matriz_simetrica_con_uno_en_la_diagonal():
    index = pd.date_range("2025-01-01 00:00", periods=200, freq="h", tz=TZ)
    h = np.arange(len(index), dtype=float)
    frames = []
    for factor, estacion in enumerate(["Nielol", "Las Encinas"], start=1):
        frames.append(
            pd.DataFrame(
                {
                    "estacion": estacion,
                    "timestamp": index,
                    "pm25": np.sin(h / (5.0 + factor)) + factor,
                    "pm10": np.cos(h / (7.0 + factor)) * factor,
                }
            )
        )
    long = to_long(pd.concat(frames, ignore_index=True))

    corr = series_correlation(long)

    assert list(corr.index) == sorted(corr.index)
    assert np.allclose(corr.to_numpy(), corr.to_numpy().T, equal_nan=True)
    assert np.allclose(np.diag(corr.to_numpy()), 1.0)


def test_correlacion_de_features_con_el_target_y_pares():
    index = pd.date_range("2025-01-01 00:00", periods=10, freq="h", tz=TZ)
    target = pd.Series(np.arange(10, dtype=float), index=index)
    features = pd.DataFrame(
        {
            "serie": ["Nielol|pm25"] * 10,
            "pollutant": ["pm25"] * 10,
            "target": target.to_numpy(),
            "lag_1h": target.to_numpy(),
            "lag_24h": target.to_numpy(),
        }
    )
    features.loc[0, "lag_24h"] = np.nan

    out = feature_target_correlations(features).set_index("feature")

    assert out.loc["lag_1h", "correlacion"] == pytest.approx(1.0)
    assert out.loc["lag_1h", "pares"] == 10
    assert out.loc["lag_24h", "pares"] == 9
