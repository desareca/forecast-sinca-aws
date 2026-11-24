"""Paridad con la referencia (`forecast-sinca-aws-ref`, solo lectura).

Los valores esperados se calcularon una vez con `build_features` de la
referencia sobre el mismo fixture sintetico (14 dias, 2 estaciones, con un
hueco de 3 h en Nielol). No se importa la referencia.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.features.build import FEATURE_COLUMNS, TARGET_COLUMN, build_features

TZ = "America/Santiago"

# Filas por serie en la referencia.
EXPECTED_ROWS = {
    "Las Encinas|pm10": 289,
    "Las Encinas|pm25": 289,
    "Nielol|pm10": 263,
    "Nielol|pm25": 263,
}

# 2025-05-16 12:00: features comunes a las 4 series.
EXPECTED_BASE = {
    "met_temp_lag24": 14.304136545397116,
    "met_rhum_lag24": 61.08792639938563,
    "met_pres_lag24": 1002.0,
    "met_wspd_lag24": 1.704479793338661,
    "blh": 300.000000000001,
    "blh_lag24": 299.99999999999955,
    "is_holiday": 0,
    "gec_window": 1,
    "dow_sin": -0.433883739117558,
    "dow_cos": -0.9009688679024191,
    "fourier_daily_sin": -0.8660254037861232,
    "fourier_daily_cos": -0.49999999999708217,
    "fourier_weekly_sin": 0.9972037971812161,
    "fourier_weekly_cos": 0.07473009358594429,
    "fourier_annual_sin": 0.7197877684229246,
    "fourier_annual_cos": -0.6941941863979748,
}

# 2025-05-16 12:00: lags propios, met_glob_lag24 (NaN en Las Encinas) y target.
EXPECTED_SERIE = {
    "Las Encinas|pm10": {
        "lag_1h": 13.58427342688046,
        "lag_24h": 12.163446768374769,
        "lag_48h": 12.183446768374788,
        "lag_72h": 12.203446768374787,
        "lag_168h": np.nan,
        "met_glob_lag24": np.nan,
        TARGET_COLUMN: 15.040833333333332,
    },
    "Las Encinas|pm25": {
        "lag_1h": 9.045276180410081,
        "lag_24h": 8.059999999999992,
        "lag_48h": 8.030000000000003,
        "lag_72h": 8.000000000000004,
        "lag_168h": np.nan,
        "met_glob_lag24": np.nan,
        TARGET_COLUMN: 8.031249999999998,
    },
    "Nielol|pm10": {
        "lag_1h": 13.58427342688046,
        "lag_24h": 12.163446768374769,
        "lag_48h": 12.183446768374788,
        "lag_72h": 12.203446768374787,
        "lag_168h": np.nan,
        "met_glob_lag24": 694.5148446827634,
        TARGET_COLUMN: 15.040833333333333,
    },
    "Nielol|pm25": {
        "lag_1h": 9.045276180410081,
        "lag_24h": 8.059999999999992,
        "lag_48h": 8.030000000000003,
        "lag_72h": 8.000000000000004,
        "lag_168h": np.nan,
        "met_glob_lag24": 694.5148446827634,
        TARGET_COLUMN: 8.031249999999998,
    },
}

# (serie, timestamp) -> target.
EXPECTED_TARGETS = {
    ("Las Encinas|pm10", "2025-05-11 00:00"): 15.038333333333334,
    ("Las Encinas|pm10", "2025-05-21 23:00"): 15.039999999999997,
    ("Las Encinas|pm25", "2025-05-11 00:00"): 8.0325,
    ("Las Encinas|pm25", "2025-05-21 23:00"): 8.02875,
    ("Nielol|pm10", "2025-05-11 00:00"): 15.038333333333334,
    ("Nielol|pm10", "2025-05-21 23:00"): 15.04,
    ("Nielol|pm25", "2025-05-11 00:00"): 8.0325,
    ("Nielol|pm25", "2025-05-21 23:00"): 8.02875,
}


def _row(out: pd.DataFrame, serie: str, ts: str) -> pd.Series:
    mask = (out["serie"] == serie) & (out["timestamp"] == pd.Timestamp(ts, tz=TZ))
    return out[mask].iloc[0]


def _assert_value(got, expected, label: str) -> None:
    if isinstance(expected, float) and np.isnan(expected):
        assert np.isnan(got), f"{label}: se esperaba NaN y vino {got}"
    else:
        assert got == pytest.approx(expected, rel=1e-9, abs=1e-12), label


def test_filas_por_serie(sinca, open_meteo, feriados):
    out = build_features(sinca, open_meteo, feriados)

    assert out.groupby("serie").size().to_dict() == EXPECTED_ROWS
    assert set(FEATURE_COLUMNS) <= set(out.columns)


def test_features_completas(sinca, open_meteo, feriados):
    out = build_features(sinca, open_meteo, feriados)

    for serie, expected in EXPECTED_SERIE.items():
        row = _row(out, serie, "2025-05-16 12:00")
        for column, value in {**EXPECTED_BASE, **expected}.items():
            _assert_value(row[column], value, f"{serie}/{column}")


def test_targets(sinca, open_meteo, feriados):
    out = build_features(sinca, open_meteo, feriados)

    for (serie, ts), expected in EXPECTED_TARGETS.items():
        row = _row(out, serie, ts)
        _assert_value(row[TARGET_COLUMN], expected, f"{serie}/{TARGET_COLUMN}/{ts}")
