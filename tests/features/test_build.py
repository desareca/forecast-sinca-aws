"""Tests de features: base por estacion, lags y target (`sinca.features.build`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.features.build import (
    CALENDARIO_COLS,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    _station_base,
    build_features,
    calendar_features,
    holiday_dates,
)

TZ = "America/Santiago"


def _series(hours: int, values: np.ndarray | None = None, estacion: str = "Nielol") -> pd.DataFrame:
    index = pd.date_range(pd.Timestamp("2025-05-10 00:00", tz=TZ), periods=hours, freq="h")
    if values is None:
        values = np.arange(float(hours))
    return pd.DataFrame({"timestamp": index, "estacion": estacion, "pm10": values})



def _station(ts: list[str], estacion: str = "Nielol") -> pd.DataFrame:
    index = pd.DatetimeIndex([pd.Timestamp(t, tz=TZ) for t in ts])
    return pd.DataFrame({"timestamp": index, "estacion": estacion})


def _base(station: pd.DataFrame) -> pd.DataFrame:
    return _station_base(station, pd.Series(dtype=float), set())


def test_gec_window_bordes():
    ts = ["2025-03-31 12:00", "2025-04-01 12:00", "2025-09-15 12:00", "2025-09-16 12:00"]
    base = _base(_station(ts))

    got = [int(base.loc[pd.Timestamp(t, tz=TZ), "gec_window"]) for t in ts]
    assert got == [0, 1, 1, 0]


def test_is_holiday():
    station = _station(["2025-05-20 12:00", "2025-05-21 00:00", "2025-05-21 23:00"])
    feriados = pd.DataFrame({"fecha": [pd.Timestamp("2025-05-21").date()]})
    holiday_dates = set(pd.to_datetime(feriados["fecha"]).dt.date)
    base = _station_base(station, pd.Series(dtype=float), holiday_dates)

    assert base.loc[pd.Timestamp("2025-05-20 12:00", tz=TZ), "is_holiday"] == 0
    assert base.loc[pd.Timestamp("2025-05-21 00:00", tz=TZ), "is_holiday"] == 1
    assert base.loc[pd.Timestamp("2025-05-21 23:00", tz=TZ), "is_holiday"] == 1


def test_fourier_en_medianoche_utc():
    # 21:00 en Santiago (UTC-3) es 00:00 UTC: la armonica diaria vale sin=0, cos=1.
    base = _base(_station(["2025-01-01 21:00", "2025-01-01 22:00"]))

    midnight = base.loc[pd.Timestamp("2025-01-01 21:00", tz=TZ)]
    assert midnight["fourier_daily_sin"] == pytest.approx(0.0, abs=1e-9)
    assert midnight["fourier_daily_cos"] == pytest.approx(1.0)

    # Las demas armonicas usan las horas desde epoch (UTC), como la referencia.
    hours = pd.Timestamp("2025-01-02 00:00", tz="UTC").value / 3.6e12
    assert midnight["fourier_weekly_sin"] == pytest.approx(np.sin(2 * np.pi * hours / 168.0))
    assert midnight["fourier_annual_cos"] == pytest.approx(np.cos(2 * np.pi * hours / 8766.0))


def test_variable_meteo_ausente_en_nan():
    # Las Encinas no publica `glob`: la columna existe y queda en NaN.
    station = _station(["2025-05-10 00:00", "2025-05-11 00:00", "2025-05-12 00:00"], "Las Encinas")
    station["temp"] = [10.0, 11.0, 12.0]
    base = _station_base(station, pd.Series(dtype=float), set())

    assert set(FEATURE_COLUMNS) - {"lag_1h", "lag_24h", "lag_48h", "lag_72h", "lag_168h"} <= set(base.columns)
    assert base["met_glob_lag24"].isna().all()
    assert base["met_temp_lag24"].notna().any()


# --- Calendario factorizado (DMDc, design 3) ---------------------------------
def test_calendario_valores_conocidos():
    index = pd.DatetimeIndex(
        [
            pd.Timestamp("2025-05-21 06:00", tz="UTC"),
            pd.Timestamp("2025-08-10 12:00", tz="UTC"),
            pd.Timestamp("2025-03-31 12:00", tz="UTC"),
        ]
    )
    cal = calendar_features(index, {pd.Timestamp("2025-05-21").date()})

    assert list(cal.columns) == list(CALENDARIO_COLS)
    # 06:00 UTC: la armonica diaria vale sin=1, cos=0.
    assert cal["fourier_daily_sin"].iloc[0] == pytest.approx(1.0)
    assert cal["fourier_daily_cos"].iloc[0] == pytest.approx(0.0, abs=1e-9)
    # 12:00 UTC: sin=0, cos=-1.
    assert cal["fourier_daily_sin"].iloc[1] == pytest.approx(0.0, abs=1e-9)
    assert cal["fourier_daily_cos"].iloc[1] == pytest.approx(-1.0)
    assert cal["is_holiday"].tolist() == [1, 0, 0]
    assert cal["gec_window"].tolist() == [1, 1, 0]
    # 2025-05-21 es miercoles (dayofweek 2).
    assert cal["dow_sin"].iloc[0] == pytest.approx(np.sin(2 * np.pi * 2 / 7))
    assert cal["dow_cos"].iloc[0] == pytest.approx(np.cos(2 * np.pi * 2 / 7))


def test_calendario_factorizado_igual_a_build_features(sinca, open_meteo, feriados):
    out = build_features(sinca, open_meteo, feriados)
    serie = out[out["serie"] == "Nielol|pm10"]
    cal = calendar_features(pd.DatetimeIndex(serie["timestamp"]), holiday_dates(feriados))

    for column in CALENDARIO_COLS:
        assert np.allclose(
            cal[column].to_numpy(dtype=float), serie[column].to_numpy(dtype=float)
        )


# --- Lags y target -----------------------------------------------------------


def test_target_promedio_completo():
    values = np.arange(120.0)
    df = _series(120, values)
    out = build_features(df)

    row = out[out["timestamp"] == df["timestamp"].iloc[30]].iloc[0]
    assert row[TARGET_COLUMN] == pytest.approx(values[31:55].mean())


def test_hueco_dentro_de_la_ventana_sin_fila():
    values = np.arange(120.0)
    values[60] = np.nan
    df = _series(120, values)
    out = build_features(df)

    # `t = 55` promedia t+1 … t+24 = 56 … 79, que toca el hueco.
    assert df["timestamp"].iloc[55] not in set(out["timestamp"])
    # `t = 35` promedia 36 … 59: sin hueco.
    assert df["timestamp"].iloc[35] in set(out["timestamp"])


def test_lag_con_hueco_previo_es_nan():
    values = np.arange(120.0)
    values[30] = np.nan
    df = _series(120, values)
    out = build_features(df)

    at_54 = out[out["timestamp"] == df["timestamp"].iloc[54]].iloc[0]
    assert np.isnan(at_54["lag_24h"])
    at_31 = out[out["timestamp"] == df["timestamp"].iloc[31]].iloc[0]
    assert np.isnan(at_31["lag_1h"])
    # `lag_48h` en 54 mira la hora 6, que sí tiene dato.
    assert at_54["lag_48h"] == pytest.approx(values[6])


def test_build_features_sin_datos_lanza_valueerror():
    with pytest.raises(ValueError):
        build_features(pd.DataFrame())
    with pytest.raises(ValueError):
        build_features(None)


def test_columnas_y_orden():
    out = build_features(_series(72), pollutants=["pm10"])

    for column in (*FEATURE_COLUMNS, TARGET_COLUMN, "serie", "estacion", "pollutant", "timestamp"):
        assert column in out.columns
    assert list(out["serie"].unique()) == ["Nielol|pm10"]
    assert out["timestamp"].is_monotonic_increasing


def test_series_por_estacion_y_contaminante(sinca):
    out = build_features(sinca)

    assert sorted(out["serie"].unique()) == [
        "Las Encinas|pm10",
        "Las Encinas|pm25",
        "Nielol|pm10",
        "Nielol|pm25",
    ]
    encinas = out[out["estacion"] == "Las Encinas"]
    nielol = out[out["estacion"] == "Nielol"]
    assert encinas["met_glob_lag24"].isna().all()
    assert nielol["met_glob_lag24"].notna().any()
    assert encinas["met_temp_lag24"].notna().any()

