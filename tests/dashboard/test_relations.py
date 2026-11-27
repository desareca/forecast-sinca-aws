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
    icap_vs_series,
    pacf,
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


def test_pacf_de_ar1_se_corta_en_el_lag_1():
    # ACF teórica de un AR(1) con phi = 0.7: r_k = 0.7^k. Su PACF es 0.7 en el
    # lag 1 y 0 desde el lag 2.
    from sinca.dashboard.calc.relations import pacf_from_acf

    r = 0.7 ** np.arange(10)

    out = pacf_from_acf(r)

    assert out[0] == 1.0
    assert out[1] == pytest.approx(0.7)
    assert np.allclose(out[2:], 0.0, atol=1e-12)


def test_pacf_con_lag_1_igual_a_la_acf():
    index = pd.date_range("2025-01-01 00:00", periods=24 * 30, freq="h", tz=TZ)
    wide = pd.DataFrame({"estacion": "Nielol", "timestamp": index, "pm25": _series_values(index)})
    long = to_long(wide, ["pm25"])

    parcial = pacf(long, "Nielol|pm25", max_lag=48).set_index("lag")
    total = acf(long, "Nielol|pm25", max_lag=48).set_index("lag")

    assert list(parcial.index) == list(range(49))
    assert parcial.loc[1, "correlacion"] == pytest.approx(total.loc[1, "correlacion"])
    assert parcial.loc[0, "correlacion"] == 1.0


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


def test_spearman_detecta_una_relacion_monotona_no_lineal():
    index = pd.date_range("2025-01-01 00:00", periods=200, freq="h", tz=TZ)
    x = np.linspace(1.0, 10.0, len(index))
    wide = pd.DataFrame(
        {"estacion": "Nielol", "timestamp": index, "pm25": x, "pm10": np.exp(x)}
    )
    long = to_long(wide, ["pm25", "pm10"])

    pearson = series_correlation(long).loc["Nielol|pm25", "Nielol|pm10"]
    spearman = series_correlation(long, "spearman").loc["Nielol|pm25", "Nielol|pm10"]

    assert spearman == pytest.approx(1.0)
    assert pearson < 0.99


def test_metodo_desconocido_falla():
    index = pd.date_range("2025-01-01 00:00", periods=48, freq="h", tz=TZ)
    long = to_long(
        pd.DataFrame({"estacion": "Nielol", "timestamp": index, "pm25": 10.0})
    )

    with pytest.raises(ValueError):
        series_correlation(long, "kendall")


def test_icap_zona_entra_en_la_matriz_diaria():
    index = pd.date_range("2025-01-01 00:00", periods=24 * 20, freq="h", tz=TZ)
    dia = np.repeat(np.arange(20, dtype=float), 24)
    wide = pd.concat(
        [
            pd.DataFrame(
                {"estacion": estacion, "timestamp": index, "pm25": 40.0 + dia, "pm10": 60.0 + 2 * dia}
            )
            for estacion in ("Nielol", "Las Encinas")
        ],
        ignore_index=True,
    )

    out = icap_vs_series(wide)

    assert "ICAP_zona" in out.index
    assert "ICAP_zona" in out.columns
    assert out.loc["ICAP_zona", "ICAP_zona"] == pytest.approx(1.0)
    assert out.loc["Nielol|pm25", "Nielol|pm25"] == pytest.approx(1.0)
    assert set(out.index) == set(out.columns)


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


def test_daily_wide_exige_18_horas_por_dia():
    from sinca.dashboard.calc.relations import daily_wide

    completo = pd.date_range("2025-01-01 00:00", periods=24, freq="h", tz=TZ)
    corto = pd.date_range("2025-01-02 00:00", periods=17, freq="h", tz=TZ)
    wide = pd.concat(
        [
            pd.DataFrame({"estacion": "Nielol", "timestamp": completo, "pm25": 10.0, "pm10": 20.0}),
            pd.DataFrame({"estacion": "Nielol", "timestamp": corto, "pm25": 30.0, "pm10": 40.0}),
        ],
        ignore_index=True,
    )

    out = daily_wide(wide)

    assert len(out) == 1
    assert out.loc[0, "pm25"] == 10.0


def test_acf_diaria_con_periodo_semanal():
    index = pd.date_range("2025-01-01", periods=7 * 20)
    h = np.arange(len(index), dtype=float)
    wide = pd.DataFrame(
        {"estacion": "Nielol", "timestamp": index, "pm25": np.sin(2 * np.pi * h / 7.0)}
    )
    long = to_long(wide, ["pm25"])

    out = acf(long, "Nielol|pm25", max_lag=14, freq="D").set_index("lag")

    assert out.loc[7, "correlacion"] > 0.99
    assert out.loc[3, "correlacion"] < 0.5
