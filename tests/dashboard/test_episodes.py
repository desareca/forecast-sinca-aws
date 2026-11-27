"""Tests de `dashboard/calc/episodes.py` (design 6-7)."""
from __future__ import annotations

import pandas as pd

from sinca.dashboard.calc.episodes import (
    daily_icap,
    episode_counts,
    episode_origin_counts,
    hours_weight_kpi,
    mean_weight_fraction,
    origin_counts,
    weekly_calendar,
    zone_icap,
)

TZ = "America/Santiago"


def _day(start: str, hours: int, estacion: str = "Nielol", pm25: float = 50.0) -> pd.DataFrame:
    index = pd.date_range(pd.Timestamp(start, tz=TZ), periods=hours, freq="h")
    return pd.DataFrame({"estacion": estacion, "timestamp": index, "pm25": pm25})


def test_17_horas_no_aportan_y_18_si():
    df = pd.concat(
        [
            _day("2025-01-01 00:00", 24),
            _day("2025-01-02 00:00", 18),
            _day("2025-01-03 00:00", 17),
        ],
        ignore_index=True,
    )

    daily = daily_icap(df, ["pm25"]).set_index("fecha")

    assert list(daily.index) == [
        pd.Timestamp("2025-01-01"),
        pd.Timestamp("2025-01-02"),
    ]
    assert daily.loc[pd.Timestamp("2025-01-01"), "horas"] == 24
    assert daily.loc[pd.Timestamp("2025-01-02"), "horas"] == 18
    assert daily.loc[pd.Timestamp("2025-01-01"), "icap"] == 100.0


def test_maximo_entre_series_con_origen():
    nielol = _day("2025-01-01 00:00", 24, "Nielol", 50.0)
    encinas = _day("2025-01-01 00:00", 24, "Las Encinas", 60.0)
    zone = zone_icap(daily_icap(pd.concat([nielol, encinas], ignore_index=True), ["pm25"]))

    row = zone.iloc[0]
    assert row["icap_zona"] > 100.0
    assert row["serie"] == "Las Encinas|pm25"
    assert row["estacion"] == "Las Encinas"
    assert row["pollutant"] == "pm25"


def test_conteo_por_anio_y_tramo():
    zone = pd.DataFrame(
        {
            "fecha": pd.to_datetime(
                ["2024-06-01", "2024-06-02", "2025-06-01", "2025-06-02", "2025-06-03"]
            ),
            "icap_zona": [150.0, 250.0, 50.0, 350.0, 550.0],
            "serie": ["a|pm25"] * 5,
            "estacion": ["Nielol"] * 5,
            "pollutant": ["pm25"] * 5,
        }
    )

    counts = episode_counts(zone).set_index(["anio", "tramo"])["dias"]

    assert counts.loc[(2024, 100)] == 2
    assert counts.loc[(2025, 100)] == 2
    assert counts.loc[(2024, 200)] == 1
    assert counts.loc[(2025, 200)] == 2
    assert counts.loc[(2024, 300)] == 0
    assert counts.loc[(2025, 300)] == 2
    assert counts.loc[(2025, 500)] == 1


def test_origen_y_calendario():
    zone = pd.DataFrame(
        {
            "fecha": pd.to_datetime(["2025-06-02", "2025-06-03"]),
            "icap_zona": [150.0, 80.0],
            "serie": ["Las Encinas|pm25", "Nielol|pm25"],
            "estacion": ["Las Encinas", "Nielol"],
            "pollutant": ["pm25", "pm25"],
        }
    )

    origen = origin_counts(zone).set_index("serie")["dias"]
    calendario = weekly_calendar(zone)

    assert origen["Las Encinas|pm25"] == 1
    assert origen["Nielol|pm25"] == 1
    episodios = dict(zip(calendario["dia_semana"], calendario["episodio"]))
    assert episodios == {"lun": 1, "mar": 0}
    assert set(calendario["dia_semana"]) == {"lun", "mar"}


def test_origen_por_anio_y_tramo():
    zone = pd.DataFrame(
        {
            "fecha": pd.to_datetime(
                ["2024-06-01", "2024-06-02", "2025-06-01", "2025-06-02"]
            ),
            "icap_zona": [150.0, 250.0, 350.0, 50.0],
            "serie": ["a|pm25", "b|pm25", "a|pm25", "b|pm25"],
            "estacion": ["Nielol", "Las Encinas", "Nielol", "Las Encinas"],
            "pollutant": ["pm25"] * 4,
        }
    )

    counts = episode_origin_counts(zone, tramos=(100, 200, 300)).set_index(
        ["anio", "tramo", "serie"]
    )["dias"]

    assert counts.loc[(2024, 100, "a|pm25")] == 1
    assert counts.loc[(2024, 100, "b|pm25")] == 1
    assert counts.loc[(2024, 200, "b|pm25")] == 1
    assert counts.loc[(2024, 200, "a|pm25")] == 0
    assert counts.loc[(2025, 100, "a|pm25")] == 1
    assert counts.loc[(2025, 300, "a|pm25")] == 1
    assert counts.loc[(2025, 300, "b|pm25")] == 0


def test_horas_con_peso_mayor_que_1():
    features = pd.DataFrame(
        {
            "serie": ["Nielol|pm10"] * 100,
            "pollutant": ["pm10"] * 100,
            "target": [200.0] * 10 + [100.0] * 90,
        }
    )

    kpi = hours_weight_kpi(features)

    assert kpi["filas"].iloc[0] == 100
    assert kpi["sobre_umbral"].iloc[0] == 10
    assert kpi["fraccion"].iloc[0] == 0.1
    assert mean_weight_fraction(features) == 0.1
