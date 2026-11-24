"""Tests de `dashboard/calc/quality.py` (design 6)."""
from __future__ import annotations

import pandas as pd

from sinca.dashboard.calc.quality import (
    monthly_completeness,
    quarantine_matrix,
    series_summary,
    target_gaps,
)

TZ = "America/Santiago"


def _sinca(start: str, end: str, estacion: str = "Nielol", missing=()) -> pd.DataFrame:
    index = pd.date_range(pd.Timestamp(start, tz=TZ), pd.Timestamp(end, tz=TZ), freq="h")
    df = pd.DataFrame(
        {"estacion": estacion, "timestamp": index, "pm25": 10.0, "pm10": 20.0}
    )
    return df[~df["timestamp"].isin(list(missing))].reset_index(drop=True)


def _horas(start: str, periods: int) -> list[pd.Timestamp]:
    index = pd.date_range(pd.Timestamp(start, tz=TZ), periods=periods, freq="h")
    return index.tolist()


def _row(summary: pd.DataFrame, serie: str) -> pd.Series:
    return summary[summary["serie"] == serie].iloc[0]


def test_completitud_con_hueco_de_5_horas():
    df = _sinca("2025-01-01 00:00", "2025-01-31 23:00", missing=_horas("2025-01-10 10:00", 5))

    row = _row(series_summary(df), "Nielol|pm25")

    assert row["horas_esperadas"] == 744
    assert row["horas_con_dato"] == 739
    assert row["completitud"] == 739 / 744
    assert row["primera"] == pd.Timestamp("2025-01-01 00:00", tz=TZ)
    assert row["ultima"] == pd.Timestamp("2025-01-31 23:00", tz=TZ)


def test_mes_con_completitud_parcial():
    df = _sinca("2025-01-01 00:00", "2025-02-28 23:00", missing=_horas("2025-02-05 00:00", 48))

    monthly = monthly_completeness(df).set_index(["serie", "mes"])
    serie = monthly.loc["Nielol|pm25"]

    enero = serie.loc[pd.Period("2025-01", freq="M")]
    febrero = serie.loc[pd.Period("2025-02", freq="M")]
    assert enero["completitud"] == 1.0
    assert febrero["horas_esperadas"] == 672
    assert febrero["horas_con_dato"] == 624
    assert febrero["completitud"] == 624 / 672


def test_huecos_del_target():
    features = _sinca("2025-01-01 00:00", "2025-01-31 23:00", missing=_horas("2025-01-10 10:00", 5))
    features = features.assign(serie="Nielol|pm25", target=1.0)

    gaps = target_gaps(features)

    assert len(gaps) == 1
    gap = gaps.iloc[0]
    assert gap["serie"] == "Nielol|pm25"
    assert gap["inicio"] == pd.Timestamp("2025-01-10 10:00", tz=TZ)
    assert gap["fin"] == pd.Timestamp("2025-01-10 14:00", tz=TZ)
    assert gap["horas"] == 5


def test_cuarentenas_por_motivo_y_estacion():
    df = _sinca("2025-01-01 00:00", "2025-01-31 23:00")
    quarantine = pd.DataFrame(
        {
            "estacion": ["Nielol", "Nielol", "Las Encinas"],
            "motivo": ["pm10:fuera_de_rango", "pm10:fuera_de_rango", "pm25:fuera_de_rango"],
        }
    )
    reasons = pd.DataFrame(
        {
            "estacion": ["Nielol", "Nielol", "Las Encinas"],
            "motivo": ["pm10:fuera_de_rango", "pm25:fuera_de_rango", "pm25:fuera_de_rango"],
            "filas": [2, 3, 1],
        }
    )

    summary = series_summary(df, quarantine)
    matrix = quarantine_matrix(reasons)

    assert _row(summary, "Nielol|pm10")["cuarentenas"] == 2
    assert _row(summary, "Nielol|pm25")["cuarentenas"] == 0
    assert matrix.loc["Nielol", "pm10:fuera_de_rango"] == 2
    assert int(matrix.to_numpy().sum()) == reasons["filas"].sum()
