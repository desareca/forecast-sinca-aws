"""Tests de `dashboard/calc/quality.py` (design 6)."""
from __future__ import annotations

import numpy as np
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


def test_monthly_completeness_por_defecto_no_cambia():
    df = _sinca("2025-01-01 00:00", "2025-02-28 23:00", missing=_horas("2025-02-05 00:00", 48))

    mensual = monthly_completeness(df)

    assert len(mensual) == 4
    assert mensual["horas_esperadas"].sum() == 2 * (744 + 672)


def test_monthly_completeness_pollutants_lee_otras_columnas():
    index = pd.date_range(
        pd.Timestamp("2025-01-01 00:00", tz=TZ),
        pd.Timestamp("2025-01-01 23:00", tz=TZ),
        freq="h",
    )
    df = pd.DataFrame(
        {"estacion": "Nielol", "timestamp": index, "pm25": 1.0, "pm10": 2.0, "temp": 3.0}
    )

    mensual = monthly_completeness(df, pollutants=["temp"])

    assert list(mensual["serie"]) == ["Nielol|temp"]


def test_monthly_completeness_span_serie_vacia_y_mes_sin_datos():
    index = pd.date_range(
        pd.Timestamp("2025-01-01 00:00", tz=TZ),
        pd.Timestamp("2025-03-31 23:00", tz=TZ),
        freq="h",
    )
    enero = index[index < pd.Timestamp("2025-02-01", tz=TZ)]
    a = pd.DataFrame({"estacion": "A", "timestamp": index, "pm25": 1.0})
    b = pd.DataFrame({"estacion": "B", "timestamp": enero, "pm25": 1.0})
    c = pd.DataFrame({"estacion": "C", "timestamp": index, "pm25": np.nan})
    df = pd.concat([a, b, c], ignore_index=True)

    mensual = monthly_completeness(df, span=(index.min(), index.max()))
    tabla = mensual.set_index(["serie", "mes"])

    assert (tabla.loc["C|pm25", "completitud"] == 0).all()
    febrero = pd.Period("2025-02", freq="M")
    assert tabla.loc[("B|pm25", febrero), "completitud"] == 0
    assert tabla.loc[("B|pm25", febrero), "horas_esperadas"] == 672
    assert tabla.loc[("B|pm25", pd.Period("2025-01", freq="M")), "completitud"] == 1.0


def test_target_gaps_top_none_no_recorta():
    index = pd.date_range(
        pd.Timestamp("2025-01-01 00:00", tz=TZ),
        pd.Timestamp("2025-01-25 23:00", tz=TZ),
        freq="h",
    )
    missing = [index[10 + 2 * i] for i in range(12)]
    features = (
        pd.DataFrame({"timestamp": index, "serie": "Nielol|pm25"})
        .loc[lambda frame: ~frame["timestamp"].isin(missing)]
        .reset_index(drop=True)
    )

    assert len(target_gaps(features)) == 10
    assert len(target_gaps(features, top=None)) == 12


def test_target_gaps_span_cuenta_el_borde_inicial():
    ini = pd.Timestamp("2025-01-01 00:00", tz=TZ)
    fin = pd.Timestamp("2025-01-31 23:00", tz=TZ)
    index = pd.date_range(ini + pd.Timedelta(hours=10), fin, freq="h")
    features = pd.DataFrame({"timestamp": index, "serie": "Nielol|pm25"})

    gaps = target_gaps(features, span=(ini, fin))

    assert len(gaps) == 1
    borde = gaps.iloc[0]
    assert borde["inicio"] == ini
    assert borde["fin"] == ini + pd.Timedelta(hours=9)
    assert borde["horas"] == 10


def test_target_gaps_independiente_de_resolucion():
    frame = _sinca(
        "2025-01-01 00:00", "2025-01-31 23:00", missing=_horas("2025-01-10 10:00", 5)
    ).assign(serie="Nielol|pm25", target=1.0)
    micro = frame.assign(timestamp=frame["timestamp"].dt.as_unit("us"))

    ns_gaps = target_gaps(frame)
    us_gaps = target_gaps(micro)

    assert ns_gaps["horas"].tolist() == us_gaps["horas"].tolist()
    assert ns_gaps["inicio"].tolist() == us_gaps["inicio"].tolist()
    assert ns_gaps["fin"].tolist() == us_gaps["fin"].tolist()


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
