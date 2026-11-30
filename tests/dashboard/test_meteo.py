"""Tests de `dashboard/calc/meteo.py` (design 4)."""
from __future__ import annotations

import pandas as pd

from sinca.dashboard.calc.meteo import huecos_meteo, resumen_huecos

TZ = "America/Santiago"


def _horas(start: str, periods: int) -> list[pd.Timestamp]:
    index = pd.date_range(pd.Timestamp(start, tz=TZ), periods=periods, freq="h")
    return index.tolist()


def _meteo_sinca(
    start: str,
    end: str,
    estacion: str = "Nielol",
    missing=(),
    columnas=("temp",),
) -> pd.DataFrame:
    index = pd.date_range(pd.Timestamp(start, tz=TZ), pd.Timestamp(end, tz=TZ), freq="h")
    df = pd.DataFrame({"estacion": estacion, "timestamp": index})
    for columna in columnas:
        df[columna] = 10.0
    return df[~df["timestamp"].isin(list(missing))].reset_index(drop=True)


def test_huecos_de_4_horas_no_aparecen_y_de_5_si():
    missing = _horas("2025-01-10 10:00", 4) + _horas("2025-01-20 08:00", 5)
    df = _meteo_sinca("2025-01-01 00:00", "2025-01-31 23:00", missing=missing)
    span = (df["timestamp"].min(), df["timestamp"].max())

    huecos = huecos_meteo(df, span)

    assert len(huecos) == 1
    hueco = huecos.iloc[0]
    assert hueco["serie"] == "Nielol|temp"
    assert hueco["inicio"] == pd.Timestamp("2025-01-20 08:00", tz=TZ)
    assert hueco["fin"] == pd.Timestamp("2025-01-20 12:00", tz=TZ)
    assert hueco["horas"] == 5


def test_resumen_series_sin_huecos_en_cero():
    df = _meteo_sinca(
        "2025-01-01 00:00",
        "2025-01-31 23:00",
        columnas=("temp", "rhum"),
    )
    df.loc[df["timestamp"].isin(_horas("2025-01-20 08:00", 5)), "temp"] = float("nan")
    span = (df["timestamp"].min(), df["timestamp"].max())
    huecos = huecos_meteo(df, span)

    resumen = resumen_huecos(huecos, ["Nielol|temp", "Nielol|rhum"])

    con_hueco = resumen.set_index("serie").loc["Nielol|temp"]
    sin_hueco = resumen.set_index("serie").loc["Nielol|rhum"]
    assert con_hueco["n_huecos"] == 1
    assert con_hueco["horas_en_huecos"] == 5
    assert con_hueco["hueco_max_horas"] == 5
    assert sin_hueco["n_huecos"] == 0
    assert sin_hueco["horas_en_huecos"] == 0
    assert sin_hueco["hueco_max_horas"] == 0


def test_serie_sin_datos_no_rompe():
    df = _meteo_sinca(
        "2025-01-01 00:00", "2025-01-31 23:00", estacion="Las Encinas", columnas=("temp",)
    )
    df["temp"] = float("nan")
    span = (df["timestamp"].min(), df["timestamp"].max())

    huecos = huecos_meteo(df, span)
    resumen = resumen_huecos(huecos, ["Las Encinas|temp"])

    assert huecos.empty
    assert resumen.iloc[0]["n_huecos"] == 0
