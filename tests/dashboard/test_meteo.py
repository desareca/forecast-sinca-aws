"""Tests de `dashboard/calc/meteo.py` (design 4)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sinca.dashboard.calc.meteo import (
    completo_mask,
    huecos_meteo,
    por_serie_ventana,
    por_ventana,
    resumen_huecos,
)
from sinca.train import partition, zona_frame

TZ = "America/Santiago"

INDEX = pd.date_range(
    pd.Timestamp("2022-12-01 00:00", tz=TZ),
    pd.Timestamp("2023-02-01 00:00", tz=TZ),
    freq="h",
)


def _con_huecos(index: pd.DatetimeIndex, holes=()) -> pd.Series:
    serie = pd.Series(1.0, index=index, dtype=float)
    for start, periods in holes:
        pos = index.get_loc(pd.Timestamp(start, tz=TZ))
        serie.iloc[pos : pos + periods] = np.nan
    return serie


def _zona(index: pd.DatetimeIndex, meteo: dict[str, pd.Series]) -> zona_frame.ZonaFrame:
    values = {"pm25": pd.Series(1.0, index=index)}
    targets = {"pm25": pd.Series(1.0, index=index)}
    return zona_frame.build(values, targets, meteo=meteo)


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


def _incompletas(mask: pd.Series) -> int:
    medido = mask.loc[pd.Timestamp("2022-12-02 00:00", tz=TZ) :]
    return int((~medido).sum())


def test_hueco_de_4_horas_no_deja_horas_incompletas():
    frame = _zona(INDEX, {"Nielol|temp": _con_huecos(INDEX, [("2023-01-10 10:00", 4)])})

    mask = completo_mask(frame.meteo, ["Nielol|temp"])

    assert _incompletas(mask) == 0


def test_hueco_de_5_horas_deja_28_horas_incompletas():
    frame = _zona(INDEX, {"Nielol|temp": _con_huecos(INDEX, [("2023-01-10 10:00", 5)])})

    mask = completo_mask(frame.meteo, ["Nielol|temp"])

    assert _incompletas(mask) == 28


def test_conjunto_es_y_y_quitar_una_serie_no_baja_el_pct():
    frame = _zona(
        INDEX,
        {
            "A|temp": _con_huecos(INDEX, [("2023-01-10 10:00", 5)]),
            "B|temp": _con_huecos(INDEX, [("2023-01-20 10:00", 5)]),
        },
    )
    mask_a = completo_mask(frame.meteo, ["A|temp"])
    mask_b = completo_mask(frame.meteo, ["B|temp"])
    mask_conjunto = completo_mask(frame.meteo, ["A|temp", "B|temp"])

    assert (mask_conjunto == (mask_a & mask_b)).all()
    solo_a = por_ventana(frame.meteo, ["A|temp"]).set_index("ventana").loc["2023-01", "pct"]
    ambas = (
        por_ventana(frame.meteo, ["A|temp", "B|temp"])
        .set_index("ventana")
        .loc["2023-01", "pct"]
    )
    assert ambas <= solo_a


def test_denominador_cuenta_las_horas_fuera_de_la_grilla():
    index = pd.date_range(
        pd.Timestamp("2023-01-05 00:00", tz=TZ),
        pd.Timestamp("2023-01-10 00:00", tz=TZ),
        freq="h",
    )
    frame = _zona(index, {"A|temp": pd.Series(1.0, index=index)})

    tabla = por_ventana(frame.meteo, ["A|temp"]).set_index("ventana")

    enero = tabla.loc["2023-01"]
    assert enero["horas"] == 744
    assert enero["completas"] < enero["horas"]
    assert enero["pct"] == enero["completas"] / 744
    febrero = tabla.loc["2023-02"]
    assert febrero["horas"] == 672
    assert febrero["completas"] == 0
    assert febrero["pct"] == 0.0


def test_37_ventanas_en_eval_y_en_train():
    frame = _zona(INDEX, {"A|temp": _con_huecos(INDEX)})
    esperadas = [*partition.windows(), partition.TEST_WINDOW]

    for tramo in ("eval", "train"):
        tabla = por_ventana(frame.meteo, ["A|temp"], tramo=tramo)
        assert len(tabla) == 37
        assert list(tabla["ventana"]) == esperadas

    matriz = por_serie_ventana(frame.meteo, ["A|temp"], tramo="eval")
    assert matriz.shape == (1, 37)
