"""Tests de las entradas del DMDc: meteo (regla B) y control (`train.entradas`)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.ingest.store import Store
from sinca.train import config, data, entradas

TZ = "America/Santiago"
DATA = Path("data/validated/sinca")


def _frame(coverages: dict[str, float | None], n: int = 10) -> pd.DataFrame:
    """Frame sintetico con `met_<variable>_lag24` de la cobertura pedida.

    `None` deja la columna ausente. El indice cae en el tramo de ajuste del test.
    """
    index = pd.date_range(pd.Timestamp("2024-06-01", tz=TZ), periods=n, freq="h")
    columns: dict[str, np.ndarray] = {}
    for variable, coverage in coverages.items():
        if coverage is None:
            continue
        values = np.full(n, np.nan)
        values[: int(round(coverage * n))] = 1.0
        columns[f"met_{variable}_lag24"] = values
    return pd.DataFrame(columns, index=index)


def test_cobertura_baja_se_excluye_y_alta_se_queda():
    frames = {
        "pm25-nie": _frame({"temp": 0.6, "rhum": 0.4}),
        "pm10-nie": _frame({"temp": 0.6, "rhum": 0.4}),
    }

    assert entradas.series_meteo(frames) == [("Nielol", "temp")]


def test_una_sola_serie_de_la_estacion_excluye():
    frames = {
        "pm25-nie": _frame({"temp": 0.6}),
        "pm10-nie": _frame({"temp": 0.4}),
    }

    assert entradas.series_meteo(frames) == []


def test_columna_ausente_se_excluye():
    frames = {
        "pm25-nie": _frame({"temp": 0.9, "glob": None}),
        "pm10-nie": _frame({"temp": 0.9, "glob": None}),
    }

    assert entradas.series_meteo(frames) == [("Nielol", "temp")]


def test_orden_por_estacion_y_variable():
    frames = {
        "pm25-nie": _frame({"temp": 0.9, "pres": 0.9}),
        "pm10-nie": _frame({"temp": 0.9, "pres": 0.9}),
        "pm25-plc2": _frame({"wspd": 0.9}),
        "pm10-plc2": _frame({"wspd": 0.9}),
    }

    assert entradas.series_meteo(frames) == [
        ("Padre Las Casas II", "wspd"),
        ("Nielol", "temp"),
        ("Nielol", "pres"),
    ]


@pytest.mark.real
@pytest.mark.skipif(not DATA.exists(), reason="sin data/validated/")
def test_regla_b_sobre_data_deja_las_9_series_del_spec():
    store = Store("data")
    estaciones = list(dict.fromkeys(estacion for estacion, _ in config.SERIES.values()))
    sinca, open_meteo, feriados = data.load_validated(store, estaciones)
    frames = {
        slug: data.series_frame(sinca, open_meteo, feriados, *config.SERIES[slug])
        for slug in config.ALL_SERIES
    }

    assert entradas.series_meteo(frames) == [
        ("Padre Las Casas II", "pres"),
        ("Padre Las Casas II", "wspd"),
        ("Nielol", "temp"),
        ("Nielol", "rhum"),
        ("Nielol", "pres"),
        ("Nielol", "wspd"),
        ("Las Encinas", "temp"),
        ("Las Encinas", "pres"),
        ("Las Encinas", "wspd"),
    ]


def test_series_meteo_fijas_en_orden_d42():
    assert entradas.SERIES_METEO == (
        ("Nielol", "pres"),
        ("Nielol", "temp"),
        ("Las Encinas", "temp"),
        ("Las Encinas", "wspd"),
        ("Padre Las Casas II", "wspd"),
    )


@pytest.mark.real
@pytest.mark.skipif(not DATA.exists(), reason="sin data/validated/")
def test_series_meteo_fijas_existen_en_data():
    store = Store("data")
    estaciones = list(dict.fromkeys(estacion for estacion, _ in config.SERIES.values()))
    sinca = data.load_validated(store, estaciones)[0]

    for estacion, variable in entradas.SERIES_METEO:
        assert variable in sinca.columns
        assert (sinca["estacion"] == estacion).any()
