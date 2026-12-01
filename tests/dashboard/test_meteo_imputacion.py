"""Tests de `dashboard/calc/meteo_imputacion.py` (design 13, D41)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sinca.dashboard.calc.meteo_imputacion import (
    ancho_meteo,
    sinca_imputado,
)
from sinca.features.imputacion import imputar_meteo

TZ = "America/Santiago"
ESTACIONES = ("Padre Las Casas II", "Nielol", "Las Encinas")


def _index(start: str = "2025-01-01 00:00", dias: int = 40) -> pd.DatetimeIndex:
    return pd.date_range(
        pd.Timestamp(start, tz=TZ), periods=24 * dias, freq="h"
    )


def _sinca(
    index: pd.DatetimeIndex | None = None,
    variables=("pres", "temp", "wspd", "rhum", "rain", "glob"),
) -> pd.DataFrame:
    index = _index() if index is None else index
    h = np.arange(len(index), dtype=float)
    ciclos = {
        "temp": lambda k: 11.0 + k + 6.0 * np.sin(2 * np.pi * h / 24.0 - 0.8),
        "rhum": lambda k: 70.0 + 2.0 * k + 10.0 * np.sin(2 * np.pi * h / 24.0 + 1.1),
        "pres": lambda k: 1000.0 + 3.0 * k + 3.0 * np.cos(2 * np.pi * h / 24.0),
        "wspd": lambda k: 2.0 + 0.3 * k + np.sin(2 * np.pi * h / 24.0 + 0.3),
        "rain": lambda k: np.zeros(len(h)),
        "glob": lambda k: np.clip(
            400.0 + 350.0 * np.sin(2 * np.pi * h / 24.0 - 1.0), 0.0, None
        ),
    }
    frames = []
    for k, estacion in enumerate(ESTACIONES):
        df = pd.DataFrame({"estacion": estacion, "timestamp": index})
        for variable in variables:
            df[variable] = ciclos[variable](k)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _nan(sinca: pd.DataFrame, estacion: str, variable: str, ini: int, horas: int):
    filas = sinca["estacion"] == estacion
    posiciones = np.flatnonzero(filas.to_numpy())[ini : ini + horas]
    sinca.iloc[posiciones, sinca.columns.get_loc(variable)] = np.nan


def test_ancho_meteo_trae_las_12_series():
    ancho = ancho_meteo(_sinca())

    assert ancho.shape[1] == 12
    assert len(ancho) == 24 * 40
    esperadas = {
        f"{estacion}|{variable}"
        for estacion in ESTACIONES
        for variable in ("pres", "temp", "wspd", "rhum")
    }
    assert set(ancho.columns) == esperadas


def test_ida_y_vuelta_sin_imputar_es_el_original():
    sinca = _sinca()
    imp = imputar_meteo(ancho_meteo(sinca))

    vuelta = sinca_imputado(sinca, imp)

    for variable in ("pres", "temp", "wspd", "rhum", "rain", "glob"):
        pd.testing.assert_series_equal(
            vuelta[variable], sinca[variable], check_names=False
        )


def test_con_imputacion_suben_los_no_nulos():
    sinca = _sinca()
    _nan(sinca, "Nielol", "temp", 100, 10)
    _nan(sinca, "Padre Las Casas II", "pres", 200, 6)

    vuelta = sinca_imputado(sinca, imputar_meteo(ancho_meteo(sinca)))

    for estacion, variable in (("Nielol", "temp"), ("Padre Las Casas II", "pres")):
        antes = sinca.loc[sinca["estacion"] == estacion, variable].notna().sum()
        despues = vuelta.loc[vuelta["estacion"] == estacion, variable].notna().sum()
        assert despues > antes
    # `rain` y `glob` no se tocan.
    for variable in ("rain", "glob"):
        pd.testing.assert_series_equal(
            vuelta[variable], sinca[variable], check_names=False
        )
