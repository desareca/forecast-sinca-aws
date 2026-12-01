"""Tests de `dashboard/calc/meteo_imputacion.py` (design 13, D41)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sinca.dashboard.calc.meteo_imputacion import (
    LARGOS,
    SEPARACION_HORAS,
    ancho_meteo,
    huecos_artificiales,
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


# --- Huecos artificiales (design 13) -----------------------------------------
def _ancho(dias: int = 120) -> pd.DataFrame:
    return ancho_meteo(_sinca(_index(dias=dias)))


def test_huecos_artificiales_reproducible():
    ancho = _ancho()

    uno = huecos_artificiales(ancho, rondas=2, por_ronda=1, semilla=5)
    otro = huecos_artificiales(ancho, rondas=2, por_ronda=1, semilla=5)

    assert len(uno) == len(otro) == 2
    for primero, segundo in zip(uno, otro):
        pd.testing.assert_frame_equal(primero, segundo)


def test_huecos_artificiales_cumplen_las_restricciones():
    ancho = _ancho()
    rondas = huecos_artificiales(ancho, rondas=2, por_ronda=1, semilla=3)

    total = 0
    for filas in rondas:
        assert not filas.empty
        total += len(filas)
        ocupado = np.zeros(len(ancho), dtype=np.int64)
        for row in filas.itertuples(index=False):
            lo, hi = LARGOS[row.tramo]
            assert lo <= row.horas <= hi
            assert row.horas == row.fin - row.ini + 1
            assert 1 <= row.ini and row.fin <= len(ancho) - 2
            valores = ancho[row.serie].to_numpy(dtype=float)
            assert np.isfinite(valores[row.ini - 1 : row.fin + 2]).all()
            ocupado[row.ini : row.fin + 1] += 1
        assert ocupado.max() <= 1
        for serie, grupo in filas.groupby("serie"):
            grupo = grupo.sort_values("ini")
            fines = grupo["fin"].to_list()
            for anterior, siguiente in zip(fines, grupo["ini"].to_list()[1:]):
                assert siguiente - anterior >= SEPARACION_HORAS
            observadas = np.isfinite(ancho[serie].to_numpy(dtype=float)).sum()
            assert grupo["horas"].sum() <= 0.10 * observadas
    assert total > 0


def test_huecos_artificiales_no_borran_horas_faltantes():
    ancho = _ancho()
    serie = "Nielol|temp"
    ancho.iloc[500:900, ancho.columns.get_loc(serie)] = np.nan

    rondas = huecos_artificiales(ancho, rondas=3, por_ronda=2, semilla=1)

    con_huecos = 0
    for filas in rondas:
        valores = ancho[serie].to_numpy(dtype=float)
        propios = filas[filas["serie"] == serie]
        con_huecos += len(propios)
        for row in propios.itertuples(index=False):
            assert np.isfinite(valores[row.ini : row.fin + 1]).all()
    assert con_huecos > 0
