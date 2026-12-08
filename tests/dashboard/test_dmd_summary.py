"""Tests de `dashboard/calc/dmd_summary.py` (design 6)."""
from __future__ import annotations

import pytest
import streamlit as st

from sinca.dashboard import models
from sinca.dashboard.calc import campaigns, dmd_summary
from sinca.dashboard.data import data_dir


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture(autouse=True)
def _precalc(precalc_dmd):
    """La condición de `W` se lee del precálculo (design 8)."""
    return precalc_dmd


def _cifras(campana: str) -> dmd_summary.Cifras:
    return dmd_summary.Cifras(
        modos=models.load_modos(campana),
        temporada=models.load_temporada(campana),
        configs=models.load_configs(campana),
        condicion=models.load_condicion(campana),
        info=campaigns.zona_info(data_dir() / campaigns.TRAINING_DIR / campana),
    )


def test_resumen_con_el_fixture(datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]

    tabla = dmd_summary.resumen({campana: _cifras(campana)})

    assert list(tabla.index) == [campana]
    assert list(tabla.columns) == list(dmd_summary.FILAS)
    assert tabla.loc[campana, dmd_summary.ENTRADAS] == "ninguna"
    assert tabla.loc[campana, dmd_summary.H] == "2"
    assert tabla.loc[campana, dmd_summary.DIM_ESTADO] == "12"
    assert tabla.loc[campana, dmd_summary.CONFIG] == "h=2 · r=7 · ridge-1e-4"
    assert tabla.loc[campana, dmd_summary.LAMBDA] == "0.97"
    assert float(tabla.loc[campana, dmd_summary.PERIODO]) == pytest.approx(24.0, abs=0.1)
    assert tabla.loc[campana, dmd_summary.DIARIOS] == "1"
    assert tabla.loc[campana, dmd_summary.INESTABLES] == "1"
    assert tabla.loc[campana, dmd_summary.CONDICION] == "1"
    assert tabla.loc[campana, dmd_summary.ENERGIA] == "1 / 1"
    assert tabla.loc[campana, dmd_summary.RANGO] == "0.90–0.99"


def test_resumen_muestra_las_entradas(datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd_meteo_cal"]

    tabla = dmd_summary.resumen({campana: _cifras(campana)})

    assert tabla.loc[campana, dmd_summary.ENTRADAS] == "meteo + calendario"
    assert tabla.loc[campana, dmd_summary.H] == "6"
    assert tabla.loc[campana, dmd_summary.DIM_ESTADO] == "156"


def test_sin_campanas_devuelve_tabla_vacia():
    tabla = dmd_summary.resumen({})

    assert tabla.empty
    assert list(tabla.columns) == list(dmd_summary.FILAS)
