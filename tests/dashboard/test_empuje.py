"""Tests de `dashboard/calc/empuje.py` (design 8, iteración I1)."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc import campaigns, empuje
from sinca.dashboard.data import data_dir
from sinca.ingest.store import Store
from sinca.train import dmdc, zona_frame


@pytest.fixture(autouse=True)
def cache_limpia():
    import streamlit as st

    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _zona(campana: str) -> Path:
    return data_dir() / campaigns.TRAINING_DIR / campana / campaigns.ZONA_DIR


def test_razones_es_la_razon_del_paso_1():
    """Con 1 serie y h = 2: razón = |B·c| / |K·(Uᵀ·x)|."""
    z = np.array([[1.0], [2.0], [3.0]])
    control = np.array([[0.5], [1.0], [2.0]])
    ventana = zona_frame.Ventana(
        nombre="test",
        index=pd.date_range("2026-01-01", periods=3, freq="h"),
        z=z,
        raw=z,
        observado=np.ones((3, 1), dtype=bool),
        target=z,
        media=np.zeros(1),
        desv=np.ones(1),
        umbrales=np.zeros(1),
        tramos={"test": (0, 2)},
        c=control,
    )

    serie = empuje.razones(
        ventana,
        2,
        np.array([[0.5]]),
        np.array([[1.0], [0.0]]),
        np.array([[3.0]]),
    )

    # t = 1: estado [z1, z0] = [2, 1] → x̃ = 2; K·x̃ = 1; c = 1 → 3/1.
    assert serie.iloc[0] == pytest.approx(3.0)
    # t = 2: estado [3, 2] → x̃ = 3; K·x̃ = 1.5; c = 2 → 6/1.5.
    assert serie.iloc[1] == pytest.approx(4.0)


def test_razones_sin_horas_usables_queda_vacia():
    z = np.zeros((3, 1))
    ventana = zona_frame.Ventana(
        nombre="test",
        index=pd.date_range("2026-01-01", periods=3, freq="h"),
        z=z,
        raw=z,
        observado=np.zeros((3, 1), dtype=bool),
        target=z,
        media=np.zeros(1),
        desv=np.ones(1),
        umbrales=np.zeros(1),
        tramos={"test": (0, 2)},
        c=np.ones((3, 1)),
    )

    serie = empuje.razones(ventana, 2, np.eye(1), np.ones((1, 1)), np.ones((1, 1)))

    assert serie.empty


def test_calcular_con_el_fixture(datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd_meteo_cal"]

    tabla = empuje.calcular(Store(str(datos_sinteticos["root"])), _zona(campana))

    assert list(tabla.columns) == list(empuje.COLUMNS)
    assert set(tabla["ventana"]) == {"2023-01", "2023-02", "2023-03", "test"}
    # El fixture solo trae datos en el rango del test; las valid quedan vacías.
    test = tabla.set_index("ventana").loc["test"]
    assert test["horas"] > 0
    assert test["mediana"] > 0
    assert test["p05"] <= test["mediana"] <= test["p95"]
    vacias = tabla[tabla["ventana"] != "test"]
    assert (vacias["horas"] == 0).all()
    assert vacias["mediana"].isna().all()


def test_razones_usa_los_retardos_de_meteo_dados(datos_sinteticos):
    """Regresión: con `m` = 48 los estados deben calzar con `U` (6·h + 48·5)."""
    campana = datos_sinteticos["training"]["dmd_meteo_cal"]
    info = campaigns.zona_info(_zona(campana).parent)
    frame = zona_frame.load(Store(str(datos_sinteticos["root"])), entradas=info.entradas)
    ventana = zona_frame.ventana_data(frame, "test")
    m, h = 48, 2
    dim = dmdc.state_dim(ventana, h, m)
    control = 0 if ventana.c is None else ventana.c.shape[1]

    serie = empuje.razones(
        ventana, h, np.eye(dim), np.eye(dim), np.ones((dim, control)), m=m
    )

    assert not serie.empty


def test_calcular_sin_calendario_queda_vacio(datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]

    tabla = empuje.calcular(Store(str(datos_sinteticos["root"])), _zona(campana))

    assert tabla.empty
    assert list(tabla.columns) == list(empuje.COLUMNS)


def test_calcular_con_meteo_guardada_da_lo_mismo(datos_sinteticos, tmp_path):
    campana = datos_sinteticos["training"]["dmd_meteo_cal"]
    origen = _zona(campana)
    con = empuje.calcular(Store(str(datos_sinteticos["root"])), origen)

    destino = tmp_path / campana / "zona"
    destino.mkdir(parents=True)
    for nombre in ("params.json", "operadores.npz"):
        shutil.copy(origen / nombre, destino / nombre)
    sin = empuje.calcular(Store(str(datos_sinteticos["root"])), destino)

    pd.testing.assert_frame_equal(con, sin)
