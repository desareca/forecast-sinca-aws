"""Pestañas LightGBM/DMD de Diagnóstico (tramo 6)."""
from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard.calc import campaigns

RUNNER = Path(__file__).with_name("_page_runner.py")
AVISO = "Sin campañas DMD"


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture(autouse=True)
def _precalc(precalc_dmd):
    """Diagnóstico → DMD lee `shap.npz` del precálculo (design 8)."""
    return precalc_dmd


def _run() -> AppTest:
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()
    return at


def test_pestanas_lightgbm_y_dmd(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")

    at = _run()

    assert not at.exception
    assert [tab.label for tab in at.tabs] == ["LightGBM", "DMD"]
    assert at.selectbox(key="diagnostico_serie").value is not None
    training = datos_sinteticos["training"]
    root = Path(datos_sinteticos["root"]) / "training"
    esperadas = [
        training["dmd"],
        training["dmd_base96"],
        training["dmd_cal"],
        training["dmd_meteo_cal"],
    ]
    assert at.selectbox(key="diagnostico_dmd_campana").options == [
        campaigns.opcion(nombre, root / nombre) for nombre in esperadas
    ]


def test_lightgbm_sigue_igual_con_el_fixture(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")

    at = _run()

    subheaders = [item.value for item in at.subheader]
    assert "Importancia de variables" in subheaders
    assert at.selectbox(key="diagnostico_serie").options


def test_dmd_muestra_los_graficos(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")

    at = _run()

    assert not at.exception
    assert len(at.get("plotly_chart")) == 2
    propias = [
        frame.value
        for frame in at.dataframe
        if "µg/m³ propia" in frame.value.columns
    ]
    assert len(propias) == 1
    assert len(propias[0]) == 6


def test_dmd_con_h_96_muestra_los_cinco_retardos(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")
    at = _run()

    at.selectbox(key="diagnostico_dmd_campana").set_value(
        datos_sinteticos["training"]["dmd_base96"]
    ).run()

    assert not at.exception
    captions = [item.value for item in at.caption]
    assert any("72-95 h" in caption for caption in captions)


def test_dmd_con_calendario_muestra_el_reparto(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")
    at = _run()

    at.selectbox(key="diagnostico_dmd_campana").set_value(
        datos_sinteticos["training"]["dmd_cal"]
    ).run()

    assert not at.exception
    captions = [item.value for item in at.caption]
    assert any("Reparto" in caption and "calendario" in caption for caption in captions)
    assert any("`c` = 0" in caption for caption in captions)
    assert any("Solo MP" in caption for caption in captions)


def test_dmd_con_meteo_muestra_el_reparto_y_solo_mp(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")
    at = _run()

    at.selectbox(key="diagnostico_dmd_campana").set_value(
        datos_sinteticos["training"]["dmd_meteo_cal"]
    ).run()

    assert not at.exception
    assert len(at.get("plotly_chart")) == 2
    captions = [item.value for item in at.caption]
    assert any("meteo" in caption and "calendario" in caption for caption in captions)
    assert any("Solo MP" in caption for caption in captions)
    propias = [
        frame.value for frame in at.dataframe if "µg/m³ propia" in frame.value.columns
    ]
    assert len(propias) == 1
    assert len(propias[0]) == 6


def test_etiquetas_de_meteo_legibles():
    from sinca.dashboard.pages.modelos import diagnostico

    assert diagnostico._label("Nielol|pres") == "Ñielol · presión"
    assert diagnostico._label("Nielol|temp") == "Ñielol · temperatura"
    assert diagnostico._label("Las Encinas|wspd") == "Las Encinas · viento"
    assert diagnostico._label("pm25-plc2") == "Padre Las Casas II MP2.5"


def test_sin_precalculo_muestra_error(zona_campaign, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")

    at = _run()

    assert not at.exception
    assert any("Falta el precálculo" in item.value for item in at.error)


def test_sin_campanas_dmd_avisa(monkeypatch, tmp_path):
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")

    at = _run()

    assert not at.exception
    assert any(AVISO in item.value for item in at.info)
