"""Campaña `zona` sintética en Modelos: selector y páginas, sin cambios (5.4).

El dashboard no cambia: una campaña multiserie se lee por sus 6 carpetas y se
muestra como cualquier campaña de 6 series.
"""
from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard import models
from sinca.dashboard.calc import campaigns
from sinca.dashboard.data import data_dir
from sinca.train import compare, config

RUNNER = Path(__file__).with_name("_page_runner.py")
PAGES = (
    "modelos_resumen",
    "modelos_ventanas",
    "modelos_test",
    "modelos_episodios",
    "modelos_diagnostico",
)


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def test_zona_aparece_en_el_selector(zona_campaign):
    inventario = campaigns.listar(data_dir())

    assert [item.nombre for item in inventario.campanas] == [zona_campaign]
    assert inventario.campanas[0].estado == campaigns.COMPLETA
    assert inventario.avisos == ()


def test_zona_carga_como_campana_de_seis_series(zona_campaign):
    tabla = models.load_table([zona_campaign], compare.TODAS)

    assert tabla.error is None
    assert set(tabla.tabla["serie"]) >= {
        *config.ALL_SERIES,
        "_campana",
        "icap_zona",
    }


@pytest.mark.parametrize("page", PAGES)
def test_paginas_de_modelos_con_zona(page, zona_campaign, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", page)

    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()
    if page == "modelos_diagnostico":
        assert not at.multiselect
        assert at.selectbox(key="diagnostico_campana").value == "dmd"
    else:
        at.multiselect[0].set_value(["dmd"]).run()

    assert not at.exception, f"{page} falló: {at.exception}"
    if page == "modelos_resumen":
        assert [item.label for item in at.metric] == ["dmd · sin calibrar"]
