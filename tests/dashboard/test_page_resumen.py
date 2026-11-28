"""Tests de la página Resumen: fixture sintético y `data/training/` real (tramo 2)."""
from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard.calc import campaigns

RUNNER = Path(__file__).with_name("_page_runner.py")
REAL = Path("data/training")
SUBHEADERS = {"Campañas", "rmse_pond", "Otras métricas", "ICAP_zona"}


@pytest.fixture()
def pagina(monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "modelos_resumen")
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _run() -> AppTest:
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()
    return at


def test_resumen_con_el_fixture(pagina, datos_sinteticos):
    at = _run()

    assert not at.exception
    assert [item.label for item in at.metric] == list(datos_sinteticos["training"]["baseline"])
    assert {item.value for item in at.subheader} >= SUBHEADERS
    assert len(at.dataframe) == 7  # rmse_pond, 5 métricas de la grilla e ICAP_zona


@pytest.mark.skipif(not REAL.is_dir(), reason="sin data/training/ real")
def test_resumen_con_datos_reales(pagina, monkeypatch):
    monkeypatch.setenv("SINCA_DATA_DIR", "data")

    at = _run()

    assert not at.exception
    valores = {item.label: item.value for item in at.metric}
    assert valores[campaigns.BASELINE[0]] == "25.11"
    assert valores[campaigns.BASELINE[1]] == "23.58"
    assert valores[campaigns.BASELINE[2]] == "23.26"
