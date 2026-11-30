"""Smoke test: todas las páginas del registro renderizan sin error (design 5)."""
from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard.registry import all_pages

RUNNER = Path(__file__).with_name("_page_runner.py")
PAGES = all_pages()

# Campañas DMD reales de `data/training/` (tramo 4, tarea 4.4).
RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"
REALES = ("dmd-sin-pesos-20261129-0125", "dmd-con-pesos-20261129-0127")
HAY_REALES = all(
    (DATA / "training" / nombre / "zona" / "modos.parquet").is_file()
    for nombre in REALES
)
HAY_VALIDATED = (DATA / "validated" / "sinca").is_dir()


@pytest.mark.parametrize("page", PAGES, ids=[page.id for page in PAGES])
def test_cada_pagina_renderiza(page, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", page.id)

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()

    assert not at.exception, f"{page.title} falló: {at.exception}"


@pytest.mark.skipif(not HAY_REALES, reason="sin campañas DMD reales en data/training")
def test_energia_con_datos_reales(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    monkeypatch.setenv("DASH_PAGE", "dmd_energia")

    at = AppTest.from_file(str(RUNNER), default_timeout=600)
    at.run()

    assert not at.exception, f"Energía falló con datos reales: {at.exception}"


@pytest.mark.skipif(not HAY_REALES, reason="sin campañas DMD reales en data/training")
def test_familias_con_datos_reales(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    monkeypatch.setenv("DASH_PAGE", "dmd_familias")

    at = AppTest.from_file(str(RUNNER), default_timeout=600)
    at.run()

    assert not at.exception, f"Familias falló con datos reales: {at.exception}"


@pytest.mark.skipif(not HAY_VALIDATED, reason="sin data/validated real")
def test_meteo_con_datos_reales(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    monkeypatch.setenv("DASH_PAGE", "meteo")

    at = AppTest.from_file(str(RUNNER), default_timeout=600)
    at.run()

    assert not at.exception, f"Meteo falló con datos reales: {at.exception}"


def test_pagina_rota_falla(tmp_path):
    rota = tmp_path / "rota.py"
    rota.write_text("raise RuntimeError('rota a proposito')", encoding="utf-8")

    at = AppTest.from_file(str(rota), default_timeout=30)
    at.run()

    assert at.exception
