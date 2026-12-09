"""Smoke de las páginas AE: selector, Reconstrucción, Entrenamiento y Configs (tramo 10)."""
from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard.calc import campaigns as calc_campaigns
from sinca.dashboard.calc import cobertura

RUNNER = Path(__file__).with_name("_page_runner.py")
RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"

# Las 12 campañas AE de data/training/ (tramo 10, tarea 10.4).
AE_REALES = (
    "aedmd-cal-conv-b1-20261206-0212",
    "aedmd-cal-mlp-b1-20261206-0210",
    "aedmd-meteo-conv-b0-20261206-0215",
    "aedmd-meteo-conv-b1-20261206-0209",
    "aedmd-meteo-mlp-b0-20261206-0213",
    "aedmd-meteo-mlp-b1-20261206-0207",
    "aedmd-meteo-conv-b0-log-20261207-1639",
    "aedmd-meteo-mlp-b0-log-20261207-1641",
    "aedmdg-conv-b0-20261207-0240",
    "aedmdg-conv-b05-20261207-0237",
    "aedmdg-mlp-b0-20261207-0242",
    "aedmdg-mlp-b05-20261207-0239",
)
HAY_AE = all(
    (DATA / "training" / nombre / "zona" / "reconstruccion.parquet").is_file()
    for nombre in AE_REALES
)


def _app(page: str, timeout: int = 120) -> AppTest:
    at = AppTest.from_file(str(RUNNER), default_timeout=timeout)
    return at


# --- 10.1 Selector ------------------------------------------------------------
def test_selector_ae_lista_las_ae_y_las_demas_con_motivo(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "ae_reconstruccion")

    at = _app("ae_reconstruccion")
    at.run()

    assert not at.exception
    opciones = list(at.multiselect(key="ae_campanas").options)
    for clave in ("ae_fija", "ae_gec", "ae_log"):
        corto = calc_campaigns.nombre_corto(datos_sinteticos["training"][clave])
        assert any(opcion.startswith(corto) for opcion in opciones), opciones
    assert all("no es AE" not in opcion for opcion in opciones)
    assert any(item.label.startswith("Fuera de esta sección") for item in at.expander)
    assert any(
        cobertura.MOTIVO_NO_AE in item.value for item in at.caption
    )


def test_selector_ae_una_campana_en_entrenamiento(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "ae_entrenamiento")

    at = _app("ae_entrenamiento")
    at.run()

    assert not at.exception
    assert at.selectbox(key="ae_campana")


# --- 10.2 Reconstrucción ------------------------------------------------------
def test_reconstruccion_con_una_fija(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "ae_reconstruccion")
    at = _app("ae_reconstruccion")
    at.session_state["ae_campanas"] = [datos_sinteticos["training"]["ae_fija"]]
    at.run()

    assert not at.exception
    captions = " ".join(item.value for item in at.caption) + " ".join(
        item.value for item in at.info
    )
    assert "valid no está guardada" in captions
    assert len(at.dataframe) == 2  # RMSE y sesgo por mes


def test_reconstruccion_avisa_las_log(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "ae_reconstruccion")
    at = _app("ae_reconstruccion")
    at.session_state["ae_campanas"] = [datos_sinteticos["training"]["ae_log"]]
    at.run()

    assert not at.exception
    assert any("z-log" in item.value for item in at.info)


# --- 10.3 Entrenamiento -------------------------------------------------------
def test_entrenamiento_fija_sin_curvas(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "ae_entrenamiento")
    at = _app("ae_entrenamiento")
    at.session_state["ae_campana"] = datos_sinteticos["training"]["ae_fija"]
    at.run()

    assert not at.exception
    assert any("Sin `curvas.json`" in item.value for item in at.info)


def test_entrenamiento_gec_muestra_busqueda(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "ae_entrenamiento")
    at = _app("ae_entrenamiento")
    at.session_state["ae_campana"] = datos_sinteticos["training"]["ae_gec"]
    at.run()

    assert not at.exception
    assert at.selectbox(key="ae_busqueda_d").value == 16
    assert at.selectbox(key="ae_busqueda_semilla").value == 0
    assert any("Épocas del test (E)" in item.label for item in at.metric)


def test_entrenamiento_log_sin_pred(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "ae_entrenamiento")
    at = _app("ae_entrenamiento")
    at.session_state["ae_campana"] = datos_sinteticos["training"]["ae_log"]
    at.run()

    assert not at.exception
    assert any("β = 0" in item.value for item in at.caption)


# --- 10.4 Configs -------------------------------------------------------------
def test_configs_fija_doce_filas(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "ae_configs")
    at = _app("ae_configs")
    at.session_state["ae_campana"] = datos_sinteticos["training"]["ae_fija"]
    at.run()

    assert not at.exception
    tabla = at.dataframe[0].value
    assert len(tabla) == 12
    assert "mejor_epoca_mediana" not in tabla.columns
    assert at.dataframe[1].value["criterio"].tolist() == [
        "mejor rmse_pond",
        "elegida",
    ]


def test_configs_gec_nueve_filas(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "ae_configs")
    at = _app("ae_configs")
    at.session_state["ae_campana"] = datos_sinteticos["training"]["ae_gec"]
    at.run()

    assert not at.exception
    tabla = at.dataframe[0].value
    assert len(tabla) == 9
    assert "mejor_epoca_mediana" in tabla.columns
    assert int(tabla["elegida"].sum()) == 1


# --- 10.4 Smoke `real` con las 12 campañas AE ---------------------------------
@pytest.mark.real
@pytest.mark.skipif(not HAY_AE, reason="sin las 12 campañas AE en data/training")
def test_reconstruccion_con_datos_reales(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    monkeypatch.setenv("DASH_PAGE", "ae_reconstruccion")

    at = AppTest.from_file(str(RUNNER), default_timeout=600)
    at.session_state["ae_campanas"] = list(AE_REALES)
    at.run()

    assert not at.exception, f"Reconstrucción falló: {at.exception}"


@pytest.mark.real
@pytest.mark.skipif(not HAY_AE, reason="sin las 12 campañas AE en data/training")
@pytest.mark.parametrize("page", ("ae_entrenamiento", "ae_configs"))
def test_paginas_ae_con_datos_reales(page, monkeypatch):
    st.cache_data.clear()
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    monkeypatch.setenv("DASH_PAGE", page)

    at = AppTest.from_file(str(RUNNER), default_timeout=900)
    at.run()
    assert not at.exception, f"{page} falló: {at.exception}"

    for campana in AE_REALES:
        at.selectbox(key="ae_campana").set_value(campana).run()
        assert not at.exception, f"{page} falló con {campana}: {at.exception}"
