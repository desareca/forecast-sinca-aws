"""Smoke de las páginas AE: selector, Reconstrucción, Entrenamiento y Configs (tramo 7)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard import filters
from sinca.dashboard.calc import campaigns as calc_campaigns
from sinca.dashboard.calc import cobertura

RUNNER = Path(__file__).with_name("_page_runner.py")
RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"

# Los 7 visibles de AE con `hp_curvas` (3 AE y 4 Koopman HP con @x5).
AE_REALES = (
    "rl-ae-conv-20261219-2356",
    "rl-ae-mlp-20261219-2359",
    "rl-ae-mlp-cal-20261219-2358",
    "rl-khp-modal-20261219-2354",
    "rl-khp-modal-20261219-2354@x5",
    "rl-khp-ridge-20261219-2355",
    "rl-khp-ridge-20261219-2355@x5",
)
HAY_AE = all(
    (DATA / "training" / nombre.split("@")[0] / "zona" / "hp_curvas.json").is_file()
    and (
        DATA / "training" / nombre.split("@")[0] / "zona" / "hp_reconstruccion.parquet"
    ).is_file()
    for nombre in AE_REALES
)


def _app(timeout: int = 120) -> AppTest:
    return AppTest.from_file(str(RUNNER), default_timeout=timeout)


# --- Selector ----------------------------------------------------------------
def test_selector_ae_lista_ae_y_koopman_y_las_demas_con_motivo(
    monkeypatch, datos_sinteticos
):
    monkeypatch.setenv("DASH_PAGE", "ae_reconstruccion")

    at = _app()
    at.run()

    assert not at.exception
    opciones = list(at.multiselect(key="ae_campanas").options)
    for prefijo in (
        "aedmd-meteo-mlp-b1",
        "aedmdg-mlp-b05",
        "aedmd-meteo-conv-b0-log",
        "rl-khp-modal —",
        "rl-khp-modal@x5 —",
    ):
        assert any(opcion.startswith(prefijo) for opcion in opciones), opciones
    assert any(item.label.startswith("Fuera de esta sección") for item in at.expander)
    assert any(
        cobertura.MOTIVO_SIN_HP_CURVAS in item.value for item in at.caption
    )


def test_selector_ae_una_campana_en_entrenamiento(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "ae_entrenamiento")

    at = _app()
    at.run()

    assert not at.exception
    assert at.selectbox(key="ae_campana")


# --- Reconstrucción -----------------------------------------------------------
def test_reconstruccion_valida_y_test_con_corte_final(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "ae_reconstruccion")
    at = _app()
    at.session_state["ae_campanas"] = [datos_sinteticos["training"]["ae_fija"]]
    at.run()

    assert not at.exception
    tramo = at.selectbox(key="ae_reconstruccion_tramo")
    assert set(tramo.options) == {"valid", "test"}
    assert tramo.value == "test"
    corte = at.selectbox(key="ae_reconstruccion_corte")
    assert list(corte.options) == ["20", "30"]
    assert str(corte.value) == "30"
    assert len(at.dataframe) == 2  # RMSE y sesgo por mes

    tramo.set_value("valid").run()
    assert not at.exception
    assert len(at.dataframe) == 2


def test_reconstruccion_sigue_la_seleccion(monkeypatch, datos_sinteticos):
    fija = datos_sinteticos["training"]["ae_fija"]
    gec = datos_sinteticos["training"]["ae_gec"]
    monkeypatch.setenv("DASH_PAGE", "ae_reconstruccion")
    at = _app()
    at.run()

    at.multiselect(key="ae_campanas").set_value([fija, gec]).run()

    assert not at.exception
    filas = list(at.dataframe[0].value.index)
    for nombre in (fija, gec):
        corto = calc_campaigns.nombre_corto(nombre)
        assert any(fila.startswith(corto) for fila in filas), filas

    at.multiselect(key="ae_campanas").set_value([gec]).run()

    assert not at.exception
    filas = list(at.dataframe[0].value.index)
    assert any(fila.startswith(calc_campaigns.nombre_corto(gec)) for fila in filas)
    assert all(
        not fila.startswith(calc_campaigns.nombre_corto(fija)) for fila in filas
    )


def test_reconstruccion_abre_con_todo_el_grupo(monkeypatch, datos_sinteticos):
    training = datos_sinteticos["training"]
    khp = training["ae_khp"]
    monkeypatch.setenv("DASH_PAGE", "ae_reconstruccion")
    at = _app()
    at.run()

    at.sidebar.selectbox[0].set_value("Koopman").run()

    assert not at.exception
    assert at.multiselect(key="ae_campanas").value == [khp, f"{khp}@x5"]


def test_reconstruccion_reset_al_cambiar_de_grupo(monkeypatch, datos_sinteticos):
    training = datos_sinteticos["training"]
    monkeypatch.setenv("DASH_PAGE", "ae_reconstruccion")
    at = _app()
    at.run()
    at.multiselect(key="ae_campanas").set_value(
        [training["ae_fija"], training["ae_gec"]]
    ).run()

    at.sidebar.selectbox[0].set_value("AE").run()

    assert not at.exception
    assert set(at.multiselect(key="ae_campanas").value) == {
        training["ae_log"],
        training["ae_fija"],
        training["ae_gec"],
    }


def test_grupo_y_campana_de_ae_se_mantienen(monkeypatch, datos_sinteticos):
    gec = datos_sinteticos["training"]["ae_gec"]
    monkeypatch.setenv("DASH_PAGE", "ae_entrenamiento")
    at = _app()
    at.run()
    at.sidebar.selectbox[0].set_value("AE").run()
    at.selectbox(key="ae_campana").set_value(gec).run()
    memoria = {
        filters.MEMORIA_GRUPO_AE: "AE",
        filters.MEMORIA_CAMPANA_AE: gec,
    }
    assert at.session_state[filters.MEMORIA_GRUPO_AE] == "AE"

    monkeypatch.setenv("DASH_PAGE", "ae_configs")
    otra = _app(timeout=180)
    for clave, valor in memoria.items():
        otra.session_state[clave] = valor
    otra.run()

    assert not otra.exception
    assert otra.session_state[filters.MEMORIA_GRUPO_AE] == "AE"
    assert otra.selectbox(key="ae_campana").value == gec


# --- Entrenamiento ------------------------------------------------------------
def test_entrenamiento_ae_muestra_curvas(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "ae_entrenamiento")
    at = _app()
    at.session_state["ae_campana"] = datos_sinteticos["training"]["ae_fija"]
    at.run()

    assert not at.exception
    assert at.selectbox(key="ae_curvas_ventana").value == "2025-12"
    assert at.selectbox(key="ae_curvas_semilla").value == 0
    assert at.get("plotly_chart")


def test_entrenamiento_log_sin_pred(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "ae_entrenamiento")
    at = _app()
    at.session_state["ae_campana"] = datos_sinteticos["training"]["ae_log"]
    at.run()

    assert not at.exception
    assert any("β = 0" in item.value for item in at.caption)


def test_entrenamiento_koopman_con_epoca_0_combo_fijo_y_curva_pre(
    monkeypatch, datos_sinteticos
):
    khp = datos_sinteticos["training"]["ae_khp"]
    monkeypatch.setenv("DASH_PAGE", "ae_entrenamiento")
    at = _app()
    at.session_state["ae_campana"] = khp
    at.run()

    assert not at.exception
    assert "ae_curvas_combo" not in [widget.key for widget in at.selectbox]
    assert any("Combo: x1_sigmoide" in item.value for item in at.caption)
    assert any("época 0" in item.value for item in at.caption)
    assert at.get("plotly_chart")

    at.session_state["ae_campana"] = f"{khp}@x5"
    at.run()

    assert not at.exception
    assert any("Combo: x5_sigmoide" in item.value for item in at.caption)


def test_figura_entrenamiento_separa_paneles_y_curva_pre_negativa():
    from sinca.dashboard.pages.ae import entrenamiento as pagina

    curvas = pd.DataFrame(
        {
            "epoca": list(range(31)),
            "rec": [0.5] * 31,
            "pred": [0.6] * 31,
            "lin": [0.1] * 31,
            "num_lin": [50.0] * 31,
            "den_lin": [400.0] * 31,
        }
    )
    pre = pd.DataFrame({"epoca": list(range(1, 31)), "rec": [0.85] * 30})

    fig = pagina._figura(curvas, pre)

    assert [traza.name for traza in fig.data] == [
        "rec",
        "pred",
        "lin",
        "precalentado · rec",
        "num_lin",
        "den_lin",
    ]
    assert {traza.name for traza in fig.data if traza.yaxis == "y"} == {
        "rec",
        "pred",
        "lin",
        "precalentado · rec",
    }
    assert {traza.name for traza in fig.data if traza.yaxis == "y2"} == {
        "num_lin",
        "den_lin",
    }
    pre_traza = next(
        traza for traza in fig.data if traza.name == "precalentado · rec"
    )
    assert min(pre_traza.x) == -30
    assert max(pre_traza.x) == -1


# --- Configs ------------------------------------------------------------------
def test_configs_ae_una_fila_marcada(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "ae_configs")
    at = _app()
    at.session_state["ae_campana"] = datos_sinteticos["training"]["ae_fija"]
    at.run()

    assert not at.exception
    tabla = at.dataframe[0].value
    assert len(tabla) == 1
    assert int(tabla["elegida"].sum()) == 1
    assert any("sin_eleccion" in item.value for item in at.caption)


def test_configs_koopman_por_combo(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "ae_configs")
    at = _app()
    at.session_state["ae_campana"] = datos_sinteticos["training"]["ae_khp"]
    at.run()

    assert not at.exception
    tabla = at.dataframe[0].value
    assert len(tabla) == 4
    assert "combo" in tabla.columns
    assert int(tabla["elegida"].sum()) == 1


# --- Smoke `real` con los 7 visibles de AE ------------------------------------
@pytest.mark.real
@pytest.mark.skipif(not HAY_AE, reason="sin los 7 visibles AE/Koopman en data/training")
def test_reconstruccion_con_datos_reales(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    monkeypatch.setenv("DASH_PAGE", "ae_reconstruccion")

    at = AppTest.from_file(str(RUNNER), default_timeout=600)
    at.session_state["ae_campanas"] = list(AE_REALES)
    at.run()

    assert not at.exception, f"Reconstrucción falló: {at.exception}"


@pytest.mark.real
@pytest.mark.skipif(not HAY_AE, reason="sin los 7 visibles AE/Koopman en data/training")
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
