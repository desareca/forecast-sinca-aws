"""Tests de la página Resumen: fixture sintético y `data/training/` real (tramo 2)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard.calc import campaigns, model_summary, visibles
from sinca.dashboard.pages.modelos import resumen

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

    baseline = list(datos_sinteticos["training"]["baseline"])
    etiquetas = campaigns.etiquetas_tabla(baseline, Path(datos_sinteticos["root"]))
    cortas = [etiquetas[nombre] for nombre in baseline]
    assert not at.exception
    # Iteración I7: los nombres de campaña van con el descriptivo.
    assert [item.label for item in at.metric] == cortas
    assert {item.value for item in at.subheader} >= SUBHEADERS
    assert len(at.dataframe) == 7  # rmse_pond, 5 métricas de la grilla e ICAP_zona
    # Campaña es la columna de filas (sin índice 0, 1, 2); tramo y serie en
    # encabezado de dos niveles.
    tabla = at.dataframe[0].value
    assert tabla.index.name == "Campaña"
    assert set(tabla.index) == set(cortas)
    etiquetas_serie = [
        resumen.SERIE_LABEL.get(serie, serie)
        for serie in model_summary.SERIES
    ]
    assert list(tabla.columns) == [
        *(("test", serie) for serie in etiquetas_serie),
        *(("valid", serie) for serie in etiquetas_serie),
    ]
    icap = at.dataframe[6].value
    assert list(icap.columns) == [
        "Campaña",
        "Tramo",
        *model_summary.ICAP_METRICAS,
    ]
    # Iteración I4: una métrica por expander.
    assert [item.label for item in at.expander] == [
        "rmse",
        "mae",
        "sesgo",
        "rmse_picos",
        "sesgo_picos",
    ]


def test_tarjetas_en_filas_de_cuatro():
    """Iteración I11: las tarjetas que no caben pasan a la fila siguiente."""
    assert resumen._bloques(list("abcdefgh")) == [
        list("abcd"),
        list("efgh"),
    ]
    assert resumen._bloques(list("abc")) == [list("abc")]
    assert resumen._bloques([]) == []


def test_resumen_filtra_por_grupo(pagina, datos_sinteticos):
    at = _run()

    grupo = at.selectbox[0]
    assert grupo.options[0] == campaigns.TODOS
    assert {"AE", "DMD", "DMDc", "Referencias"} <= set(grupo.options)
    assert all(
        opcion == campaigns.TODOS or not re.search(r"\d{4}-\d{2}-\d{2}|\(\d+\)", opcion)
        for opcion in grupo.options
    )

    grupo.set_value("Referencias").run()

    assert not at.exception
    assert set(at.multiselect[0].value) == {
        "persistencia",
        "lightgbm-a",
        "lightgbm-b",
        "sel-lgbm",
        "sel-lgbm@x5",
    }


@pytest.mark.real
@pytest.mark.skipif(not REAL.is_dir(), reason="sin data/training/ real")
def test_resumen_con_datos_reales(pagina, monkeypatch):
    monkeypatch.setenv("SINCA_DATA_DIR", "data")

    at = _run()

    assert not at.exception
    etiquetas = campaigns.etiquetas_tabla(campaigns.BASELINE, REAL.parent)
    valores = {item.label: item.value for item in at.metric}
    assert valores[etiquetas[campaigns.BASELINE[0]]] == "25.11"
    assert valores[etiquetas[campaigns.BASELINE[1]]] == "23.58"
    assert valores[etiquetas[campaigns.BASELINE[2]]] == "23.26"
    # El grupo es la familia del modelo (`dashboard-relanzamiento`).
    grupos = [campaigns.TODOS, *visibles.FAMILIAS_ORDEN]
    assert at.selectbox[0].value == campaigns.TODOS
    assert list(at.selectbox[0].options) == grupos


def test_resumen_tablas_con_campana_completa_x5_y_calibracion(
    monkeypatch, datos_sinteticos
):
    monkeypatch.setenv("DASH_PAGE", "modelos_resumen")
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.session_state["modelos_grupo_memoria"] = "Todos"
    at.session_state["modelos_campanas_memoria"] = ["sel-lgbm@x5"]
    at.session_state["modelos_calibracion_memoria"] = {
        "sel-lgbm@x5": "V2+V4+V1"
    }
    at.run()

    assert not at.exception
    etiqueta = "sel-lgbm@x5 · V2+V4+V1"
    tablas = [item.value for item in at.dataframe]
    assert tablas
    for tabla in tablas:
        if tabla.index.name == "Campaña":
            assert etiqueta in set(tabla.index)
        else:
            assert etiqueta in set(tabla["Campaña"])


def test_tarjeta_de_alterna_muestra_estado_de_la_base(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "modelos_resumen")
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.session_state["modelos_grupo_memoria"] = "Todos"
    at.session_state["modelos_campanas_memoria"] = ["sel-lgbm@x5"]
    at.session_state["modelos_calibracion_memoria"] = {
        "sel-lgbm@x5": "V2+V4+V1"
    }
    at.run()

    assert not at.exception
    captions = [item.value for item in at.caption]
    assert any("COMPLETA" in texto for texto in captions), captions


def test_icap_zona_sin_columna_de_indice(pagina, datos_sinteticos, monkeypatch):
    capturadas = []
    original = resumen.st.dataframe

    def espia(*args, **kwargs):
        capturadas.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(resumen.st, "dataframe", espia)
    at = _run()

    assert not at.exception
    assert len(capturadas) == 7
    assert capturadas[6].get("hide_index") is True


def test_icap_zona_trae_f1_fn_y_fp(pagina, datos_sinteticos):
    at = _run()

    assert not at.exception
    icap = at.dataframe[6].value
    assert {"f1", "fn", "fp"} <= set(icap.columns)
    assert all(isinstance(valor, str) for valor in icap["fn"])
    assert all(
        valor == "-" or valor.lstrip("-").isdigit()
        for valor in icap["fp"]
    )
    rmse_valid = list(icap[icap["Tramo"] == "valid"]["rmse"])
    assert rmse_valid and all(" ± " in valor for valor in rmse_valid)

