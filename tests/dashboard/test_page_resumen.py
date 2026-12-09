"""Tests de la página Resumen: fixture sintético y `data/training/` real (tramo 2)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard.calc import campaigns, model_summary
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
    # Iteración I3: campañas en las filas; (tramo, serie) en las columnas.
    tabla = at.dataframe[0].value
    assert list(tabla.index.names) == ["Campaña"]
    assert set(tabla.index) == set(cortas)
    assert list(tabla.columns.names) == ["Tramo", "Serie"]
    assert {tramo for tramo, _ in tabla.columns} == {"test", "valid"}
    assert [serie for tramo, serie in tabla.columns if tramo == "test"] == [
        *model_summary.SERIES[:-1],
        "promedio",
    ]
    icap = at.dataframe[6].value
    assert list(icap.index.names) == ["Campaña", "Tramo"]
    assert list(icap.columns) == list(model_summary.ICAP_METRICAS)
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
    # Iteración I6: cada opción es solo el contenido del grupo, sin fecha ni cuenta.
    assert all(
        opcion == campaigns.TODOS or not re.search(r"\d{4}-\d{2}-\d{2}|\(\d+\)", opcion)
        for opcion in grupo.options
    )
    assert any("Persistencia" in opcion for opcion in grupo.options)

    grupo.set_value("2026-11-27").run()

    assert not at.exception
    assert at.multiselect[0].value == [datos_sinteticos["training"]["baseline"][0]]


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
    # Iteraciones I4 e I6: el grupo no lleva `key` y la opción muestra solo su
    # contenido; el valor sigue siendo la fecha del grupo.
    grupos = campaigns.grupos(
        [item.nombre for item in campaigns.listar(REAL.parent).campanas]
    )
    assert at.selectbox[0].value == campaigns.TODOS
    assert "2026-12-02" in grupos
    assert len(at.selectbox[0].options) == len(grupos)
