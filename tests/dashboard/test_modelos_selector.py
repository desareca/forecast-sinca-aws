"""Selector de Modelos visibles y páginas con sufijos de calibración."""
from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard import filters
from sinca.dashboard.calc import campaigns, visibles

RUNNER = Path(__file__).with_name("_page_runner.py")
PAGES = (
    "modelos_resumen",
    "modelos_ventanas",
    "modelos_test",
    "modelos_epoca",
    "modelos_episodios",
    "modelos_diagnostico",
)


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _run(page: str, *, estado: dict | None = None, timeout: int = 180) -> AppTest:
    at = AppTest.from_file(str(RUNNER), default_timeout=timeout)
    for clave, valor in (estado or {}).items():
        at.session_state[clave] = valor
    at.run()
    return at


def _calibracion(at: AppTest, modelo: str = "sel-lgbm"):
    """Selector de calibración de un modelo (sin clave de widget)."""
    return next(
        item
        for item in at.selectbox
        if item.label == f"Calibración · {modelo}"
    )


def test_selector_abre_en_comunes_y_sin_selectores_en_baseline(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "modelos_resumen")

    at = _run("modelos_resumen")

    assert not at.exception
    assert at.radio(key="modelos_horas").value == "Comunes (horas comunes)"
    assert at.selectbox[0].options[0] == campaigns.TODOS
    assert {"AE", "DMD", "DMDc", "Referencias"} <= set(at.selectbox[0].options)
    assert set(at.multiselect[0].value) == {
        "persistencia",
        "lightgbm-a",
        "lightgbm-b",
    }
    assert not any(
        (item.key or "").startswith("modelos_cal_")
        for item in at.sidebar.selectbox
    )


def test_grupo_filtra_por_familia(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "modelos_resumen")

    at = _run("modelos_resumen")
    at.selectbox[0].set_value("DMDc").run()

    assert not at.exception
    assert set(at.multiselect[0].value) == {
        "dmd-base96",
        "dmd-cal",
        "dmd-meteo-cal",
        "dmda-meteo-log",
    }


def test_selector_de_calibracion_y_memoria_entre_paginas(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "modelos_resumen")

    at = _run("modelos_resumen")
    at.multiselect[0].set_value(["sel-lgbm"]).run()

    assert not at.exception
    selector = _calibracion(at)
    assert selector.options == list(visibles.CALIBRACIONES)
    assert selector.value == visibles.SIN_CALIBRAR
    assert any(
        opcion.startswith("sel-lgbm · sin calibrar —")
        for opcion in at.multiselect[0].options
    )

    selector.set_value("V0").run()

    assert not at.exception
    assert at.session_state[filters.MEMORIA_CALIBRACION] == {"sel-lgbm": "V0"}
    assert [item.label for item in at.metric] == ["sel-lgbm · V0"]
    memoria = dict(at.session_state[filters.MEMORIA_CALIBRACION])

    monkeypatch.setenv("DASH_PAGE", "modelos_ventanas")
    otra = _run(
        "modelos_ventanas",
        estado={
            filters.MEMORIA_GRUPO: "Todos",
            filters.MEMORIA_CAMPANAS: ["sel-lgbm"],
            filters.MEMORIA_CALIBRACION: memoria,
        },
    )

    assert not otra.exception
    assert _calibracion(otra).value == "V0"
    assert otra.multiselect[0].value == ["sel-lgbm"]


@pytest.mark.parametrize(
    "sufijo, elegidos, calibraciones, etiqueta",
    [
        (
            "@v0",
            ["dmd", "sel-lgbm"],
            {"sel-lgbm": "V0"},
            "sel-lgbm · V0",
        ),
        (
            "@x5",
            ["dmd", "sel-lgbm@x5"],
            {},
            "sel-lgbm@x5 · sin calibrar",
        ),
        (
            "@x5v241",
            ["dmd", "sel-lgbm@x5"],
            {"sel-lgbm@x5": "V2+V4+V1"},
            "sel-lgbm@x5 · V2+V4+V1",
        ),
    ],
)
@pytest.mark.parametrize("page", PAGES)
def test_paginas_modelos_con_sufijos(
    monkeypatch, datos_sinteticos, page, sufijo, elegidos, calibraciones, etiqueta
):
    monkeypatch.setenv("DASH_PAGE", page)

    at = _run(
        page,
        estado={
            filters.MEMORIA_GRUPO: "Todos",
            filters.MEMORIA_CAMPANAS: elegidos,
            filters.MEMORIA_CALIBRACION: calibraciones,
        },
    )

    assert not at.exception, f"{page} falló con {sufijo}: {at.exception}"
    if page == "modelos_resumen":
        assert etiqueta in [item.label for item in at.metric]


def test_calibracion_se_recuerda_entre_paginas(monkeypatch, datos_sinteticos):
    """Resumen → Ventanas → Test → Época conserva la calibración elegida."""
    monkeypatch.setenv("DASH_PAGE", "modelos_resumen")
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()
    at.multiselect[0].set_value(["sel-lgbm"]).run()
    _calibracion(at).set_value("V2+V4+V1").run()

    for page in ("modelos_ventanas", "modelos_test", "modelos_epoca"):
        monkeypatch.setenv("DASH_PAGE", page)
        at.run()
        assert not at.exception
        assert _calibracion(at).value == "V2+V4+V1"
        assert at.multiselect[0].value == ["sel-lgbm"]
        assert at.session_state[filters.MEMORIA_CALIBRACION] == {
            "sel-lgbm": "V2+V4+V1"
        }


def test_memoria_calibracion_gana_a_un_widget_viejo(monkeypatch, datos_sinteticos):
    """Al pasar de Ventanas a Test un widget viejo no pisa la memoria."""
    monkeypatch.setenv("DASH_PAGE", "modelos_test")

    at = _run(
        "modelos_test",
        estado={
            filters.MEMORIA_GRUPO: "Todos",
            filters.MEMORIA_CAMPANAS: ["sel-lgbm"],
            filters.MEMORIA_CALIBRACION: {"sel-lgbm": "V2+V4+V1"},
            "modelos_cal_sel-lgbm": "sin calibrar",
        },
    )

    assert not at.exception
    assert _calibracion(at).value == "V2+V4+V1"
    assert any(
        "sel-lgbm · V2+V4+V1" in opcion
        for opcion in at.multiselect[0].options
    )


