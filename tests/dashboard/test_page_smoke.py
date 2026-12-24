"""Smoke test: todas las páginas del registro renderizan sin error (design 5)."""
from __future__ import annotations

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard.registry import all_pages
from sinca.dashboard.calc import campaigns, cobertura, visibles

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
def test_cada_pagina_renderiza(page, precalc_dmd, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", page.id)

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()

    assert not at.exception, f"{page.title} falló: {at.exception}"


@pytest.mark.real
@pytest.mark.skipif(not HAY_REALES, reason="sin campañas DMD reales en data/training")
def test_energia_con_datos_reales(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    monkeypatch.setenv("DASH_PAGE", "dmd_energia")

    at = AppTest.from_file(str(RUNNER), default_timeout=600)
    at.run()

    assert not at.exception, f"Energía falló con datos reales: {at.exception}"


@pytest.mark.real
@pytest.mark.skipif(not HAY_REALES, reason="sin campañas DMD reales en data/training")
def test_familias_con_datos_reales(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    monkeypatch.setenv("DASH_PAGE", "dmd_familias")

    at = AppTest.from_file(str(RUNNER), default_timeout=600)
    at.run()

    assert not at.exception, f"Familias falló con datos reales: {at.exception}"


@pytest.mark.real
@pytest.mark.skipif(not HAY_VALIDATED, reason="sin data/validated real")
def test_meteo_con_datos_reales(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    monkeypatch.setenv("DASH_PAGE", "meteo")

    at = AppTest.from_file(str(RUNNER), default_timeout=600)
    at.run()

    assert not at.exception, f"Meteo falló con datos reales: {at.exception}"


# Los 10 DMD/DMDc visibles de la sección (`dashboard-relanzamiento`).
MODELOS_DMD = [
    modelo
    for modelo in visibles.cargar(DATA).modelos
    if modelo.familia in ("DMD", "DMDc")
]
TODAS = tuple(visibles.clave(modelo) for modelo in MODELOS_DMD)
HAY_TODAS = bool(TODAS) and all(
    (modelo.carpeta / "zona" / "modos.parquet").is_file()
    for modelo in MODELOS_DMD
)


def _grupos_dmd() -> dict[str, list[str]]:
    return {
        grupo: campaigns.en_grupo(DATA, TODAS, grupo)
        for grupo in campaigns.grupos(DATA, TODAS)
        if grupo != campaigns.TODOS
    }
# Diagnóstico → DMD excluye las log1p (sin SHAP comparable).
CON_SHAP = tuple(
    item.carpeta.name for item in cobertura.seccion(cobertura.DIAGNOSTICO, DATA)[0]
)


@pytest.mark.real
@pytest.mark.skipif(not HAY_TODAS, reason="sin las 11 campañas DMD en data/training")
@pytest.mark.parametrize(
    "page", ("dmd_espectro", "dmd_estabilidad", "dmd_familias", "dmd_energia")
)
def test_paginas_dmd_con_todas(page, monkeypatch):
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    monkeypatch.setenv("DASH_PAGE", page)

    at = AppTest.from_file(str(RUNNER), default_timeout=900)
    at.run()
    assert not at.exception, f"{page} falló: {at.exception}"

    for grupo, campanas in _grupos_dmd().items():
        at.selectbox(key="dmd_grupo").set_value(grupo).run()
        assert not at.exception, f"{page} falló con grupo {grupo}: {at.exception}"
        for campana in campanas:
            at.selectbox(key="dmd_campana").set_value(campana).run()
            assert not at.exception, f"{page} falló con {campana}: {at.exception}"


@pytest.mark.real
@pytest.mark.skipif(not HAY_TODAS, reason="sin las 11 campañas DMD en data/training")
def test_resumen_dmd_con_todas(monkeypatch):
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = AppTest.from_file(str(RUNNER), default_timeout=900)
    at.run()

    assert not at.exception, f"Resumen falló: {at.exception}"
    tabla = at.dataframe[0].value
    etiquetas = campaigns.etiquetas_tabla(TODAS, DATA)
    assert set(etiquetas.values()) <= set(tabla.index)


@pytest.mark.real
@pytest.mark.skipif(not HAY_TODAS, reason="sin las 11 campañas DMD en data/training")
def test_diagnostico_dmd_con_todas(monkeypatch):
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")

    at = AppTest.from_file(str(RUNNER), default_timeout=900)
    at.run()
    assert not at.exception, f"Diagnóstico falló: {at.exception}"
    assert any(
        item.label.startswith("Fuera de esta sección") for item in at.expander
    )
    captions = [item.value for item in at.caption]
    assert any("sin operadores" in texto for texto in captions)
    assert any("log1p" in texto for texto in captions)

    for campana in CON_SHAP:
        at.selectbox(key="diagnostico_dmd_campana").set_value(campana).run()
        assert not at.exception, f"Diagnóstico falló con {campana}: {at.exception}"


def test_pagina_rota_falla(tmp_path):
    rota = tmp_path / "rota.py"
    rota.write_text("raise RuntimeError('rota a proposito')", encoding="utf-8")

    at = AppTest.from_file(str(rota), default_timeout=30)
    at.run()

    assert at.exception


def test_test_con_la_serie_zona(monkeypatch, datos_sinteticos):
    """Iteración I8: con `Zona (media de las 6)`, el horario grafica el `ICAP_zona`."""
    monkeypatch.setenv("DASH_PAGE", "modelos_test")

    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()
    at.selectbox(key="test_serie").set_value("Zona (media de las 6)").run()

    assert not at.exception
    assert not any("Sin horas del tramo test" in item.value for item in at.info)


def test_la_seleccion_del_grupo_sobrevive_al_cambio_de_pagina(monkeypatch, datos_sinteticos):
    """Iteración I4: el grupo y sus campañas vuelven en la página siguiente."""
    monkeypatch.setenv("DASH_PAGE", "modelos_resumen")
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()
    at.selectbox[0].set_value("Referencias").run()
    grupo = at.selectbox[0].value
    campanas = at.multiselect[0].value
    assert campanas
    memoria = {
        "modelos_grupo_memoria": at.session_state["modelos_grupo_memoria"],
        "modelos_campanas_memoria": at.session_state["modelos_campanas_memoria"],
    }

    monkeypatch.setenv("DASH_PAGE", "modelos_ventanas")
    otra = AppTest.from_file(str(RUNNER), default_timeout=180)
    for clave, valor in memoria.items():
        otra.session_state[clave] = valor
    otra.run()

    assert not otra.exception
    assert otra.selectbox[0].value == grupo
    assert otra.multiselect[0].value == campanas


def test_epoca_y_nivel_con_un_par_de_combinacion(monkeypatch, datos_sinteticos):
    """La combinación usa A y B de la selección (design 6)."""
    a = datos_sinteticos["training"]["dmd"]
    b = datos_sinteticos["training"]["dmd_meteo_cal"]
    monkeypatch.setenv("DASH_PAGE", "modelos_epoca")

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.session_state["modelos_grupo_memoria"] = "Todos"
    at.session_state["modelos_campanas_memoria"] = ["dmd", "dmd-meteo-cal"]
    at.session_state["epoca_combinacion_a"] = a
    at.session_state["epoca_combinacion_b"] = b
    at.run()

    assert not at.exception, f"Época y nivel falló con combinación: {at.exception}"
    assert at.selectbox(key="epoca_combinacion_a").value == a
    assert at.selectbox(key="epoca_combinacion_b").value == b
