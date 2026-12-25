"""El precálculo DMD con datos reales (design 8, tarea 8.2)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from sinca.dashboard import models
from sinca.dashboard.calc import (
    atribucion,
    campaigns,
    cobertura,
    dmd_shap,
    empuje,
    modes,
    precalc,
    visibles,
)
from sinca.ingest.store import Store

from conftest import comparar_con_job

RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"
HAY_TRAINING = (DATA / "training").is_dir()

# Campañas de la sección DMD (sin las log1p, que no llevan SHAP) con su
# `shap.npz` ya escrito por `scripts/precalc_dmd.py`.
CAMPANAS = tuple(
    item.carpeta.name
    for item in cobertura.seccion(cobertura.DMD, DATA)[0]
    if not campaigns.es_log(item.carpeta)
    and (DATA / precalc.PRECALC_DIR / item.carpeta.name / precalc.SHAP_FILE).is_file()
)

# Referencias de la equivalencia: una 009 y una ampliada con calendario.
REFERENCIA_009 = "dmd-sin-pesos-20261129-0125"
AMPLIADA_CAL = "dmda-meteo-cal-sin-pesos-20261205-1959"
REFERENCIAS = (REFERENCIA_009, AMPLIADA_CAL)


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _zona(campana: str) -> Path:
    return DATA / campaigns.TRAINING_DIR / campana / campaigns.ZONA_DIR


@pytest.mark.real
@pytest.mark.skipif(not CAMPANAS, reason="sin el precálculo DMD en data/")
@pytest.mark.parametrize("campana", CAMPANAS)
def test_precalculo_iguala_el_job(monkeypatch, campana):
    """Σ SHAP + media leídos del precálculo = `y_pred` del job (atol 1e-4)."""
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))

    shap = models.load_shap(campana)

    np.testing.assert_allclose(shap.suma(), shap.predicho, rtol=0, atol=1e-4)
    comparar_con_job(shap, DATA / campaigns.TRAINING_DIR / campana, atol=1e-4)


@pytest.mark.real
@pytest.mark.parametrize("campana", REFERENCIAS)
@pytest.mark.skipif(
    not all(campana in CAMPANAS for campana in REFERENCIAS),
    reason="sin las campañas de referencia con precálculo en data/",
)
def test_precalculo_igual_al_calculo_directo(campana):
    """El SHAP, la condición y el empuje guardados igualan al cálculo directo."""
    store = Store(str(DATA))
    zona = _zona(campana)

    shap = dmd_shap.leer(precalc.leer(DATA, campana, precalc.SHAP_FILE))
    directo = dmd_shap.cargar(store, zona, campana)
    assert shap.campana == campana
    assert shap.horas.equals(directo.horas)
    assert shap.salidas == directo.salidas
    assert [(g.serie, g.ini, g.fin, g.tipo) for g in shap.grupos] == [
        (g.serie, g.ini, g.fin, g.tipo) for g in directo.grupos
    ]
    np.testing.assert_allclose(shap.shap, directo.shap, rtol=0, atol=1e-6)
    np.testing.assert_allclose(shap.predicho, directo.predicho, rtol=0, atol=1e-6)
    np.testing.assert_allclose(shap.suma(), shap.predicho, rtol=0, atol=1e-6)

    doc = json.loads(
        precalc.leer(DATA, campana, precalc.CONDICION_FILE).read_text(
            encoding="utf-8"
        )
    )
    with np.load(zona / campaigns.OPERADORES_FILE) as data:
        esperado = {
            nombre[:-2]: modes.condicion(data[nombre])
            for nombre in data.files
            if nombre.endswith("_K")
        }
    assert doc == pytest.approx(esperado)

    if "calendario" in campaigns.zona_info(zona.parent).entradas and precalc.existe(
        DATA, campana, precalc.EMPUJE_FILE
    ):
        leido = pd.read_parquet(precalc.leer(DATA, campana, precalc.EMPUJE_FILE))
        pd.testing.assert_frame_equal(
            leido, empuje.calcular(store, zona), check_dtype=False
        )


@pytest.mark.real
@pytest.mark.skipif(not HAY_TRAINING, reason="sin data/training real")
def test_precalc_redes_en_los_siete(monkeypatch):
    """Los 7 visibles `rl-*` traen el precálculo de redes y se leen."""
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    catalogo = visibles.cargar(DATA)
    modelos = [item for item in catalogo.modelos if item.id.startswith("rl-")]
    claves = [visibles.clave(item, visibles.SIN_CALIBRAR) for item in modelos]
    assert len(claves) == 7

    for item, clave in zip(modelos, claves):
        meta = models.load_atribucion_meta(clave)
        tabla = models.load_atribucion(clave)
        assert list(tabla.columns) == list(dmd_shap.APORTES_COLUMNS), clave
        assert meta["recon_max"] <= atribucion.ATOL_RECON, clave
        assert meta["error_completitud_medio"] <= atribucion.MAX_COMPLETITUD_MEDIA
        assert meta["error_completitud_max"] <= atribucion.MAX_COMPLETITUD_MAX
        assert not models.load_energia(clave).empty, clave
        assert not models.load_reparto(clave).empty, clave
        assert len(models.load_condicion(clave)) == 37, clave
        if item.familia == "Koopman":
            assert not models.load_ventanas(clave).empty, clave
            assert not models.load_pares(clave).empty, clave
            assert models.load_forma(clave, "test").ndim == 2, clave
