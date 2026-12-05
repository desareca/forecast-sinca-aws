"""Checks de MP y de imputación de la página Meteo (design 6 y 14)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard.calc import meteo, meteo_imputacion, quality
from sinca.dashboard.data import (
    load_calidad_imputacion,
    load_imputacion,
    load_meteo_zona,
    load_sinca,
)

RUNNER = Path(__file__).with_name("_page_runner.py")
RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"
HAY_VALIDATED = (DATA / "validated" / "sinca").is_dir()


def _at(monkeypatch, timeout: int = 180) -> AppTest:
    monkeypatch.setenv("DASH_PAGE", "meteo")
    at = AppTest.from_file(str(RUNNER), default_timeout=timeout)
    at.run()
    return at


def test_check_mp_activo_no_falla(monkeypatch):
    at = _at(monkeypatch)

    at.checkbox(key="meteo_mp").check()
    at.run()

    assert not at.exception, f"Meteo con MP falló: {at.exception}"


def test_pct_con_mp_no_supera_al_solo_meteo_con_fixture():
    zona = load_meteo_zona()
    series = list(zona.meteo.columns)

    solo = meteo.por_ventana(zona.meteo, series).set_index("ventana")["pct"]
    con_mp = (
        meteo.por_ventana(
            zona.meteo, series, mp=(zona.values, zona.observado, 96)
        )
        .set_index("ventana")["pct"]
    )

    assert (con_mp <= solo).all()


def test_check_imputacion_completitud_no_falla_ni_baja(monkeypatch):
    at = _at(monkeypatch)

    at.checkbox(key="meteo_imp_comp").check()
    at.run()

    assert not at.exception, f"Completitud con imputación falló: {at.exception}"

    sinca = load_sinca("completo")
    stamps = pd.to_datetime(sinca["timestamp"])
    span = (stamps.min(), stamps.max())
    variables = meteo.meteo_variables(sinca)
    sin = quality.monthly_completeness(sinca, pollutants=variables, span=span)
    con = quality.monthly_completeness(
        meteo_imputacion.sinca_imputado(sinca, load_imputacion()),
        pollutants=variables,
        span=span,
    )
    comparacion = sin.merge(con, on=["serie", "mes"], suffixes=("_sin", "_con"))
    assert len(comparacion) == len(sin)
    assert (comparacion["completitud_con"] >= comparacion["completitud_sin"] - 1e-9).all()


def test_check_imputacion_estado_no_falla_ni_baja(monkeypatch):
    at = _at(monkeypatch)

    at.checkbox(key="meteo_imp_estado").check()
    at.run()

    assert not at.exception, f"Estado con imputación falló: {at.exception}"

    zona = load_meteo_zona()
    series = list(zona.meteo.columns)
    sin = meteo.por_ventana(zona.meteo, series)
    con = meteo.por_ventana(meteo.con_imputacion(zona, load_imputacion()).meteo, series)
    assert (con["pct"] >= sin["pct"] - 1e-9).all()


def test_calidad_de_la_imputacion_con_fixture(monkeypatch):
    at = _at(monkeypatch)

    assert not at.exception, f"Calidad falló: {at.exception}"
    tabla, ajustes = load_calidad_imputacion()
    assert not tabla.empty
    assert not ajustes.empty
    assert at.selectbox(key="meteo_cal_variable").value == "Todas"
    assert at.selectbox(key="meteo_cal_largo").value == "todos"


@pytest.mark.real
@pytest.mark.skipif(not HAY_VALIDATED, reason="sin data/validated real")
def test_meteo_imputacion_con_datos_reales(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    monkeypatch.setenv("DASH_PAGE", "meteo")

    at = AppTest.from_file(str(RUNNER), default_timeout=900)
    at.run()
    at.checkbox(key="meteo_imp_comp").check()
    at.run()
    at.checkbox(key="meteo_imp_estado").check()
    at.run()

    assert not at.exception, f"Meteo con imputación falló: {at.exception}"
