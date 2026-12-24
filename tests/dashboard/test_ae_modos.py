"""Tests de AE en Dinámica: autovalores de `A`, selector y páginas (tramo 5)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard import models
from sinca.dashboard.calc import ae_modos, cobertura, visibles

RUNNER = Path(__file__).with_name("_page_runner.py")


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def test_autovalores_diagonal_0_9_y_0_5():
    out = ae_modos.preparar({"2023-01_s0_A": np.diag([0.9, 0.5])})

    assert set(out["ventana"]) == {"2023-01"}
    assert set(out["semilla"]) == {0}
    assert sorted(out["modulo"].tolist(), reverse=True) == pytest.approx([0.9, 0.5])
    fila = out[np.isclose(out["modulo"], 0.9)].iloc[0]
    assert fila["vida_media_h"] == pytest.approx(math.log(0.5) / math.log(0.9))
    assert np.isinf(fila["periodo_h"])
    assert fila["banda"] == "lento"


def test_modelos_carga_modos_ae_de_operadores(datos_sinteticos):
    campana = datos_sinteticos["training"]["ae_fija"]

    frame = models.load_ae_modos(campana)

    assert set(frame["ventana"]) == {"2023-01", "2023-02", "2023-03", "test"}
    assert set(frame["semilla"]) == {0, 1}
    assert {
        "lambda_re",
        "lambda_im",
        "modulo",
        "periodo_h",
        "vida_media_h",
        "banda",
    } <= set(frame.columns)


def test_cobertura_ae_en_dinamica_y_fuera_de_dmd(datos_sinteticos):
    root = datos_sinteticos["root"]
    campana = datos_sinteticos["training"]["ae_fija"]
    modelo = next(
        item for item in visibles.cargar(root).modelos if item.carpeta.name == campana
    )

    assert cobertura.motivo(cobertura.DINAMICA, modelo) is None
    assert cobertura.motivo(cobertura.DMD, modelo) == (
        "sin modos DMD: modelo ae_dmd"
    )


def test_espectro_acepta_ae_con_aviso_sin_peso_ni_bootstrap(
    datos_sinteticos, monkeypatch
):
    campana = datos_sinteticos["training"]["ae_fija"]
    monkeypatch.setenv("DASH_PAGE", "dmd_espectro")

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()
    at.selectbox(key="dmd_campana").set_value(campana).run()

    assert not at.exception
    labels = [item.label for item in at.selectbox]
    assert "Semilla" in labels
    assert "Familia" not in labels
    assert "Corte" not in labels
    assert "Momento" not in labels
    assert at.selectbox(key="ae_semilla").value in (0, 1)
    assert any(
        "no guarda peso por serie ni bootstrap" in item.value for item in at.info
    )


def test_estabilidad_acepta_ae_con_aviso_sin_bootstrap(
    datos_sinteticos, monkeypatch
):
    campana = datos_sinteticos["training"]["ae_fija"]
    monkeypatch.setenv("DASH_PAGE", "dmd_estabilidad")

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()
    at.selectbox(key="dmd_campana").set_value(campana).run()

    assert not at.exception
    assert any("AE no tiene" in item.value for item in at.caption)
    assert any(
        "no tiene bootstrap, peso por serie ni Φ" in item.value for item in at.info
    )
