"""Tests de la barra lateral y la página Resumen de DMD (design 8, tramo 2)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard.calc import campaigns
from sinca.dashboard.pages.dmd import espectro

RUNNER = Path(__file__).with_name("_page_runner.py")
AVISO = "Sin campañas DMD"


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _run() -> AppTest:
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()
    return at


def _labels(at: AppTest) -> list[str]:
    return [item.label for item in at.selectbox]


def _campana_sin_zona(root: Path, nombre: str = "lightgbm-x-20260101-0000") -> Path:
    """Campaña apta para Modelos pero sin `zona/` (no es DMD)."""
    folder = root / "training" / nombre
    folder.mkdir(parents=True)
    pd.DataFrame({"campana": [], "serie": []}).to_parquet(
        folder / "metricas.parquet", index=False
    )
    (folder / "resumen.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "estado": "COMPLETA",
                "corridas": [{"run": "pm25-plc2", "estado": "SUCCEEDED"}],
            }
        ),
        encoding="utf-8",
    )
    (folder / "descartes.json").write_text(
        json.dumps({"campana": None, "runs": {}}), encoding="utf-8"
    )
    return folder


def test_selector_solo_ofrece_campanas_dmd(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = _run()

    assert not at.exception
    selector = at.selectbox(key="dmd_campana")
    assert selector.options == [datos_sinteticos["training"]["dmd"]]


def test_banda_y_modo_en_la_barra(monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = _run()

    assert at.selectbox(key="dmd_banda").options == ["diario", "semidiario", "lento"]
    assert at.selectbox(key="dmd_modo").value == 1
    assert "Ventana" not in _labels(at)


def test_espectro_agrega_la_ventana(monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_espectro")

    at = _run()

    assert not at.exception
    ventana = at.selectbox(key="dmd_ventana")
    assert ventana.value == "test"
    assert set(ventana.options) == {"2023-01", "2023-02", "2023-03", "test"}


def test_espectro_con_replicas(monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_espectro")

    at = _run()
    at.selectbox(key="dmd_ventana").set_value("2023-01").run()

    assert not at.exception


def test_espectro_zoom_libre():
    """Sin `scaleanchor`: el zoom estira los ejes; el encuadre inicial es simétrico."""
    ajuste = pd.DataFrame(
        {
            "lambda_re": [-1.4, 0.5],
            "lambda_im": [0.2, -0.9],
            "modulo": [1.41, 1.03],
            "periodo_h": [24.0, 12.0],
            "banda": ["diario", "semidiario"],
            "inestable": [False, False],
        }
    )

    assert espectro._limite(ajuste, pd.DataFrame()) == pytest.approx(1.54)
    figura = espectro._grafico(ajuste, pd.DataFrame())
    margen = figura.layout.margin

    assert figura.layout.yaxis.scaleanchor is None
    assert tuple(figura.layout.xaxis.range) == pytest.approx((-1.54, 1.54))
    assert tuple(figura.layout.yaxis.range) == pytest.approx((-1.54, 1.54))
    # Área de dibujo cuadrada: con ejes de igual rango el círculo sale círculo.
    assert (
        figura.layout.width - margen.l - margen.r
        == figura.layout.height - margen.t - margen.b
    )


def test_familia_y_semilla_solo_con_mas_de_un_valor(monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = _run()

    labels = _labels(at)
    assert "Familia" not in labels
    assert "Semilla" not in labels


def test_familia_multiple_se_ofrece(monkeypatch, datos_sinteticos, tmp_path):
    origen = Path(datos_sinteticos["root"]) / "training" / datos_sinteticos["training"]["dmd"]
    destino = tmp_path / "training" / "dmd-dos-familias"
    shutil.copytree(origen, destino)
    path = destino / "zona" / "modos.parquet"
    frame = pd.read_parquet(path)
    frame.loc[frame.index % 2 == 0, "familia"] = "ae-dmd"
    frame.to_parquet(path, index=False)
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = _run()

    assert not at.exception
    assert at.selectbox(key="dmd_familia").options == ["ae-dmd", "dmd"]


def test_sin_campanas_dmd_muestra_aviso(monkeypatch, tmp_path):
    _campana_sin_zona(tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = _run()

    assert not at.exception
    assert campaigns.listar_dmd(tmp_path).campanas == ()
    assert any(AVISO in item.value for item in at.info)


def test_familias_solo_campana_en_la_barra(monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_familias")

    at = _run()

    assert not at.exception
    claves = {item.key for item in at.selectbox}
    assert "dmd_campana" in claves
    assert {
        "dmd_banda",
        "dmd_modo",
        "dmd_familia",
        "dmd_semilla",
    }.isdisjoint(claves)


def test_familias_filtros_y_vistas(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_familias")

    at = _run()

    assert not at.exception
    assert at.radio(key="familias_umbral").value == 0.9
    assert at.selectbox(key="familias_persistencia").value == 30
    assert at.slider(key="familias_modulo").value == pytest.approx(0.85)
    assert any("Sin familias tras los filtros" in item.value for item in at.info)

    # El fixture trae 4 ventanas: ningún umbral de persistencia (10 a 37) deja
    # familias visibles, así que el aviso se mantiene.
    at.selectbox(key="familias_persistencia").set_value(10).run()

    assert not at.exception
    assert any("Sin familias tras los filtros" in item.value for item in at.info)


def test_resumen_compara_campanas(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = _run()

    assert not at.exception
    tabla = at.dataframe[0].value
    assert list(tabla.columns) == [datos_sinteticos["training"]["dmd"]]
    assert "|λ| modo 1 diario (test)" in tabla.index
