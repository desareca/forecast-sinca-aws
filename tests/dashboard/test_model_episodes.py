"""Tests de `dashboard/calc/model_episodes.py` (design 5)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import streamlit as st

from sinca.dashboard import models
from sinca.dashboard.calc import campaigns, model_episodes
from sinca.train import compare

REAL = Path("data/training")


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def test_kpis_con_la_matriz_conocida():
    valores = model_episodes.kpis(tp=8, fn=2, fp=4, tn=86)

    assert valores["recall"] == pytest.approx(0.80)
    assert valores["precision"] == pytest.approx(0.6667, abs=1e-4)
    assert valores["f1"] == pytest.approx(0.7273, abs=1e-4)
    assert valores["accuracy"] == pytest.approx(0.94)
    assert valores["falsas_alarmas"] == pytest.approx(4 / 90)


def _stored(root, campana: str) -> pd.DataFrame:
    frame = pd.read_parquet(Path(root) / "training" / campana / "metricas.parquet")
    sub = frame[
        (frame["serie"] == "icap_zona")
        & (frame["metrica"].isin(["recall", "precision"]))
    ]
    return sub.set_index(["ventana", "tramo", "metrica"])


def _compara_con_metricas(root, campanas) -> None:
    predicciones = models.load_predictions(campanas, compare.TODAS)
    assert predicciones.error is None

    zonas = model_episodes.zonas(predicciones.por_campana)
    assert zonas.sin_icap == ()

    for campana in campanas:
        stored = _stored(root, campana)
        for tramo, ventana in (("valid", "total"), ("test", "test")):
            fila = model_episodes.confusion(zonas, tramo)
            fila = fila[fila["campana"] == campana].iloc[0]
            for metrica in ("recall", "precision"):
                key = (ventana, tramo, metrica)
                esperado = (
                    float(stored.loc[key, "valor"]) if key in stored.index else float("nan")
                )
                assert fila[metrica] == pytest.approx(esperado, nan_ok=True)


def test_recall_y_precision_coinciden_con_metricas(datos_sinteticos):
    _compara_con_metricas(
        datos_sinteticos["root"], tuple(datos_sinteticos["training"]["baseline"])
    )


@pytest.mark.real
@pytest.mark.skipif(not REAL.is_dir(), reason="sin data/training/ real")
def test_recall_y_precision_reales_coinciden(monkeypatch):
    monkeypatch.setenv("SINCA_DATA_DIR", "data")
    st.cache_data.clear()

    _compara_con_metricas(Path("data"), campaigns.BASELINE)


def test_franja_y_dias_con_fallo(datos_sinteticos):
    campanas = tuple(datos_sinteticos["training"]["baseline"])
    predicciones = models.load_predictions(campanas, compare.TODAS)
    zonas = model_episodes.zonas(predicciones.por_campana)

    dias = model_episodes.franja(zonas, "valid")
    assert set(dias["campana"]) == set(campanas)
    assert set(dias["estado"]) <= set(model_episodes.ESTADOS)

    fallos = model_episodes.dias_con_fallo(dias, campanas[0])
    assert set(fallos["campana"]) <= {campanas[0]}
    assert set(fallos["estado"]) <= set(model_episodes.FALLOS)
