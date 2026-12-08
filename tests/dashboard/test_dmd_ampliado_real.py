"""Cierre de `dmd-ampliado`: las 2 campañas nuevas con datos reales (design 13)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard import models
from sinca.dashboard.calc import precalc
from sinca.ingest.store import Store
from sinca.train import partition, zona_frame

from conftest import comparar_con_job

RAIZ = Path(__file__).resolve().parents[2]
NUEVAS = (
    "dmda-meteo-sin-pesos-20261205-1958",
    "dmda-meteo-cal-sin-pesos-20261205-1959",
)
HAY_NUEVAS = all(
    (RAIZ / "data" / "training" / nombre / "zona" / "operadores.npz").is_file()
    and (RAIZ / "data" / precalc.PRECALC_DIR / nombre / precalc.SHAP_FILE).is_file()
    for nombre in NUEVAS
)


def _carpeta(campana: str) -> Path:
    return RAIZ / "data" / "training" / campana


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 2 campañas ampliadas en data/")
@pytest.mark.parametrize("campana", NUEVAS)
def test_suma_exacta_ampliado(monkeypatch, campana):
    """Σ SHAP + media = `y_pred` y contra el `predictions.parquet` del job."""
    monkeypatch.setenv("SINCA_DATA_DIR", str(RAIZ / "data"))

    shap = models.load_shap(campana)

    np.testing.assert_allclose(shap.suma(), shap.predicho, rtol=0, atol=1e-6)
    comparar_con_job(shap, _carpeta(campana), atol=1e-4)


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 2 campañas ampliadas en data/")
@pytest.mark.parametrize("campana", NUEVAS)
def test_meteo_guardada_igual_a_reimputada(campana):
    """`zona/meteo_test.parquet` es la meteo con que se predijo el test."""
    zona = _carpeta(campana) / "zona"
    params = json.loads((zona / "params.json").read_text(encoding="utf-8"))
    frame = zona_frame.load(
        Store(str(RAIZ / "data")), entradas=tuple(params["entradas"])
    )
    ventana = zona_frame.ventana_data(frame, partition.TEST_WINDOW)
    guardada = pd.read_parquet(zona / "meteo_test.parquet")

    assert list(guardada.columns) == list(frame.meteo.columns)
    assert guardada.index.equals(ventana.index)
    np.testing.assert_allclose(
        guardada.to_numpy(dtype=float), ventana.meteo, equal_nan=True
    )
    with np.load(zona / "operadores.npz") as operadores:
        np.testing.assert_allclose(
            operadores["test_meteo_media"], ventana.meteo_media
        )
        np.testing.assert_allclose(
            operadores["test_meteo_desv"], ventana.meteo_desv
        )


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 2 campañas ampliadas en data/")
@pytest.mark.parametrize("campana", NUEVAS)
def test_control_test_igual_a_metricas(campana):
    """El control de test de la elegida coincide con `metricas.parquet`."""
    zona = _carpeta(campana) / "zona"
    configs = json.loads((zona / "configs.json").read_text(encoding="utf-8"))
    elegida = configs["control_test"]["elegida"]
    metricas = pd.read_parquet(_carpeta(campana) / "metricas.parquet")
    metricas = metricas[metricas["tramo"] == "test"]

    rmse = metricas[
        (metricas["serie"] == "_campana") & (metricas["metrica"] == "rmse_pond")
    ]
    assert float(rmse["valor"].iloc[0]) == pytest.approx(elegida["rmse_pond"])
    f1 = metricas[
        (metricas["serie"] == "icap_zona")
        & (metricas["metrica"] == "f1")
        & (metricas["ventana"] == "test")
    ]
    assert float(f1["valor"].iloc[0]) == pytest.approx(elegida["f1"])
    tp = metricas[
        (metricas["serie"] == "icap_zona")
        & (metricas["metrica"] == "tp")
        & (metricas["ventana"] == "test")
    ]
    assert int(elegida["dias"]) == int(tp["n"].iloc[0])
