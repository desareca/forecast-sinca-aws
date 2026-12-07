"""Cierre de `ae-dmd`: las 6 campañas AE + DMDc con datos reales (design 17)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc import campaigns
from sinca.ingest.store import Store
from sinca.train import partition, zona_frame

RAIZ = Path(__file__).resolve().parents[2]
AE = (
    "aedmd-meteo-mlp-b1-20261206-0207",
    "aedmd-meteo-conv-b1-20261206-0209",
    "aedmd-cal-mlp-b1-20261206-0210",
    "aedmd-cal-conv-b1-20261206-0212",
    "aedmd-meteo-mlp-b0-20261206-0213",
    "aedmd-meteo-conv-b0-20261206-0215",
)
# 011 (`dmd-entradas`) y `dmd-ampliado`: deben seguir en la pestaña DMD.
DMD_SIGUEN = (
    "dmd-base-sin-pesos-20261202-0014",
    "dmd-meteo-sin-pesos-20261202-0015",
    "dmda-meteo-sin-pesos-20261205-1958",
    "dmda-meteo-cal-sin-pesos-20261205-1959",
)
HAY_AE = all(
    (RAIZ / "data" / "training" / nombre / "zona" / "reconstruccion.parquet").is_file()
    for nombre in AE
)
HAY_DMD = all(
    (RAIZ / "data" / "training" / nombre / "zona" / "modos.parquet").is_file()
    for nombre in DMD_SIGUEN
)


def _carpeta(campana: str) -> Path:
    return RAIZ / "data" / "training" / campana


@pytest.mark.real
@pytest.mark.skipif(not HAY_AE, reason="sin las 6 campañas ae_dmd en data/")
def test_seis_campanas_en_modelos_y_fuera_de_dmd():
    """Las 6 aparecen en Modelos y ninguna en la pestaña DMD."""
    modelos = {c.nombre for c in campaigns.listar(RAIZ / "data").campanas}
    dmd = {c.nombre for c in campaigns.listar_dmd(RAIZ / "data").campanas}

    assert set(AE) <= modelos
    assert not set(AE) & dmd


@pytest.mark.real
@pytest.mark.skipif(not HAY_DMD, reason="sin las campañas DMD de 011 y dmd-ampliado")
def test_dmd_no_cambia_por_ae_dmd():
    """011 y `dmd-ampliado` siguen cargando en la pestaña DMD."""
    dmd = {c.nombre for c in campaigns.listar_dmd(RAIZ / "data").campanas}

    assert set(DMD_SIGUEN) <= dmd


@pytest.mark.real
@pytest.mark.skipif(not HAY_AE, reason="sin las 6 campañas ae_dmd en data/")
@pytest.mark.parametrize("campana", AE)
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


@pytest.mark.real
@pytest.mark.skipif(not HAY_AE, reason="sin las 6 campañas ae_dmd en data/")
@pytest.mark.parametrize("campana", AE)
def test_reconstruccion_cubre_el_test(campana, monkeypatch):
    """`reconstruccion.parquet`: 6 series, una fila por hora del test, sin columnas vacías.

    El `Store.write_parquet` guarda sin índice, así que las filas se alinean por
    posición con la grilla del test (mismo largo), no por `timestamp`.
    """
    monkeypatch.setenv("SINCA_DATA_DIR", str(RAIZ / "data"))
    zona = _carpeta(campana) / "zona"
    params = json.loads((zona / "params.json").read_text(encoding="utf-8"))
    frame = zona_frame.load(
        Store(str(RAIZ / "data")), entradas=tuple(params["entradas"])
    )
    ventana = zona_frame.ventana_data(frame, partition.TEST_WINDOW)
    ini, fin = ventana.tramos["test"]
    rec = pd.read_parquet(zona / "reconstruccion.parquet")

    assert list(rec.columns) == list(frame.slugs)
    assert len(rec) == fin - ini + 1
    assert not rec.isna().all().any()
    assert rec.notna().any(axis=None)


@pytest.mark.real
@pytest.mark.skipif(not HAY_AE, reason="sin las 6 campañas ae_dmd en data/")
@pytest.mark.parametrize("campana", AE)
def test_configs_con_12_entradas(campana):
    """`configs.json` trae las 12 configs (`d` × ridge) con `rmse_rec` y `lambda_max`."""
    configs = json.loads(
        (_carpeta(campana) / "zona" / "configs.json").read_text(encoding="utf-8")
    )

    assert len(configs["configs"]) == 12
    assert {"control_test", "elegida"} <= set(configs)
    assert all(np.isfinite(c["rmse_rec"]) for c in configs["configs"])
    assert all(c["lambda_max"] < 1 + 1e-9 for c in configs["configs"])
