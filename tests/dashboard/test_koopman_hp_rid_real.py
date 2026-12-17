"""Cierre de `koopman-ridge`: las 4 campanas `khp-rid-*` (design 14)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc import cobertura

RAIZ = Path(__file__).resolve().parents[2]
CAMPANAS = (
    "khp-rid-a-20261216-2351",
    "khp-rid-b-20261216-2350",
    "khp-rid-c-20261216-2354",
    "khp-rid-d-20261216-2353",
)
CORTES = {5, 10, 15, 30}
HAY_CUATRO = all(
    (RAIZ / "data" / "training" / nombre / "zona" / "verificacion.json").is_file()
    for nombre in CAMPANAS
)


def _zona(campana: str) -> Path:
    return RAIZ / "data" / "training" / campana / "zona"


@pytest.mark.real
@pytest.mark.skipif(not HAY_CUATRO, reason="sin las 4 campanas khp-rid en data/")
@pytest.mark.parametrize("campana", CAMPANAS)
def test_busqueda_fuera_de_modelos(campana):
    """Las 4 campanas cargan en cobertura con motivo de busqueda."""
    incluidas, fuera = cobertura.seccion(cobertura.MODELOS, RAIZ / "data")
    nombres = {item.nombre for item in incluidas}
    motivos = {item.nombre: motivo for item, motivo in fuera}

    assert campana not in nombres
    assert motivos[campana] == cobertura.MOTIVO_BUSQUEDA
    assert cobertura.motivo(cobertura.MODELOS, _zona(campana).parent) == (
        cobertura.MOTIVO_BUSQUEDA
    )


@pytest.mark.real
@pytest.mark.skipif(not HAY_CUATRO, reason="sin las 4 campanas khp-rid en data/")
@pytest.mark.parametrize("campana", CAMPANAS)
def test_configs_y_semillas(campana):
    """`configs.json` trae 8 filas y `por_semilla` de 3."""
    doc = json.loads((_zona(campana) / "configs.json").read_text(encoding="utf-8"))
    filas = doc["configs"]

    assert len(filas) == 8
    for fila in filas:
        assert fila["semillas"] == [0, 1, 2]
        assert [item["semilla"] for item in fila["por_semilla"]] == [0, 1, 2]


@pytest.mark.real
@pytest.mark.skipif(not HAY_CUATRO, reason="sin las 4 campanas khp-rid en data/")
@pytest.mark.parametrize("campana", CAMPANAS)
def test_verificacion_sin_faltantes(campana):
    """`verificacion.json` sin faltantes ni vacios."""
    doc = json.loads(
        (_zona(campana) / "verificacion.json").read_text(encoding="utf-8")
    )

    assert doc == {"faltan": [], "vacios": []}


@pytest.mark.real
@pytest.mark.skipif(not HAY_CUATRO, reason="sin las 4 campanas khp-rid en data/")
@pytest.mark.parametrize("campana", CAMPANAS)
def test_redes_de_busqueda(campana):
    """La busqueda guarda las 40 redes pedidas (5 ventanas x 2 combos x 4 cortes)."""
    redes = _zona(campana) / "redes"

    assert len(list(redes.glob("*.pt"))) == 40


@pytest.mark.real
@pytest.mark.skipif(not HAY_CUATRO, reason="sin las 4 campanas khp-rid en data/")
@pytest.mark.parametrize("campana", CAMPANAS)
def test_hp_corte_trae_train_y_valid(campana):
    """`hp_corte` trae `rmse_train` y `rmse_eval` finitos en todos los cortes."""
    hc = pd.read_parquet(_zona(campana) / "hp_corte.parquet")

    assert set(pd.to_numeric(hc["corte"]).unique().tolist()) == CORTES
    assert {"valid", "test"} <= set(hc["tramo"].unique().tolist())
    for corte in sorted(CORTES):
        sub = hc[pd.to_numeric(hc["corte"]) == corte]
        assert "valid" in set(sub["tramo"].unique().tolist())
        assert np.isfinite(pd.to_numeric(sub["rmse_train"])).all()
        assert np.isfinite(pd.to_numeric(sub["rmse_eval"])).all()
