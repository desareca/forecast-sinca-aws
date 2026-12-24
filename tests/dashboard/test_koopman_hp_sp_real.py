"""Cierre de `koopman-hp-sp`: las 2 campanas sin ponderacion (design 12)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from sinca.dashboard.calc import visibles

RAIZ = Path(__file__).resolve().parents[2]
CAMPANAS = (
    "khp-mlp-sp-20261214-2035",
    "khp-mlp-aug-sp-20261214-2036",
)
HAY_DOS = all(
    (RAIZ / "data" / "training" / nombre / "zona" / "verificacion.json").is_file()
    for nombre in CAMPANAS
)


def _zona(campana: str) -> Path:
    return RAIZ / "data" / "training" / campana / "zona"


@pytest.mark.real
@pytest.mark.skipif(not HAY_DOS, reason="sin las 2 campanas koopman-hp-sp en data/")
@pytest.mark.parametrize("campana", CAMPANAS)
def test_busqueda_en_modelos(campana):
    """Las campanas viejas quedan ocultas; el dashboard muestra los rl-khp-*."""
    catalogo = visibles.cargar(RAIZ / "data")
    carpetas = {modelo.carpeta.name for modelo in catalogo.modelos}
    ids = {modelo.id for modelo in catalogo.modelos}

    assert campana not in carpetas
    assert {"rl-khp-modal", "rl-khp-ridge"} <= ids


@pytest.mark.real
@pytest.mark.skipif(not HAY_DOS, reason="sin las 2 campanas koopman-hp-sp en data/")
@pytest.mark.parametrize("campana", CAMPANAS)
def test_configs_y_semillas(campana):
    """`configs.json` trae 12 filas y `por_semilla` de 3."""
    doc = json.loads((_zona(campana) / "configs.json").read_text(encoding="utf-8"))
    filas = doc["configs"]

    assert len(filas) == 12
    for fila in filas:
        assert fila["semillas"] == [0, 1, 2]
        assert [item["semilla"] for item in fila["por_semilla"]] == [0, 1, 2]


@pytest.mark.real
@pytest.mark.skipif(not HAY_DOS, reason="sin las 2 campanas koopman-hp-sp en data/")
@pytest.mark.parametrize("campana", CAMPANAS)
def test_verificacion_sin_faltantes(campana):
    """`verificacion.json` sin faltantes ni vacios."""
    doc = json.loads(
        (_zona(campana) / "verificacion.json").read_text(encoding="utf-8")
    )

    assert doc == {"faltan": [], "vacios": []}


@pytest.mark.real
@pytest.mark.skipif(not HAY_DOS, reason="sin las 2 campanas koopman-hp-sp en data/")
@pytest.mark.parametrize("campana", CAMPANAS)
def test_hp_predicciones_con_ensamble_y_semillas(campana):
    """`hp_predicciones` trae `semilla = -1` y las 3 semillas."""
    hp = pd.read_parquet(_zona(campana) / "hp_predicciones.parquet")

    assert set(hp["semilla"].unique().tolist()) == {-1, 0, 1, 2}
    ensamble = hp[hp["semilla"] == -1][["combo", "corte"]].drop_duplicates()
    assert len(ensamble) == 12
