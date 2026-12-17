"""Las campanas `khp-rid-a` a `khp-rid-d` validan con `campaign.py` (design 8)."""
from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

from sinca.train import config

ROOT = Path(__file__).resolve().parents[2]
W_LIN_BASE = {
    "khp-rid-a": 0.4579790994,
    "khp-rid-b": 0.8021045822,
    "khp-rid-c": 0.900998509,
    "khp-rid-d": 1.35447891,
}
CAPAS = {
    "khp-rid-a": [512, 256],
    "khp-rid-b": [512, 256],
    "khp-rid-c": [128, 64],
    "khp-rid-d": [128, 64],
}
D = {"khp-rid-a": 128, "khp-rid-b": 128, "khp-rid-c": 64, "khp-rid-d": 64}
REGULARIZACION = {
    "khp-rid-a": 0.0,
    "khp-rid-b": 0.1,
    "khp-rid-c": 0.0,
    "khp-rid-d": 0.1,
}
MAX_RUNTIME_S = {
    "khp-rid-a": 40200,
    "khp-rid-b": 43200,
    "khp-rid-c": 15000,
    "khp-rid-d": 27000,
}


def _load_campaign_script():
    path = ROOT / "scripts" / "campaign.py"
    spec = importlib.util.spec_from_file_location("campaign_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def campaign():
    return _load_campaign_script()


@pytest.mark.parametrize("nombre", sorted(W_LIN_BASE))
def test_campana_khp_rid_valida(campaign, nombre):
    spec = campaign.load_spec(ROOT / "campaigns" / f"{nombre}.json")

    assert spec["nombre"] == nombre
    assert spec["modelo"] == "koopman_hp"
    assert spec["series"] == config.ZONA
    assert spec["instancia"] == "ml.m5.2xlarge"
    assert spec["spot"] is False
    assert spec["max_runtime_s"] == MAX_RUNTIME_S[nombre]
    assert spec["max_runtime_s"] % 600 == 0

    validados = config.validate_params(spec["modelo"], spec["params"])
    assert validados["fase"] == "busqueda"
    assert validados["aumentado"] is False
    assert validados["decoder"] == "mlp"
    assert validados["ponderar"] is False
    assert validados["entradas"] == ["meteo", "calendario"]
    assert validados["l_lin"] == "centrada"
    assert validados["dinamica"] == "ridge_epoca"
    assert validados["capas"] == CAPAS[nombre]
    assert validados["d"] == D[nombre]
    assert validados["dropout"] == REGULARIZACION[nombre]
    assert validados["weight_decay"] == REGULARIZACION[nombre]
    assert validados["cortes"] == [5, 10, 15, 30]
    assert validados["factores_w_lin"] == [1, 5]
    assert validados["params_r"] == ["sigmoide"]
    assert validados["semillas_busqueda"] == [0, 1, 2]
    assert validados["w_lin_base"] == pytest.approx(W_LIN_BASE[nombre])
    assert validados["redes_busqueda"] == {
        "ventanas": ["2023-07", "2024-01", "2024-10", "2025-04", "test"],
        "semillas": [0],
    }
    assert validados["semillas"] == 1
    assert "elegida" not in validados

    redes = validados["redes_busqueda"]
    esperadas = (
        len(redes["ventanas"])
        * len(redes["semillas"])
        * len(validados["factores_w_lin"])
        * len(validados["cortes"])
    )
    assert esperadas == 40
    assert len(campaign.campaign_id(nombre, now=datetime(2026, 12, 16, 6, 0))) <= 40

    corridas = campaign.spec_corridas(spec)
    assert [item["run"] for item in corridas] == [config.ZONA]
