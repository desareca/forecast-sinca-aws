"""La campana `khp-mlp-lc` valida con `campaign.py` (design 7)."""
from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

from sinca.train import config, koopman_hp

ROOT = Path(__file__).resolve().parents[2]
NOMBRE = "khp-mlp-lc"
W_LIN_BASE = 0.4579790994


def _load_campaign_script():
    path = ROOT / "scripts" / "campaign.py"
    spec = importlib.util.spec_from_file_location("campaign_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def campaign():
    return _load_campaign_script()


def test_campana_khp_mlp_lc_valida(campaign):
    spec = campaign.load_spec(ROOT / "campaigns" / f"{NOMBRE}.json")

    assert spec["nombre"] == NOMBRE
    assert spec["modelo"] == "koopman_hp"
    assert spec["series"] == config.ZONA
    assert spec["instancia"] == "ml.m5.2xlarge"
    assert spec["spot"] is False
    assert spec["max_runtime_s"] == 69600
    assert spec["max_runtime_s"] % 600 == 0

    validados = config.validate_params(spec["modelo"], spec["params"])
    assert validados["fase"] == "busqueda"
    assert validados["aumentado"] is False
    assert validados["decoder"] == "mlp"
    assert validados["ponderar"] is False
    assert validados["factores_w_lin"] == [0.2, 1, 5]
    assert validados["params_r"] == ["sigmoide"]
    assert validados["semillas_busqueda"] == [0, 1, 2]
    assert validados["w_lin_base"] == pytest.approx(W_LIN_BASE)
    assert validados["l_lin"] == "centrada"
    assert validados["redes_busqueda"] == {
        "ventanas": ["2023-07", "2024-01", "2024-10", "2025-04", "test"],
        "semillas": [0],
    }
    assert validados["semillas"] == 1
    assert validados["entradas"] == ["meteo", "calendario"]
    assert validados["h"] == 144
    assert validados["m"] == 24
    assert "elegida" not in validados

    redes = validados["redes_busqueda"]
    esperadas = (
        len(redes["ventanas"])
        * len(redes["semillas"])
        * len(validados["factores_w_lin"])
        * len(koopman_hp.CORTES)
    )
    assert esperadas == 60
    assert len(campaign.campaign_id(NOMBRE, now=datetime(2026, 12, 15, 6, 0))) <= 40

    corridas = campaign.spec_corridas(spec)
    assert [item["run"] for item in corridas] == [config.ZONA]
