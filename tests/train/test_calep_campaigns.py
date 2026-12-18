"""Las 6 campanas `calep-*` del Grupo 2 validan con `campaign.py` (8.1)."""
from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

from sinca.train import config

ROOT = Path(__file__).resolve().parents[2]
ORDEN = (
    "calep-ae-b0",
    "calep-ae-b0-ctl",
    "calep-khp-lc",
    "calep-khp-lc-ctl",
    "calep-khp-rid-c",
    "calep-khp-rid-c-ctl",
)
MAX_RUNTIME = {
    "calep-ae-b0": 13800,
    "calep-ae-b0-ctl": 15000,
    "calep-khp-lc": 14400,
    "calep-khp-lc-ctl": 13200,
    "calep-khp-rid-c": 1800,
    "calep-khp-rid-c-ctl": 1800,
}


def _load_campaign_script():
    path = ROOT / "scripts" / "campaign.py"
    spec = importlib.util.spec_from_file_location("campaign_script_calep", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def campaign():
    return _load_campaign_script()


@pytest.mark.parametrize("nombre", ORDEN)
def test_campana_calep_g2_valida(campaign, nombre):
    spec = campaign.load_spec(ROOT / "campaigns" / f"{nombre}.json")

    assert spec["nombre"] == nombre
    assert spec["series"] == config.ZONA
    assert spec["instancia"] == "ml.m5.2xlarge"
    assert spec["spot"] is False
    assert spec["max_runtime_s"] == MAX_RUNTIME[nombre]  # cota medida x 3 (8.3)
    assert spec["max_runtime_s"] % 600 == 0

    validados = config.validate_params(spec["modelo"], spec["params"])
    assert validados["calibracion"] == {
        "modo": "epoca",
        "alpha": 0.02,
        "control": nombre.endswith("-ctl"),
    }
    assert [item["run"] for item in campaign.spec_corridas(spec)] == [config.ZONA]
    assert len(campaign.campaign_id(nombre, now=datetime(2026, 12, 18, 12, 0))) <= 40


def test_calep_koopman_params(campaign):
    lc = config.validate_params(
        "koopman_hp",
        campaign.load_spec(ROOT / "campaigns" / "calep-khp-lc.json")["params"],
    )
    assert lc["factores_w_lin"] == [5]
    assert lc["cortes"] == [5, 10, 15, 30]
    rid = config.validate_params(
        "koopman_hp",
        campaign.load_spec(ROOT / "campaigns" / "calep-khp-rid-c.json")["params"],
    )
    assert rid["dinamica"] == "ridge_epoca"
    assert rid["cortes"] == [5]
    assert rid["factores_w_lin"] == [1]
    assert rid["w_lin_base"] == 0.900998509
