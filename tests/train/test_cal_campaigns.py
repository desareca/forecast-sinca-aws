"""Las 4 campanas `cal-*` del Grupo 1 validan con `campaign.py` (4.1)."""
from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

from sinca.train import config

ROOT = Path(__file__).resolve().parents[2]
ORDEN = ("cal-dmdc", "cal-ae-b0", "cal-khp-lc", "cal-khp-rid-c")
MAX_RUNTIME = {
    "cal-dmdc": 7800,
    "cal-ae-b0": 8400,
    "cal-khp-lc": 7200,
    "cal-khp-rid-c": 1800,
}


def _load_campaign_script():
    path = ROOT / "scripts" / "campaign.py"
    spec = importlib.util.spec_from_file_location("campaign_script_cal", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def campaign():
    return _load_campaign_script()


@pytest.mark.parametrize("nombre", ORDEN)
def test_campana_cal_g1_valida(campaign, nombre):
    spec = campaign.load_spec(ROOT / "campaigns" / f"{nombre}.json")

    assert spec["nombre"] == nombre
    assert spec["series"] == config.ZONA
    assert spec["instancia"] == "ml.m5.2xlarge"
    assert spec["spot"] is False
    assert spec["max_runtime_s"] == MAX_RUNTIME[nombre]  # cota medida x 3 (4.3)
    assert spec["max_runtime_s"] % 600 == 0

    validados = config.validate_params(spec["modelo"], spec["params"])
    assert validados["calibracion"] == {
        "modo": "final",
        "alpha": 0.02,
        "control": False,
    }
    assert [item["run"] for item in campaign.spec_corridas(spec)] == [config.ZONA]
    assert len(campaign.campaign_id(nombre, now=datetime(2026, 12, 17, 6, 0))) <= 40
