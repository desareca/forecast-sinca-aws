"""Las 2 campanas de prueba de `koopman` validan con `campaign.py` (9.3)."""
from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

from sinca.train import config

ROOT = Path(__file__).resolve().parents[2]
ORDEN = {"koop-prueba-mlp": "mlp", "koop-prueba-gru": "gru"}


def _load_campaign_script():
    path = ROOT / "scripts" / "campaign.py"
    spec = importlib.util.spec_from_file_location("campaign_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def campaign():
    return _load_campaign_script()


@pytest.mark.parametrize("nombre", ORDEN)
def test_campana_prueba_koopman_valida(campaign, nombre):
    spec = campaign.load_spec(ROOT / "campaigns" / f"{nombre}.json")

    assert spec["nombre"] == nombre
    assert spec["modelo"] == "koopman"
    assert spec["series"] == config.ZONA
    assert spec["instancia"] == "ml.m5.2xlarge"
    assert spec["spot"] is False
    assert spec["max_runtime_s"] == 21600

    validados = config.validate_params(spec["modelo"], spec["params"])
    assert validados["encoder"] == ORDEN[nombre]
    assert validados["prueba"] is True
    assert validados["entradas"] == ["meteo", "calendario"]
    assert validados["h"] == 144
    assert validados["m"] == 24
    assert validados["semillas"] == 3
    assert validados["paso_ventanas"] == 3
    assert campaign.campaign_id(nombre, now=datetime(2026, 12, 10, 1, 0))

    corridas = campaign.spec_corridas(spec)
    assert [item["run"] for item in corridas] == [config.ZONA]


def test_prueba_exige_encoder():
    from sinca.train.config import ConfigError

    with pytest.raises(ConfigError, match="params.encoder"):
        config.validate_params(
            "koopman", {"prueba": True, "entradas": ["meteo", "calendario"]}
        )
