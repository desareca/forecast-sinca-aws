"""La campana de prueba de `koopman_hp` valida con `campaign.py` (6.3)."""
from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

from sinca.train import config

ROOT = Path(__file__).resolve().parents[2]
NOMBRE = "khp-prueba"


def _load_campaign_script():
    path = ROOT / "scripts" / "campaign.py"
    spec = importlib.util.spec_from_file_location("campaign_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def campaign():
    return _load_campaign_script()


def test_campana_prueba_koopman_hp_valida(campaign):
    spec = campaign.load_spec(ROOT / "campaigns" / f"{NOMBRE}.json")

    assert spec["nombre"] == NOMBRE
    assert spec["modelo"] == "koopman_hp"
    assert spec["series"] == config.ZONA
    assert spec["instancia"] == "ml.m5.2xlarge"
    assert spec["spot"] is False
    assert spec["max_runtime_s"] == 10800

    validados = config.validate_params(spec["modelo"], spec["params"])
    assert validados["prueba"] is True
    assert validados["entradas"] == ["meteo", "calendario"]
    assert validados["h"] == 144
    assert validados["m"] == 24
    assert validados["paso_ventanas"] == 3
    assert campaign.campaign_id(NOMBRE, now=datetime(2026, 12, 13, 1, 0))

    corridas = campaign.spec_corridas(spec)
    assert [item["run"] for item in corridas] == [config.ZONA]


@pytest.mark.parametrize(
    "campo,valor",
    [
        ("fase", "busqueda"),
        ("aumentado", True),
        ("decoder", "mlp"),
        ("w_lin_base", 0.8),
        ("elegida", {"w_lin_factor": 1, "param_r": "sigmoide", "corte": 45}),
    ],
)
def test_prueba_rechaza_campos_medidos(campo, valor):
    from sinca.train.config import ConfigError

    with pytest.raises(ConfigError, match=f"params.{campo}"):
        config.validate_params(
            "koopman_hp", {"prueba": True, campo: valor}
        )
