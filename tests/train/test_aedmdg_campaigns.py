"""Las 4 campanas `aedmdg` de `campaigns/` (design 11) validan con `campaign.py`."""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

import pytest

from sinca.train import config

ROOT = Path(__file__).resolve().parents[2]
ORDEN = (
    "aedmdg-conv-b05",
    "aedmdg-mlp-b05",
    "aedmdg-conv-b0",
    "aedmdg-mlp-b0",
)
ENCABEZADO = {
    "aedmdg-conv-b05": ("conv1d", 0.5),
    "aedmdg-mlp-b05": ("mlp", 0.5),
    "aedmdg-conv-b0": ("conv1d", 0),
    "aedmdg-mlp-b0": ("mlp", 0),
}
MAX_RUNTIME = {
    "aedmdg-conv-b05": 45600,
    "aedmdg-mlp-b05": 39600,
    "aedmdg-conv-b0": 26400,
    "aedmdg-mlp-b0": 15000,
}


def _load_campaign_script():
    path = ROOT / "scripts" / "campaign.py"
    spec = importlib.util.spec_from_file_location("campaign_script_gec", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def campaign():
    return _load_campaign_script()


@pytest.mark.parametrize("nombre", ORDEN)
def test_campana_gec_valida(campaign, nombre):
    spec = campaign.load_spec(ROOT / "campaigns" / f"{nombre}.json")

    assert spec["nombre"] == nombre
    assert spec["modelo"] == "ae_dmd"
    assert spec["series"] == config.ZONA
    assert spec["instancia"] == "ml.m5.2xlarge"
    assert spec["spot"] is False
    assert spec["max_runtime_s"] == MAX_RUNTIME[nombre]  # cota medida x 3 (5.3)

    params = spec["params"]
    assert "epocas" not in params and "paso_ventanas" not in params
    validados = config.validate_params(spec["modelo"], params)
    assert validados["busqueda"] == "gec"
    assert validados["entradas"] == ["meteo"]
    assert validados["h"] == 144
    assert validados["m"] == 24
    assert validados["semillas"] == 3
    assert validados["seed"] == 0
    assert validados["pasos_entrenamiento"] == 6
    assert validados["epocas_min"] == 15
    assert validados["epocas_max"] == 60
    assert validados["tolerancia"] == 0.05

    # Nombre con fecha dentro de D18 (40 caracteres).
    assert campaign.campaign_id(nombre, now=datetime(2026, 12, 7, 5, 0))
    assert [item["run"] for item in campaign.spec_corridas(spec)] == [config.ZONA]


def test_campanas_gec_encoder_y_beta():
    for nombre in ORDEN:
        doc = json.loads((ROOT / "campaigns" / f"{nombre}.json").read_text(encoding="utf-8"))
        params = doc["params"]
        encoder, beta = ENCABEZADO[nombre]
        assert (params["encoder"], params["beta"]) == (encoder, beta), nombre
