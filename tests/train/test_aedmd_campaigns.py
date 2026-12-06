"""Las 6 campanas `ae_dmd` de `campaigns/` validan con `scripts/campaign.py` (6.4)."""
from __future__ import annotations

import importlib.util
import json
from datetime import datetime
from pathlib import Path

import pytest

from sinca.train import config

ROOT = Path(__file__).resolve().parents[2]
ORDEN = (
    "aedmd-meteo-mlp-b1",
    "aedmd-meteo-conv-b1",
    "aedmd-cal-mlp-b1",
    "aedmd-cal-conv-b1",
    "aedmd-meteo-mlp-b0",
    "aedmd-meteo-conv-b0",
)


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
def test_campana_ae_valida(campaign, nombre):
    spec = campaign.load_spec(ROOT / "campaigns" / f"{nombre}.json")

    assert spec["nombre"] == nombre
    assert spec["modelo"] == "ae_dmd"
    assert spec["series"] == config.ZONA
    assert spec["instancia"] == "ml.m5.2xlarge"
    assert spec["spot"] is False
    assert spec["max_runtime_s"] == 36000  # 10 h (decision del operador, tramo 7)

    # Params validos con los defectos de la spec y el nombre con fecha dentro de D18.
    validados = config.validate_params(spec["modelo"], spec["params"])
    assert validados["h"] == 144
    assert validados["epocas"] == 20
    assert validados["semillas"] == 3
    assert validados["paso_ventanas"] == 3
    assert validados["pasos_entrenamiento"] == 6
    assert validados["seed"] == 0
    assert campaign.campaign_id(nombre, now=datetime(2026, 12, 6, 1, 0))

    corridas = campaign.spec_corridas(spec)
    assert [item["run"] for item in corridas] == [config.ZONA]


def test_campanas_ae_encoder_beta_y_meteo():
    esperado = {
        "aedmd-meteo-mlp-b1": ("mlp", 1, ["meteo"], 24),
        "aedmd-meteo-conv-b1": ("conv1d", 1, ["meteo"], 24),
        "aedmd-cal-mlp-b1": ("mlp", 1, ["meteo", "calendario"], 48),
        "aedmd-cal-conv-b1": ("conv1d", 1, ["meteo", "calendario"], 48),
        "aedmd-meteo-mlp-b0": ("mlp", 0, ["meteo"], 24),
        "aedmd-meteo-conv-b0": ("conv1d", 0, ["meteo"], 24),
    }
    for nombre in ORDEN:
        doc = json.loads((ROOT / "campaigns" / f"{nombre}.json").read_text(encoding="utf-8"))
        params = doc["params"]
        encoder, beta, entradas, m = esperado[nombre]
        assert (params["encoder"], params["beta"], params["entradas"], params["m"]) == (
            encoder,
            beta,
            entradas,
            m,
        ), nombre
