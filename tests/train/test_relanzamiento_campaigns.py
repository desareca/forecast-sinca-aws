"""Las 5 campanas `rl-*` del relanzamiento validan con `campaign.py` (7.1)."""
from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

from sinca.train import config

ROOT = Path(__file__).resolve().parents[2]
AE = ("rl-ae-mlp", "rl-ae-mlp-cal", "rl-ae-conv")
KHP = ("rl-khp-modal", "rl-khp-ridge")
ORDEN = (*AE, *KHP)
MAX_RUNTIME = {
    "rl-ae-mlp": 15000,
    "rl-ae-mlp-cal": 13800,
    "rl-ae-conv": 18000,
    "rl-khp-modal": 43200,
    "rl-khp-ridge": 52200,
}


def _load_campaign_script():
    path = ROOT / "scripts" / "campaign.py"
    spec = importlib.util.spec_from_file_location("campaign_script_rl", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def campaign():
    return _load_campaign_script()


@pytest.mark.parametrize("nombre", ORDEN)
def test_campana_rl_valida(campaign, nombre):
    spec = campaign.load_spec(ROOT / "campaigns" / f"{nombre}.json")

    assert spec["nombre"] == nombre
    assert spec["modelo"] == ("ae_dmd" if nombre in AE else "koopman_hp")
    assert spec["series"] == config.ZONA
    assert spec["instancia"] == "ml.m5.2xlarge"
    assert spec["spot"] is False
    assert spec["max_runtime_s"] == MAX_RUNTIME[nombre]  # cota x 3 (8.1)
    assert spec["max_runtime_s"] % 600 == 0

    validados = config.validate_params(spec["modelo"], spec["params"])
    assert validados["calibracion"] == {"modo": "apartar"}
    assert [item["run"] for item in campaign.spec_corridas(spec)] == [config.ZONA]
    assert len(campaign.campaign_id(nombre, now=datetime(2026, 12, 19, 12, 0))) <= 40


def test_campanas_ae_fija(campaign):
    esperado = {
        "rl-ae-mlp": ("mlp", ["meteo"], 24, 64),
        "rl-ae-mlp-cal": ("mlp", ["meteo", "calendario"], 48, 64),
        "rl-ae-conv": ("conv1d", ["meteo"], 24, 128),
    }
    for nombre, (encoder, entradas, m, d) in esperado.items():
        params = campaign.load_spec(ROOT / "campaigns" / f"{nombre}.json")["params"]
        validados = config.validate_params("ae_dmd", params)
        assert validados["busqueda"] == "fija"
        assert validados["encoder"] == encoder
        assert validados["entradas"] == entradas
        assert validados["beta"] == 0
        assert validados["h"] == 144
        assert validados["m"] == m
        assert validados["semillas"] == 3
        assert validados["seed"] == 0
        assert validados["epocas"] == 30
        assert validados["cortes"] == [20]
        assert validados["config_fija"] == {"d": d, "ridge": 1e-3}


def test_campanas_koopman_fija(campaign):
    for nombre, dinamica in (
        ("rl-khp-modal", "modal"),
        ("rl-khp-ridge", "ridge_epoca"),
    ):
        params = campaign.load_spec(ROOT / "campaigns" / f"{nombre}.json")["params"]
        assert "w_lin_base" not in params
        validados = config.validate_params("koopman_hp", params)
        assert validados["fase"] == "fija"
        assert validados["dinamica"] == dinamica
        assert validados["aumentado"] is True
        assert validados["decoder"] == "mlp"
        assert validados["ponderar"] is False
        assert validados["entradas"] == ["meteo", "calendario"]
        assert validados["l_lin"] == "centrada"
        assert validados["capas"] == [128, 64]
        assert validados["d"] == 128
        assert validados["dropout"] == 0.1
        assert validados["weight_decay"] == 0.1
        assert validados["cortes"] == [10, 20, 30]
        assert validados["factores_w_lin"] == [1, 5]
        assert validados["params_r"] == ["sigmoide"]
        assert validados["semillas_busqueda"] == [0, 1, 2]
        assert validados["redes"] == "final"
        assert "w_lin_base" not in validados
