"""Las 4 campanas de `koopman` miden `E`, `E0` y `w_lin` y validan (11.5)."""
from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

from sinca.train import config

ROOT = Path(__file__).resolve().parents[2]
CAMPANAS = {
    "koop-mlp": ("mlp", "precalentado", 15, 30, 26400),
    "koop-mlp-cal": ("mlp", "precalentado", 15, 30, 28800),
    "koop-gru": ("gru", "precalentado", 20, 35, 72000),
    "koop-gru-cal": ("gru", "precalentado", 20, 35, 71400),
}
W_LIN = {
    "mlp": {"64": 0.8393758423515777, "128": 0.8456403464051433},
    "gru": {"64": 1.9849008523100986, "128": 1.8999497880243035},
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


@pytest.mark.parametrize("nombre", CAMPANAS)
def test_campana_koopman_valida(campaign, nombre):
    encoder, inicio, epocas, epocas_pre, runtime = CAMPANAS[nombre]
    spec = campaign.load_spec(ROOT / "campaigns" / f"{nombre}.json")
    entradas = ["meteo", "calendario"] if nombre.endswith("-cal") else ["meteo"]

    assert spec["nombre"] == nombre
    assert spec["modelo"] == "koopman"
    assert spec["series"] == config.ZONA
    assert spec["instancia"] == "ml.m5.2xlarge"
    assert spec["spot"] is False
    assert spec["max_runtime_s"] == runtime
    assert runtime % 600 == 0

    validados = config.validate_params(spec["modelo"], spec["params"])
    assert validados["encoder"] == encoder
    assert validados["entradas"] == entradas
    assert validados["h"] == 144
    assert validados["m"] == 24
    assert validados["dinamica"] == "modal"
    assert validados["inicio"] == inicio
    assert validados["epocas"] == epocas
    assert validados["epocas_pre"] == epocas_pre
    assert validados["w_lin"] == W_LIN[encoder]

    # El nombre con fecha no supera 40 caracteres.
    assert campaign.campaign_id(nombre, now=datetime(2026, 12, 12, 1, 0))

    corridas = campaign.spec_corridas(spec)
    assert [item["run"] for item in corridas] == [config.ZONA]
    assert corridas[0]["max_runtime_s"] == runtime


@pytest.mark.parametrize("encoder", ["mlp", "gru"])
def test_calendario_igual_a_sin_calendario(campaign, encoder):
    sin = campaign.load_spec(ROOT / "campaigns" / f"koop-{encoder}.json")
    con = campaign.load_spec(ROOT / "campaigns" / f"koop-{encoder}-cal.json")

    assert con["params"]["w_lin"] == sin["params"]["w_lin"]
    assert con["params"]["inicio"] == sin["params"]["inicio"]
    assert con["params"]["epocas"] == sin["params"]["epocas"]
    assert con["params"]["epocas_pre"] == sin["params"]["epocas_pre"]
    assert con["params"]["entradas"] == ["meteo", "calendario"]
