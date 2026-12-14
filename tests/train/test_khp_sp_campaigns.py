"""Las campanas de `koopman-hp-sp` validan con `campaign.py` (design 7)."""
from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

from sinca.train import config

ROOT = Path(__file__).resolve().parents[2]

CASOS = {
    "khp-mlp-sp": (False, 0.8541728910192127, 69600),
    "khp-mlp-aug-sp": (True, 1.1849083908987943, 72600),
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


@pytest.mark.parametrize("nombre", sorted(CASOS))
def test_campana_busqueda_sin_pesos_koopman_hp_valida(campaign, nombre):
    aumentado, w_lin_base, max_runtime_s = CASOS[nombre]
    spec = campaign.load_spec(ROOT / "campaigns" / f"{nombre}.json")

    assert spec["nombre"] == nombre
    assert spec["modelo"] == "koopman_hp"
    assert spec["series"] == config.ZONA
    assert spec["instancia"] == "ml.m5.2xlarge"
    assert spec["spot"] is False
    assert spec["max_runtime_s"] == max_runtime_s
    assert spec["max_runtime_s"] % 600 == 0

    validados = config.validate_params(spec["modelo"], spec["params"])
    assert validados["fase"] == "busqueda"
    assert validados["aumentado"] is aumentado
    assert validados["decoder"] == "mlp"
    assert validados["ponderar"] is False
    assert validados["factores_w_lin"] == [0.2, 1, 5]
    assert validados["params_r"] == ["sigmoide"]
    assert validados["semillas_busqueda"] == [0, 1, 2]
    assert validados["w_lin_base"] == pytest.approx(w_lin_base)
    assert validados["semillas"] == 1
    assert validados["entradas"] == ["meteo", "calendario"]
    assert validados["h"] == 144
    assert validados["m"] == 24
    assert "elegida" not in validados
    assert len(campaign.campaign_id(nombre, now=datetime(2026, 12, 14, 6, 0))) <= 40

    corridas = campaign.spec_corridas(spec)
    assert [item["run"] for item in corridas] == [config.ZONA]
