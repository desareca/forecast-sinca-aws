"""Las campanas de `koopman_hp` validan con `campaign.py` (8.4 y 10.4)."""
from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

from sinca.train import config

ROOT = Path(__file__).resolve().parents[2]

CASOS = {
    "khp-mlp": (False, "mlp", 0.8541728910192127, 61200),
    "khp-mlp-aug": (True, "mlp", 1.1849083908987943, 62400),
    "khp-lin": (False, "lineal", 1.061690505286863, 52800),
    "khp-lin-aug": (True, "lineal", 1.6968738839791047, 48000),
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
def test_campana_busqueda_koopman_hp_valida(campaign, nombre):
    aumentado, decoder, w_lin_base, max_runtime_s = CASOS[nombre]
    spec = campaign.load_spec(ROOT / "campaigns" / f"{nombre}.json")

    assert spec["nombre"] == nombre
    assert spec["modelo"] == "koopman_hp"
    assert spec["series"] == config.ZONA
    assert spec["instancia"] == "ml.m5.2xlarge"
    assert spec["spot"] is False
    assert spec["max_runtime_s"] == max_runtime_s

    validados = config.validate_params(spec["modelo"], spec["params"])
    assert validados["fase"] == "busqueda"
    assert validados["aumentado"] is aumentado
    assert validados["decoder"] == decoder
    assert validados["w_lin_base"] == pytest.approx(w_lin_base)
    assert validados["semillas"] == 1
    assert validados["entradas"] == ["meteo", "calendario"]
    assert validados["h"] == 144
    assert validados["m"] == 24
    assert "elegida" not in validados
    assert campaign.campaign_id(nombre, now=datetime(2026, 12, 13, 6, 0))

    corridas = campaign.spec_corridas(spec)
    assert [item["run"] for item in corridas] == [config.ZONA]


CASOS_AJ = {
    "khp-mlp-aj": (False, "mlp", 0.8541728910192127, 67800, (1, "exp", 60)),
    "khp-mlp-aug-aj": (True, "mlp", 1.1849083908987943, 72000, (5, "sigmoide", 45)),
    "khp-lin-aj": (False, "lineal", 1.061690505286863, 51000, (5, "exp", 60)),
    "khp-lin-aug-aj": (
        True,
        "lineal",
        1.6968738839791047,
        50400,
        (1, "sigmoide", 60),
    ),
}


@pytest.mark.parametrize("nombre", sorted(CASOS_AJ))
def test_campana_reajuste_koopman_hp_valida(campaign, nombre):
    aumentado, decoder, w_lin_base, max_runtime_s, elegida = CASOS_AJ[nombre]
    spec = campaign.load_spec(ROOT / "campaigns" / f"{nombre}.json")

    assert spec["nombre"] == nombre
    assert spec["modelo"] == "koopman_hp"
    assert spec["series"] == config.ZONA
    assert spec["instancia"] == "ml.m5.2xlarge"
    assert spec["spot"] is False
    assert spec["max_runtime_s"] == max_runtime_s
    assert spec["max_runtime_s"] % 600 == 0

    validados = config.validate_params(spec["modelo"], spec["params"])
    assert validados["fase"] == "reajuste"
    assert validados["aumentado"] is aumentado
    assert validados["decoder"] == decoder
    assert validados["w_lin_base"] == pytest.approx(w_lin_base)
    assert validados["semillas"] == 3
    assert validados["entradas"] == ["meteo", "calendario"]
    assert validados["h"] == 144
    assert validados["m"] == 24
    assert validados["elegida"] == {
        "w_lin_factor": elegida[0],
        "param_r": elegida[1],
        "corte": elegida[2],
    }

    corridas = campaign.spec_corridas(spec)
    assert [item["run"] for item in corridas] == [config.ZONA]
