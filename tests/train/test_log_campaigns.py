"""Las 3 campanas con `transformacion = "log1p"` validan con `campaign.py` (4.5).

Cada una es copia de su homologa mas `transformacion` (y, en el DMDc, `n_boot`
= 0). El nombre corto cabe en D18 y los params pasan la validacion de 1.1.
"""
from __future__ import annotations

import importlib.util
from datetime import datetime
from pathlib import Path

import pytest

from sinca.train import config

ROOT = Path(__file__).resolve().parents[2]
HOMOLOGAS = {
    "aedmd-meteo-conv-b0-log": "aedmd-meteo-conv-b0",
    "aedmd-meteo-mlp-b0-log": "aedmd-meteo-mlp-b0",
    "dmda-meteo-log": "dmda-meteo-sin-pesos",
}
MAX_RUNTIME = {  # cota medida x 3 (5.3)
    "aedmd-meteo-conv-b0-log": 27600,
    "aedmd-meteo-mlp-b0-log": 18000,
    "dmda-meteo-log": 11400,
}


def _load_campaign_script():
    path = ROOT / "scripts" / "campaign.py"
    spec = importlib.util.spec_from_file_location("campaign_script_log", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def campaign():
    return _load_campaign_script()


@pytest.mark.parametrize("nombre", HOMOLOGAS)
def test_campana_log_valida(campaign, nombre):
    spec = campaign.load_spec(ROOT / "campaigns" / f"{nombre}.json")

    assert spec["nombre"] == nombre and len(nombre) <= 26
    assert spec["series"] == config.ZONA
    assert spec["instancia"] == "ml.m5.2xlarge" and spec["spot"] is False
    assert spec["max_runtime_s"] == MAX_RUNTIME[nombre]
    assert spec["params"]["transformacion"] == "log1p"

    # Los params pasan la validacion de 1.1 y el id con fecha cabe en D18.
    config.validate_params(spec["modelo"], spec["params"])
    assert len(campaign.campaign_id(nombre, now=datetime(2026, 12, 7, 12, 0))) <= 40
    assert [item["run"] for item in campaign.spec_corridas(spec)] == [config.ZONA]


@pytest.mark.parametrize("nombre", HOMOLOGAS)
def test_params_iguales_a_la_homologa_salvo_log(campaign, nombre):
    spec = campaign.load_spec(ROOT / "campaigns" / f"{nombre}.json")
    homologa = campaign.load_spec(
        ROOT / "campaigns" / f"{HOMOLOGAS[nombre]}.json"
    )

    esperados = dict(homologa["params"])
    esperados["transformacion"] = "log1p"
    if homologa["modelo"] == "dmd_entradas":
        esperados["n_boot"] = 0
    assert spec["modelo"] == homologa["modelo"]
    assert spec["params"] == esperados
