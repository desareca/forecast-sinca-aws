"""Tests de la config de una corrida (`sinca.train.config`)."""
from __future__ import annotations

import json

import pytest

from sinca.train.config import (
    ALL_SERIES,
    SERIES,
    ConfigError,
    campaign_id,
    campaign_runs,
    load_campaign,
    run_config,
)


def _doc(**extra) -> dict:
    return {"campana": "persistencia-20261127-1810", "modelo": "persistencia", **extra}


def test_slugs_de_serie():
    assert set(ALL_SERIES) == {
        "pm25-plc2",
        "pm10-plc2",
        "pm25-nie",
        "pm10-nie",
        "pm25-enc",
        "pm10-enc",
    }
    assert SERIES["pm25-plc2"] == ("Padre Las Casas II", "pm25")
    assert SERIES["pm10-nie"] == ("Nielol", "pm10")
    assert SERIES["pm25-enc"] == ("Las Encinas", "pm25")


def test_todas_las_series():
    runs = campaign_runs(_doc())
    assert [item["run"] for item in runs] == list(ALL_SERIES)


def test_series_explicitas_y_corridas():
    assert [c["run"] for c in campaign_runs(_doc(series=["pm25-plc2", "pm10-plc2"]))] == [
        "pm25-plc2",
        "pm10-plc2",
    ]

    doc = _doc(
        series=["pm25-plc2"],
        corridas=[
            "pm25-plc2",
            {"run": "pm10-plc2", "modelo": "inexistente"},
        ],
    )
    runs = campaign_runs(doc)
    assert [c["run"] for c in runs] == ["pm25-plc2", "pm10-plc2"]
    assert runs[0]["modelo"] == "persistencia"
    assert runs[1]["modelo"] == "inexistente"


def test_run_config_completo():
    doc = _doc(image_tag="abc123")
    cfg = run_config(doc, "pm25-plc2")

    assert cfg["campana"] == "persistencia-20261127-1810"
    assert cfg["estacion"] == "Padre Las Casas II"
    assert cfg["pollutant"] == "pm25"
    assert cfg["modelo"] == "persistencia"
    assert cfg["params"] == {}
    assert cfg["image_tag"] == "abc123"


def test_modelo_inexistente_menciona_el_campo():
    with pytest.raises(ConfigError, match="modelo"):
        run_config(_doc(modelo="xyz"), "pm25-plc2")


def test_serie_inexistente_menciona_el_campo():
    with pytest.raises(ConfigError, match="serie"):
        run_config(_doc(series=["pm25-xyz"]), "pm25-xyz")


def test_run_fuera_de_la_campana():
    with pytest.raises(ConfigError, match="run"):
        run_config(_doc(series=["pm25-plc2"]), "pm10-plc2")


def test_campana_sin_id():
    with pytest.raises(ConfigError, match="campana"):
        campaign_id({"modelo": "persistencia"})


def test_load_campaign_desde_archivo(tmp_path):
    path = tmp_path / "campaign.json"
    path.write_text(json.dumps(_doc()), encoding="utf-8")

    doc = load_campaign(str(path))
    assert campaign_id(doc) == "persistencia-20261127-1810"
    # Tambien acepta la carpeta de la campana.
    assert load_campaign(str(tmp_path))["modelo"] == "persistencia"
