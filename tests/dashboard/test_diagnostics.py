"""Tests de `dashboard/calc/diagnostics.py` (design 5)."""
from __future__ import annotations

import pytest

from sinca.dashboard.calc import diagnostics

SERIE = "pm25-plc2"


def _doc(importancia=None, configs=None, elegida=None) -> dict:
    return {
        "features_usadas": ["lag_1h", "lag_24h", "blh"],
        "features_excluidas": ["met_rhum_lag24"],
        "cobertura": {"lag_1h": 0.99, "lag_24h": 0.98, "blh": 0.75, "met_rhum_lag24": 0.0},
        "configs": configs or [],
        "elegida": elegida or {},
        "importancia": importancia or {},
    }


def test_importancia_normalizada_a_porcentaje():
    por_campana = {
        "a": {SERIE: _doc(importancia={"lag_1h": 50.0, "lag_24h": 30.0, "blh": 20.0})},
        "b": {SERIE: _doc(importancia={"lag_1h": 5.0, "lag_24h": 3.0, "blh": 2.0})},
    }

    out = diagnostics.importancia(por_campana, SERIE)

    for campana in ("a", "b"):
        assert out[campana].sum() == pytest.approx(100.0)
        assert out.loc["lag_1h", campana] == pytest.approx(50.0)
        assert out.loc["lag_24h", campana] == pytest.approx(30.0)
        assert out.loc["blh", campana] == pytest.approx(20.0)
    assert list(out.index) == ["lag_1h", "lag_24h", "blh"]


def test_importancia_sin_campanas_con_diagnostico():
    out = diagnostics.importancia({"a": {}}, SERIE)

    assert out.empty
    assert diagnostics.campanas_con_diagnostico({"a": {}, "b": {SERIE: _doc()}}) == ("b",)


def test_configuraciones_ordenadas_y_elegida_marcada():
    elegida = {"n_estimators": 500, "num_leaves": 63}
    por_campana = {
        "a": {
            SERIE: _doc(
                configs=[
                    {"config": {"n_estimators": 200, "num_leaves": 31}, "puntaje": 21.0, "ventanas": 2},
                    {"config": elegida, "puntaje": 19.0, "ventanas": 2},
                ],
                elegida=elegida,
            )
        },
    }

    out = diagnostics.configuraciones(por_campana, SERIE)

    assert list(out["puntaje"]) == [19.0, 21.0]
    marcada = out[out["elegida"] == diagnostics.ELEGIDA]
    assert len(marcada) == 1
    assert marcada.iloc[0]["config"] == "n_estimators=500, num_leaves=63"


def test_excluidas_con_cobertura():
    por_campana = {
        "a": {SERIE: _doc()},
        "b": {SERIE: _doc()},
    }

    out = diagnostics.excluidas(por_campana, SERIE)

    assert list(out.index) == ["met_rhum_lag24"]
    assert out.loc["met_rhum_lag24", "a"] == pytest.approx(0.0)
    assert out.loc["met_rhum_lag24", "b"] == pytest.approx(0.0)
