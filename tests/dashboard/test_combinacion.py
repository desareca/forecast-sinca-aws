"""Tests de `dashboard/calc/combinacion.py` (design 6)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from sinca.dashboard import models
from sinca.dashboard.calc import combinacion
from sinca.ingest.config import TIMEZONE
from sinca.train import compare, config


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _frame(pred: float, sellos, serie: str | None = None) -> pd.DataFrame:
    serie = serie or config.ALL_SERIES[0]
    return pd.DataFrame(
        {
            "serie": serie,
            "ventana": "test",
            "tramo": "test",
            "timestamp": pd.to_datetime([pd.Timestamp(s, tz=TIMEZONE) for s in sellos]),
            "y_true": [10.0] * len(sellos),
            "y_pred": [pred] * len(sellos),
        }
    )


def test_julio_toma_a_y_octubre_b():
    a = _frame(1.0, ["2026-07-10 12:00", "2026-10-10 12:00"])
    b = _frame(2.0, ["2026-07-10 12:00", "2026-10-10 12:00"])

    frames, comunes = combinacion.combinar(a, b)

    assert comunes == 2
    combinada = frames["combinada"].sort_values("timestamp")
    assert list(combinada["y_pred"]) == [1.0, 2.0]


def test_horas_comunes_de_a_y_b():
    a = _frame(1.0, ["2026-07-10 12:00", "2026-07-11 12:00", "2026-07-12 12:00"])
    b = _frame(2.0, ["2026-07-10 12:00", "2026-07-11 12:00"])

    frames, comunes = combinacion.combinar(a, b)

    assert comunes == 2
    assert len(frames["combinada"]) == 2
    assert len(frames["A"]) == 2 and len(frames["B"]) == 2


def test_a_igual_a_b_es_la_campana_sola(datos_sinteticos):
    campana = datos_sinteticos["training"]["baseline"][0]
    preds = models.load_predictions([campana], compare.TODAS).por_campana[campana]

    result = combinacion.tabla(preds, preds)

    assert result.error is None
    claves = ["tramo", "metrica"]
    combinada = result.gec[result.gec["campana"] == combinacion.COMBINADA]
    sola = result.gec[result.gec["campana"] == "A"]
    comun = combinada.merge(sola, on=["zona", *claves], suffixes=("_c", "_a"))
    assert len(comun) == len(combinada)
    np.testing.assert_allclose(comun["valor_c"], comun["valor_a"], equal_nan=True)


def test_par_con_alterna(datos_sinteticos):
    base = datos_sinteticos["training"]["dmd_log"]
    nombres = [base, f"{base}@bc"]
    por_campana = models.load_predictions(nombres, compare.COMUNES).por_campana

    result = combinacion.tabla(por_campana[base], por_campana[f"{base}@bc"])

    assert result.error is None
    assert result.comunes > 0
    assert set(result.tabla["campana"]) == {combinacion.COMBINADA, "A", "B"}
    assert set(result.gec["campana"]) == {combinacion.COMBINADA, "A", "B"}
