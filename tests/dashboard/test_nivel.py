"""Tests de `dashboard/calc/nivel.py` (design 5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc import nivel
from sinca.ingest.config import TIMEZONE
from sinca.train import config


def _frame(serie: str, valores, tramo: str = "test") -> pd.DataFrame:
    """Una serie con horas seguidas y su predicción."""
    index = pd.date_range("2026-02-10 00:00", periods=len(valores), freq="h", tz=TIMEZONE)
    return pd.DataFrame(
        {
            "serie": serie,
            "ventana": "test",
            "tramo": tramo,
            "timestamp": index,
            "y_true": [float(real) for real, _ in valores],
            "y_pred": [float(pred) for _, pred in valores],
        }
    )


def _buscar(tabla: pd.DataFrame, **filtros) -> pd.Series:
    block = tabla
    for campo, valor in filtros.items():
        block = block[block[campo] == valor]
    assert len(block) == 1, f"filas: {len(block)}"
    return block.iloc[0]


def test_los_cinco_niveles_con_mp25():
    valores = [10.0, 20.0, 40.0, 60.0, 80.0]

    assert list(nivel.niveles(valores, "pm25")) == [0, 1, 2, 3, 4]


def test_los_cinco_niveles_con_mp10():
    valores = [10.0, 20.0, 40.0, 60.0, 80.0]

    # 6,7 / 13,3 / 26,7 / 40 / 53,3 % del umbral 150.
    assert list(nivel.niveles(valores, "pm10")) == [0, 0, 1, 1, 2]


def test_sesgo_en_el_nivel_alto():
    serie = "pm25-plc2"
    frame = _frame(serie, [(100.0, 90.0), (200.0, 160.0)])

    tabla = nivel.tabla({"c": frame})

    sesgo = _buscar(tabla, campana="c", tramo="test", nivel="≥150", metrica="sesgo")
    pct = _buscar(tabla, campana="c", tramo="test", nivel="≥150", metrica="sesgo_pct")
    assert sesgo["valor"] == pytest.approx(-25.0)
    assert sesgo["n"] == 2
    assert pct["valor"] == pytest.approx(-100.0 * 50.0 / 300.0)
    assert pct["series"] == 1


def test_nivel_sin_horas_queda_vacio():
    serie = "pm25-plc2"
    frame = _frame(serie, [(100.0, 90.0)])

    tabla = nivel.tabla({"c": frame})

    vacio = _buscar(tabla, campana="c", tramo="test", nivel="0–25", metrica="sesgo")
    assert vacio["n"] == 0
    assert vacio["series"] == 0
    assert np.isnan(vacio["valor"])


def test_media_de_las_series_con_valor():
    frames = {
        "c": pd.concat(
            [
                _frame("pm25-plc2", [(100.0, 90.0)]),
                _frame("pm25-nie", [(100.0, 110.0)]),
            ],
            ignore_index=True,
        )
    }

    tabla = nivel.tabla(frames)

    fila = _buscar(tabla, campana="c", tramo="test", nivel="≥150", metrica="sesgo")
    assert fila["series"] == 2
    assert fila["valor"] == pytest.approx(0.0)
    assert fila["n"] == 2


def test_valid_junta_las_ventanas_y_ref_recorta_el_test():
    serie = config.ALL_SERIES[0]
    frame = pd.concat(
        [
            _frame(serie, [(100.0, 90.0)], tramo="valid"),
            _frame(serie, [(100.0, 90.0)], tramo="test"),
        ],
        ignore_index=True,
    )

    tabla = nivel.tabla({"c": frame})

    assert _buscar(tabla, campana="c", tramo="valid", nivel="≥150", metrica="sesgo")["n"] == 1
    assert _buscar(tabla, campana="c", tramo="ref", nivel="≥150", metrica="sesgo")["n"] == 0
