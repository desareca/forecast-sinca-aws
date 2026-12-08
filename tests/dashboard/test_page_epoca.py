"""Tests de las tablas de la página Época y nivel (design 4-6)."""
from __future__ import annotations

import pandas as pd

from sinca.dashboard.calc import nivel
from sinca.dashboard.pages.modelos import epoca


def _tabla_nivel() -> pd.DataFrame:
    rows = []
    for campana in ("a", "b"):
        for nombre in nivel.NIVELES:
            for metrica, alto in (("sesgo", -2.5), ("sesgo_pct", -16.7)):
                rows.append(
                    {
                        "campana": campana,
                        "tramo": "test",
                        "nivel": nombre,
                        "metrica": metrica,
                        "valor": alto if nombre == "≥150" else float("nan"),
                        "n": 2,
                        "series": 1,
                    }
                )
    return pd.DataFrame(rows)


def test_tabla_nivel_muestra_los_valores():
    display = epoca._tabla_nivel(_tabla_nivel(), "test", "sesgo", "µg/m³")

    assert list(display.columns) == list(nivel.NIVELES)
    assert display.loc["a", "≥150"] == "-2.50 (1/6 · n 2)"
    assert display.loc["b", "0–25"] == "–"


def test_tabla_nivel_en_porcentaje():
    display = epoca._tabla_nivel(_tabla_nivel(), "test", "sesgo_pct", "% del real")

    assert display.loc["a", "≥150"] == "-16.70 % (1/6 · n 2)"
