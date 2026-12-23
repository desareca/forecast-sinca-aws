"""Tests de la página Ventanas: colores de línea (iteración I10)."""
from __future__ import annotations

import pandas as pd

from sinca.dashboard.calc import windows
from sinca.dashboard.pages.modelos import ventanas


def _wide(modelos: int) -> pd.DataFrame:
    index = pd.Index(windows.WINDOWS[:12], name="ventana")
    return pd.DataFrame(
        {f"modelo-{numero}": [float(numero)] * len(index) for numero in range(modelos)},
        index=index,
    )


def test_cada_linea_tiene_un_color_distinto():
    fig = ventanas.figura(_wide(12), "rmse")

    colores = [trace.line.color for trace in fig.data]

    assert len(colores) == 12
    assert len(set(colores)) == 12


def test_mas_modelos_que_colores_repite_la_paleta():
    fig = ventanas.figura(_wide(len(ventanas.COLORES) + 2), "rmse")

    colores = [trace.line.color for trace in fig.data]

    assert colores[len(ventanas.COLORES)] == ventanas.COLORES[0]


def test_lineas_unen_ventanas_faltantes():
    """Ventana faltante: la línea une el punto anterior con el siguiente."""
    wide = _wide(1)
    wide.iloc[1, 0] = float("nan")

    fig = ventanas.figura(wide, "rmse")

    assert all(trace.connectgaps is True for trace in fig.data)
    assert len(fig.data[0].y) == len(wide)
    assert pd.isna(fig.data[0].y[1])
