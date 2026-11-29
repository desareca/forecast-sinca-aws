"""Tests de `dashboard/calc/modes.py`: bandas y modo elegido (design 3, D34)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc import modes


def _lambda(periodo: float, modulo: float = 0.97) -> complex:
    return modulo * np.exp(1j * 2.0 * np.pi / periodo)


@pytest.mark.parametrize(
    ("periodo", "esperada"),
    [
        (21.9, modes.OTRAS),
        (22.0, modes.DIARIO),
        (26.0, modes.DIARIO),
        (26.1, modes.OTRAS),
        (11.0, modes.SEMIDIARIO),
        (13.0, modes.SEMIDIARIO),
        (72.1, modes.LENTO),
    ],
)
def test_banda_por_periodo(periodo, esperada):
    valor = _lambda(periodo)

    assert modes.banda(valor.real, valor.imag) == esperada


def test_lambda_real_es_lento():
    assert modes.banda(0.99, 0.0) == modes.LENTO


def test_lambda_real_negativo_es_otras():
    assert modes.banda(-0.9, 0.0) == modes.OTRAS


def test_modo_de_la_banda_ordena_por_modulo_descendente():
    frame = pd.DataFrame(
        {
            "ventana": ["2023-01"] * 3,
            "replica": [0] * 3,
            "k": [0, 1, 2],
            "lambda_re": [0.90, 0.99, 0.95],
            "lambda_im": [0.0, 0.0, 0.0],
            "modulo": [0.90, 0.99, 0.95],
        }
    )

    # Sin período los tres son "lento"; el orden es por |lambda|.
    assert modes.modo_banda(frame, modes.LENTO, 1)["modulo"] == 0.99
    assert modes.modo_banda(frame, modes.LENTO, 2)["modulo"] == 0.95
    assert modes.modo_banda(frame, modes.LENTO, 3)["modulo"] == 0.90
    assert modes.modo_banda(frame, modes.LENTO, 4) is None


def test_conjugado_no_se_cuenta_dos_veces():
    diario = _lambda(24.0, 0.95)
    frame = pd.DataFrame(
        {
            "ventana": ["2023-01"] * 2,
            "replica": [0] * 2,
            "k": [0, 1],
            "lambda_re": [diario.real, diario.real],
            "lambda_im": [-diario.imag, diario.imag],
            "modulo": [abs(diario), abs(diario)],
        }
    )

    assert len(modes.modos_banda(frame, modes.DIARIO)) == 1


def test_marca_inestable():
    frame = pd.DataFrame(
        {
            "ventana": ["2023-01"] * 2,
            "replica": [0] * 2,
            "k": [0, 1],
            "lambda_re": [0.99, 1.01],
            "lambda_im": [0.0, 0.0],
            "modulo": [0.99, 1.01],
        }
    )

    out = modes.con_banda(frame)

    assert out["inestable"].tolist() == [False, True]
