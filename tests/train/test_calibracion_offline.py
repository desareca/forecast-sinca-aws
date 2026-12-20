"""Tests del nucleo de calibracion offline (D67, tareas 1.1, 1.3, 1.4)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.train import calibracion, calibracion_offline as co, gec

TZ = "America/Santiago"


# --- 1.1 Ajuste y aplicacion --------------------------------------------------
def test_identidad_v0_y_v241() -> None:
    yhat = np.array([0.0, 2.5, 10.0, 100.0])
    assert co.aplicar_v0(yhat, 0.0, 1.0).tolist() == yhat.tolist()
    x_t = np.array([0.0, 60.0, 200.0, 200.0])
    umbral = 50.0
    mask = np.array([True, False, True, True])
    salida = co.aplicar_v241(yhat, x_t, umbral, mask, 0.0, 1.0, 0.0)
    assert salida.tolist() == yhat.tolist()


def test_recorte_a_cero_v241() -> None:
    yhat = np.array([1.0, 10.0, 20.0])
    x_t = np.zeros(3)
    mask = np.ones(3, dtype=bool)
    salida = co.aplicar_v241(yhat, x_t, 50.0, mask, -5.0, 1.0, 0.0)
    sin_recorte = calibracion.aplicar_v241(yhat, x_t, 50.0, mask, -5.0, 1.0, 0.0)
    assert sin_recorte[0] < 0.0
    assert salida.tolist() == [0.0, 5.0, 15.0]


def test_filas_nan_fuera_del_ajuste() -> None:
    y = np.array([12.0, np.nan, 32.0, 42.0])
    yhat = np.array([10.0, 20.0, 30.0, np.inf])
    a, b, n = co.ajustar_v0(y, yhat, 50.0)
    assert n == 2
    assert (a, b) == pytest.approx((2.0, 1.0))
    assert (a, b) == pytest.approx(
        calibracion.ajustar(np.array([12.0, 32.0]), np.array([10.0, 30.0]), 50.0)
    )

    x_t = np.array([100.0, np.inf, 60.0, 60.0])
    mask = np.ones(4, dtype=bool)
    a2, b2, c2, n2 = co.ajustar_v241(y, yhat, x_t, 50.0, mask)
    assert n2 == 2
    limpio = co.ajustar_v241(
        np.array([12.0, 32.0]),
        np.array([10.0, 30.0]),
        np.array([100.0, 60.0]),
        50.0,
        np.ones(2, dtype=bool),
    )
    assert (a2, b2, c2) == pytest.approx(limpio[:3])


def test_v241_sin_gec_da_identidad() -> None:
    y = np.array([10.0, 20.0, 30.0])
    yhat = np.array([8.0, 15.0, 25.0])
    x_t = np.array([60.0, 70.0, 80.0])
    a, b, c, n = co.ajustar_v241(
        y, yhat, x_t, 50.0, np.zeros(3, dtype=bool)
    )
    assert (a, b, c) == (0.0, 1.0, 0.0)
    assert n == 3


def test_mismos_valores_que_calibracion_a_mano() -> None:
    rng = np.random.default_rng(4)
    n = 80
    yhat = np.linspace(5.0, 120.0, n)
    y = 2.0 + 0.9 * yhat + rng.normal(0.0, 2.0, size=n)
    umbral = np.array([50.0, 150.0] * 3, dtype=float)
    x_t = 40.0 + 30.0 * rng.random((n, 6))
    mask = gec.zone_mask(pd.date_range("2023-07-01", periods=n, freq="h", tz=TZ))

    for s in range(6):
        a, b, cont = co.ajustar_v0(y, yhat, umbral[s])
        assert cont == n
        assert (a, b) == calibracion.ajustar(y, yhat, umbral[s])
        assert np.array_equal(
            co.aplicar_v0(yhat, a, b),
            np.maximum(0.0, calibracion.aplicar(yhat, a, b)),
        )

        a2, b2, c2, cont2 = co.ajustar_v241(
            y, yhat, x_t[:, s], umbral[s], mask
        )
        assert cont2 == n
        assert (a2, b2, c2) == calibracion.ajustar_v241(
            y, yhat, x_t[:, s], umbral[s], mask
        )
        esperado = np.maximum(
            0.0,
            calibracion.aplicar_v241(
                yhat, x_t[:, s], umbral[s], mask, a2, b2, c2
            ),
        )
        assert np.array_equal(
            co.aplicar_v241(yhat, x_t[:, s], umbral[s], mask, a2, b2, c2),
            esperado,
        )
