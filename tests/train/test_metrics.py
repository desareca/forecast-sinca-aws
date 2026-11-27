"""Tests de metricas por serie (D17, `sinca.train.metrics`)."""
from __future__ import annotations

import numpy as np
import pytest

from sinca.train.metrics import METRICS, evaluate, icap_threshold


def test_valores_conocidos() -> None:
    values, n = evaluate([10.0, 200.0], [10.0, 100.0], "pm25")
    assert n == 2
    assert values["rmse"] == pytest.approx(70.7107, rel=1e-4)
    assert values["rmse_pond"] == pytest.approx(99.6695, rel=1e-4)
    assert values["mae"] == pytest.approx(50.0)
    assert values["sesgo"] == pytest.approx(-50.0)


def test_umbral_desde_icap() -> None:
    assert icap_threshold("pm25") == 50.0
    assert icap_threshold("pm10") == 150.0


def test_registro_extensible() -> None:
    assert set(METRICS) == {"rmse", "rmse_pond", "mae", "sesgo"}


def test_filas_sin_real_o_predicho_no_cuentan() -> None:
    values, n = evaluate(
        [10.0, np.nan, 200.0, 30.0],
        [10.0, 20.0, np.nan, 30.0],
        "pm25",
    )
    assert n == 2
    assert values["rmse"] == pytest.approx(0.0)
    assert values["sesgo"] == pytest.approx(0.0)
