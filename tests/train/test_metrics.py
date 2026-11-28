"""Tests de metricas por serie (D17, D21, `sinca.train.metrics`)."""
from __future__ import annotations

import numpy as np
import pytest

from sinca.train.metrics import (
    METRICS,
    evaluate,
    icap_threshold,
    weights,
)


def test_valores_conocidos() -> None:
    values = evaluate([10.0, 200.0], [10.0, 100.0], "pm25")
    assert values["rmse"][0] == pytest.approx(70.7107, rel=1e-4)
    assert values["rmse_pond"][0] == pytest.approx(99.6695, rel=1e-4)
    assert values["mae"][0] == pytest.approx(50.0)
    assert values["sesgo"][0] == pytest.approx(-50.0)
    assert values["rmse"][1] == 2


def test_umbral_desde_icap() -> None:
    assert icap_threshold("pm25") == 50.0
    assert icap_threshold("pm10") == 150.0


def test_registro_extensible() -> None:
    assert set(METRICS) == {
        "rmse",
        "rmse_pond",
        "mae",
        "sesgo",
        "rmse_picos",
        "sesgo_picos",
    }


def test_filas_sin_real_o_predicho_no_cuentan() -> None:
    values = evaluate(
        [10.0, np.nan, 200.0, 30.0],
        [10.0, 20.0, np.nan, 30.0],
        "pm25",
    )
    assert values["rmse"][1] == 2
    assert values["rmse"][0] == pytest.approx(0.0)
    assert values["sesgo"][0] == pytest.approx(0.0)


def test_picos_caso_del_spec() -> None:
    values = evaluate([10.0, 200.0, 60.0], [10.0, 100.0, 60.0], "pm25")
    assert values["rmse"][1] == 3
    assert values["rmse_picos"][0] == pytest.approx(70.7107, rel=1e-4)
    assert values["sesgo_picos"][0] == pytest.approx(-50.0)
    assert values["rmse_picos"][1] == 2
    assert values["sesgo_picos"][1] == 2


def test_umbral_estricto() -> None:
    values = evaluate([50.0, 50.1], [10.0, 10.0], "pm25")
    assert values["rmse_picos"][1] == 1
    assert values["sesgo_picos"][1] == 1


def test_sin_picos_valor_nulo_y_n_cero() -> None:
    values = evaluate([10.0, 20.0], [10.0, 20.0], "pm25")
    assert values["rmse_picos"][0] is None or np.isnan(values["rmse_picos"][0])
    assert values["rmse_picos"][1] == 0
    assert np.isnan(values["sesgo_picos"][0])
    assert values["sesgo_picos"][1] == 0


def test_weights_dispara_con_el_exceso() -> None:
    assert weights([0.0, 50.0, 100.0], 50.0).tolist() == [1.0, 1.0, 51.0]
