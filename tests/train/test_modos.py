"""Tests del contrato de modos, peso por temporada y bootstrap (design 7)."""
from __future__ import annotations

import numpy as np
import pytest

from sinca.train import modos

SLUGS = tuple(f"s{i}" for i in range(6))


def _modos(k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(6, k)) + 1j * rng.normal(size=(6, k))


# --- Contrato de modos (4.1) ---------------------------------------------------
def test_autovalor_oscilante_da_periodo_y_vida_media():
    lam = 0.9 * np.exp(1j * np.pi / 12)
    modos_matriz = _modos(1)

    fila = modos.mode_rows("2023-01", [lam], modos_matriz, SLUGS)

    assert len(fila) == 1
    assert np.isclose(fila.loc[0, "periodo_h"], 24.0)
    assert np.isclose(fila.loc[0, "vida_media_h"], -np.log(2.0) / np.log(0.9))
    assert np.isclose(fila.loc[0, "lambda_re"], lam.real)
    assert np.isclose(fila.loc[0, "lambda_im"], lam.imag)
    assert np.isclose(fila.loc[0, "modulo"], 0.9)


def test_autovalor_real_positivo_no_tiene_periodo_ni_vida_media():
    fila = modos.mode_rows("2023-01", [0.8], _modos(1), SLUGS)

    assert np.isnan(fila.loc[0, "periodo_h"])
    assert np.isnan(fila.loc[0, "vida_media_h"])


def test_autovalor_de_modulo_mayor_uno_no_tiene_vida_media():
    lam = 1.05 * np.exp(1j * np.pi / 12)
    fila = modos.mode_rows("2023-01", [lam], _modos(1), SLUGS)

    assert np.isclose(fila.loc[0, "periodo_h"], 24.0)
    assert np.isnan(fila.loc[0, "vida_media_h"])


def test_los_pesos_por_serie_suman_uno():
    fila = modos.mode_rows("2023-01", [0.9, 0.8, 0.7], _modos(3), SLUGS)

    pesos = fila[[f"peso_{slug}" for slug in SLUGS]].to_numpy()
    assert np.allclose(pesos.sum(axis=1), 1.0)


def test_autovalores_con_semilla_tres_respetan_el_contrato():
    lambdas = np.array([0.5 + 0.5j, 0.9 - 0.2j, 0.7])
    fila = modos.mode_rows(
        "2025-01", lambdas, _modos(3), SLUGS, semilla=3, replica=4
    )

    columnas = [*modos.MODE_COLUMNS, *(f"peso_{slug}" for slug in SLUGS)]
    assert list(fila.columns) == columnas
    assert set(fila["ventana"]) == {"2025-01"}
    assert set(fila["semilla"]) == {3}
    assert set(fila["replica"]) == {4}
    assert set(fila["familia"]) == {"dmd"}
    assert fila["k"].tolist() == [0, 1, 2]
    # Orden: modulo descendente.
    assert fila["modulo"].is_monotonic_decreasing
    # Las columnas de autovalor son reales, no complejas.
    assert fila["lambda_re"].dtype == float
    assert fila["lambda_im"].dtype == float


def test_modos_y_autovalores_deben_coincidir():
    with pytest.raises(ValueError):
        modos.mode_rows("2023-01", [0.9, 0.8], _modos(1), SLUGS)


def test_modos_vacios_tienen_las_columnas_del_contrato():
    vacio = modos.empty_mode_rows(SLUGS)

    assert vacio.empty
    assert list(vacio.columns) == [
        *modos.MODE_COLUMNS,
        *(f"peso_{slug}" for slug in SLUGS),
    ]
    assert list(modos.empty_season_rows().columns) == list(modos.SEASON_COLUMNS)
