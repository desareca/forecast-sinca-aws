"""Tests sinteticos de `hp_sp_analisis` (design 9)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sinca.train import hp_sp_analisis as ha


def _ventana(target, umbral=50.0):
    target = np.asarray(target, dtype=float)
    index = pd.date_range(
        "2023-05-01 23:00", periods=len(target), freq="D",
        tz="America/Santiago",
    )
    return SimpleNamespace(
        nombre="2023-05",
        index=index,
        target=target,
        umbrales=np.full(target.shape[1], float(umbral)),
        tramos={"valid": (0, len(target) - 1)},
    )


def test_filas_comunes_par_exige_las_6_series_en_ambas():
    a = np.ones((3, 6))
    b = np.ones((3, 6))
    a[1, 0] = np.nan
    b[2, 5] = np.nan

    assert list(ha.filas_comunes_par(a, b)) == [True, False, False]


def test_metricas_tramo_valores_a_mano():
    ventana = _ventana([[100.0] * 6, [10.0] * 6])
    pred = np.array([[130.0] * 6, [80.0] * 6])

    out = ha.metricas_tramo(ventana, pred)

    assert (out["tp"], out["fp"], out["fn"], out["tn"]) == (1, 1, 0, 0)
    assert out["dias"] == 2
    assert out["f1"] == pytest.approx(2.0 / 3.0)
    assert out["sesgo"] == pytest.approx(50.0)
    assert out["sesgo_picos"] == pytest.approx(30.0)
    esperado = np.sqrt((51.0 * 30.0**2 + 1.0 * 70.0**2) / 52.0)
    assert out["rmse_pond"] == pytest.approx(float(esperado))


def test_metricas_tramo_con_filas_concretas():
    ventana = _ventana([[100.0] * 6, [10.0] * 6])
    pred = np.array([[130.0] * 6, [80.0] * 6])

    out = ha.metricas_tramo(ventana, pred, filas=np.array([True, False]))

    assert (out["tp"], out["fp"], out["fn"], out["tn"]) == (1, 0, 0, 0)
    assert out["dias"] == 1
    assert out["f1"] == pytest.approx(1.0)
    assert out["sesgo"] == pytest.approx(30.0)
    assert out["sesgo_picos"] == pytest.approx(30.0)
    assert out["rmse_pond"] == pytest.approx(30.0)


def test_agregar_metricas_suma_conteos_y_promedia_finitos():
    filas = [
        {
            "tp": 1, "fp": 1, "fn": 0, "tn": 2, "dias": 4,
            "f1": 0.5, "rmse_pond": 30.0, "sesgo": float("nan"),
            "sesgo_picos": float("nan"),
        },
        {
            "tp": 2, "fp": 0, "fn": 1, "tn": 3, "dias": 6,
            "f1": 0.8, "rmse_pond": 40.0, "sesgo": 5.0,
            "sesgo_picos": float("nan"),
        },
    ]

    out = ha.agregar_metricas(filas)

    assert (out["tp"], out["fp"], out["fn"], out["tn"]) == (3, 1, 1, 5)
    assert out["dias"] == 10
    assert out["f1"] == pytest.approx(6.0 / 8.0)
    assert out["rmse_pond"] == pytest.approx(35.0)
    assert out["sesgo"] == pytest.approx(5.0)
    assert np.isnan(out["sesgo_picos"])


def _fila_regla(factor, corte, fp, sesgo_picos):
    return {
        "factor": factor,
        "corte": corte,
        "fp": fp,
        "sesgo_picos": sesgo_picos,
    }


def test_regla_tres_de_cuatro_y_dos_de_cuatro():
    filas = [
        # factor x1: 3 de 4 (fp 20 y sesgo 0 cuentan como cumple)
        _fila_regla(1, 15, 10, 0.0),
        _fila_regla(1, 30, 20, -1.0),
        _fila_regla(1, 45, 25, -2.0),
        _fila_regla(1, 60, 15, -0.5),
        # factor x5: 2 de 4
        _fila_regla(5, 15, 10, 0.0),
        _fila_regla(5, 30, 20, -1.0),
        _fila_regla(5, 45, 15, 0.1),
        _fila_regla(5, 60, 25, -0.5),
    ]

    out = ha.leer_regla(filas)

    assert out["por_factor"][1.0]["n_ok"] == 3
    assert out["por_factor"][1.0]["cumple"] is True
    assert out["por_factor"][5.0]["n_ok"] == 2
    assert out["por_factor"][5.0]["cumple"] is False
    assert out["cumple"] is False


def test_regla_sesgo_picos_cero_cuenta_y_cumple_en_ambos_factores():
    filas = [
        _fila_regla(factor, corte, 20, 0.0)
        for factor in (1, 5)
        for corte in (15, 30, 45, 60)
    ]

    out = ha.leer_regla(filas)

    assert out["por_factor"][1.0]["cumple"] is True
    assert out["por_factor"][5.0]["cumple"] is True
    assert out["cumple"] is True


def test_resumir_semillas_media_y_rango():
    filas = [
        {"semilla": 0, "rmse_pond": 10.0, "fp": 1, "sesgo_picos": np.nan},
        {"semilla": 1, "rmse_pond": 12.0, "fp": 1, "sesgo_picos": 2.0},
        {"semilla": 2, "rmse_pond": 14.0, "fp": 4, "sesgo_picos": 4.0},
    ]

    out = ha.resumir_semillas(filas, metricas=("rmse_pond", "fp", "sesgo_picos"))

    assert out["rmse_pond"]["media"] == pytest.approx(12.0)
    assert out["rmse_pond"]["rango"] == pytest.approx(4.0)
    assert out["rmse_pond"]["minimo"] == pytest.approx(10.0)
    assert out["rmse_pond"]["maximo"] == pytest.approx(14.0)
    assert out["fp"]["media"] == pytest.approx(2.0)
    assert out["fp"]["rango"] == pytest.approx(3.0)
    assert out["sesgo_picos"]["media"] == pytest.approx(3.0)
    assert out["sesgo_picos"]["rango"] == pytest.approx(2.0)


def test_corte_menor_rmse_pond_empate_toma_el_menor_corte():
    filas = [
        {"corte": 30, "rmse_pond": 20.0},
        {"corte": 15, "rmse_pond": 20.0},
        {"corte": 45, "rmse_pond": 21.0},
    ]

    assert ha.corte_menor_rmse_pond(filas) == 15


def test_corte_menor_rmse_pond_toma_el_minimo():
    filas = [
        {"corte": 15, "rmse_pond": 20.0},
        {"corte": 30, "rmse_pond": 18.0},
    ]

    assert ha.corte_menor_rmse_pond(filas) == 30
