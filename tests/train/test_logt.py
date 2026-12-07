"""Tests de la vuelta a ug/m3 en log (`sinca.train.logt`, design 3 y 4)."""
from __future__ import annotations

import numpy as np

from sinca.train import logt


def test_finalizar_promedia_despues_del_expm1():
    x = np.array([[[1.0], [2.0], [3.0]], [[0.0], [0.0], [0.0]]])
    tope = np.array([np.inf])

    out = logt.finalizar(x, tope)

    esperado = np.mean([np.expm1(1.0), np.expm1(2.0), np.expm1(3.0)])
    assert np.isclose(out[0, 0], esperado)
    assert np.isclose(out[1, 0], 0.0)
    # No es `expm1` del promedio.
    assert not np.isclose(out[0, 0], np.expm1(2.0))


def test_finalizar_suma_sigma_y_aplica_tope():
    x = np.array([[[1.0], [5.0]]])
    tope = np.array([2.0])
    sigma2 = np.array([[1.0], [1.0]])

    out = logt.finalizar(x, tope, sigma2)

    # Paso 1: expm1(1 + 0.5); paso 2: expm1(min(5.5, 2)).
    esperado = (np.expm1(1.5) + np.expm1(2.0)) / 2.0
    assert np.isclose(out[0, 0], esperado)


def test_finalizar_deja_nan_las_filas_no_usables():
    x = np.full((2, 3, 1), 1.0)
    x[1] = np.nan

    out = logt.finalizar(x, np.array([np.inf]))

    assert np.isfinite(out[0, 0])
    assert np.isnan(out[1, 0])


def test_recortes_cuenta_pasos_finitos_y_recortados_por_serie():
    x = np.array([[[1.0, 1.0], [3.0, np.nan]], [[np.nan, 1.0], [1.0, 1.0]]])
    tope = np.array([2.0, 2.0])

    pasos, recortados = logt.recortes(x, tope)

    assert pasos.tolist() == [3, 3]
    assert recortados.tolist() == [1, 0]
    # Con correccion en la serie 0, todos sus pasos superan el tope.
    _, recortados_bc = logt.recortes(x, tope, np.array([[3.0, 0.0], [3.0, 0.0]]))
    assert recortados_bc.tolist() == [3, 0]


def test_sigma2_a_mano():
    filas, pasos, series = 40, 2, 1
    raw = np.linspace(1.0, 5.0, filas + pasos)[:, None]
    observado = np.ones_like(raw, dtype=bool)
    x = np.zeros((filas, pasos, series))

    sigma2, n, sin_corregir = logt.sigma2_residuos(
        x, raw, observado, 0, filas + pasos - 1, 0
    )

    esperado_k1 = np.var(np.log1p(raw[1 : filas + 1, 0]), ddof=0)
    esperado_k2 = np.var(np.log1p(raw[2 : filas + 2, 0]), ddof=0)
    assert np.isclose(sigma2[0, 0], esperado_k1)
    assert np.isclose(sigma2[1, 0], esperado_k2)
    assert n[0, 0] == filas
    assert n[1, 0] == filas
    assert sin_corregir == []


def test_ultimas_filas_del_train_no_aportan_a_los_pasos_que_se_salen():
    filas, pasos = 80, 24
    fin_train = filas - 1
    raw = np.ones((filas + pasos, 1))
    observado = np.ones_like(raw, dtype=bool)
    x = np.zeros((filas, pasos, 1))
    # Anomalia en las ultimas 5 filas del train: solo pesa en los pasos cortos.
    x[75:] = 100.0

    sigma2, n, _ = logt.sigma2_residuos(x, raw, observado, 0, fin_train, 0)

    # Paso k: cuentan las filas t <= fin_train - k.
    for k in range(1, pasos + 1):
        assert n[k - 1, 0] == filas - k
    # k >= 5 ya no ve las filas anomalas: residuo constante log(2), varianza 0.
    assert np.allclose(sigma2[4:, 0], 0.0)
    assert sigma2[0, 0] > 0.0


def test_celda_con_menos_de_30_residuos_sin_corregir():
    filas, pasos = 20, 2
    raw = np.ones((filas + pasos, 1))
    observado = np.ones_like(raw, dtype=bool)
    x = np.zeros((filas, pasos, 1))

    sigma2, n, sin_corregir = logt.sigma2_residuos(x, raw, observado, 0, filas, 0)

    assert n.max() <= 20
    assert np.allclose(sigma2, 0.0)
    assert sorted(sin_corregir) == [(1, 0), (2, 0)]


def test_sesgo_con_ruido_lognormal_menor_con_correccion():
    rng = np.random.default_rng(0)
    filas, pasos = 800, 24
    sigma = 0.4
    latente = 4.0
    raw = np.expm1(latente + rng.normal(0.0, sigma, size=(filas + pasos, 1)))
    observado = np.ones_like(raw, dtype=bool)
    # El modelo predice el latente sin error; el residuo es el ruido lognormal.
    x = np.full((filas, pasos, 1), latente)
    tope = np.array([np.inf])

    sigma2, n, sin_corregir = logt.sigma2_residuos(
        x, raw, observado, 0, filas + pasos - 1, 0
    )
    sin = logt.finalizar(x, tope)
    con = logt.finalizar(x, tope, sigma2)

    objetivo = raw[1 : filas + 1, 0]
    sesgo_sin = abs(np.mean(sin[:, 0]) - np.mean(objetivo))
    sesgo_con = abs(np.mean(con[:, 0]) - np.mean(objetivo))
    assert sin_corregir == []
    assert sesgo_con < sesgo_sin
    # Sin correccion subestima el promedio de la escala original.
    assert np.mean(sin[:, 0]) < np.mean(objetivo)
