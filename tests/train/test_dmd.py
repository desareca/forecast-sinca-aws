"""Tests de la matematica del DMD (`sinca.train.dmd`, design 4, D28)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.train import dmd, zona_frame

TZ = "America/Santiago"
UMBRAL6 = np.array([50.0, 150.0, 50.0, 150.0, 50.0, 150.0])
MEDIA6 = np.zeros(6)
DESV6 = np.ones(6)


# --- Utilidades ---------------------------------------------------------------
def _frame(hours: int = 120, gaps: dict[str, tuple[int, int]] | None = None):
    """Frame de 6 series con huecos `{slug: (inicio, largo)}`."""
    index = pd.date_range(pd.Timestamp("2025-01-01", tz=TZ), periods=hours, freq="h")
    horas = np.arange(hours, dtype=float)
    values = {
        f"s{i}": 10.0 + 3.0 * np.sin(2 * np.pi * horas / 24.0 + i)
        for i in range(6)
    }
    for slug, (ini, largo) in (gaps or {}).items():
        values[slug][ini : ini + largo] = np.nan
    return zona_frame.build(
        {slug: pd.Series(values[slug], index=index) for slug in values},
        {slug: pd.Series(np.zeros(hours), index=index) for slug in values},
    )


def _predict_frame(frame, h: int = 24, ini: int = 30, fin: int = 100) -> np.ndarray:
    """Prediccion con `K` identidad, para aislar la regla del estado inicial."""
    z = frame.values.to_numpy()
    states = dmd.states_in(z, h, ini, fin)
    observado = frame.observado.to_numpy()[ini : fin + 1]
    dim = h * z.shape[1]
    return dmd.predict(np.eye(dim), np.eye(dim), states, observado, MEDIA6, DESV6)


def _sistema(theta: float = np.pi / 12, rho: float = 0.995, n: int = 400):
    """Sistema lineal 2d exacto: `x_{t+1} = A x_t` con autovalores `rho e^{+-i theta}`."""
    t = np.arange(n, dtype=float)
    modo = (rho * np.exp(1j * theta)) ** t
    return np.column_stack([np.real(modo), np.imag(modo)])


# --- Estados y pares (2.1) ----------------------------------------------------
def test_peso_de_un_par_con_episodio():
    concentraciones = np.array([[80.0, 10.0, 20.0, 30.0, 40.0, 45.0]])
    w = dmd.episode_weights(concentraciones, UMBRAL6)

    assert w.tolist() == [31.0]


def test_peso_sin_episodios_es_uno():
    concentraciones = np.array([[10.0, 100.0, 10.0, 100.0, 10.0, 100.0]])
    assert dmd.episode_weights(concentraciones, UMBRAL6).tolist() == [1.0]


def test_ningun_par_usa_filas_fuera_del_tramo():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(200, 6))
    pares = dmd.pairs_in(z, z, h=24, ini=100, fin=150, umbral=UMBRAL6, pesos=True)

    assert len(pares) > 0
    assert pares.pos.min() == 100
    assert pares.pos.max() == 150
    assert np.all(np.isfinite(pares.x0)) and np.all(np.isfinite(pares.x1))


def test_par_con_la_fila_t_interpolada_se_usa():
    frame = _frame(gaps={"s0": (50, 3)})
    z = frame.values.to_numpy()
    pares = dmd.pairs_in(z, z, h=24, ini=30, fin=100, umbral=UMBRAL6)

    # La interpolacion de las filas 50..52 esta en el estado de t; el par existe.
    assert set(range(50, 53)) <= set(pares.pos.tolist())


def test_hueco_largo_deja_sin_pares():
    frame = _frame(gaps={"s0": (50, 5)})
    z = frame.values.to_numpy()
    pares = dmd.pairs_in(z, z, h=24, ini=30, fin=100, umbral=UMBRAL6)

    usados = set(pares.pos.tolist())
    # Cualquier par cuyo estado toque el hueco queda fuera.
    assert not usados & set(range(50, 50 + 24))


def test_estados_apilados_en_orden_t_y_retardos():
    z = np.arange(24.0).reshape(12, 2)
    estados = dmd.delay_states(z, 3)

    assert estados.shape == (10, 6)
    assert estados[0].tolist() == [4.0, 5.0, 2.0, 3.0, 0.0, 1.0]


# --- Ajuste (2.2) -------------------------------------------------------------
def test_sistema_sintetico_recupera_los_autovalores():
    x = _sistema()
    pares = dmd.pairs_in(x, x, h=3, ini=2, fin=len(x) - 1, umbral=np.array([50.0, 150.0]))
    factor = dmd.factorize(pares.x0, pares.x1)
    K = dmd.operator(factor, r=2)

    valores = np.linalg.eigvals(K)
    assert np.allclose(np.sort(np.abs(valores)), 0.995)
    assert np.allclose(np.sort(np.angle(valores)), [-np.pi / 12, np.pi / 12])


def test_recorte_lleva_el_modulo_a_uno_sin_cambiar_el_angulo():
    theta, rho = 0.7, 1.2
    # Rotacion escalada: autovalores rho e^{+-i theta}.
    K = rho * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    out = dmd.recorte(K)
    valores = np.linalg.eigvals(out)
    assert np.allclose(np.abs(valores), 1.0)
    assert np.allclose(np.sort(np.angle(valores)), np.sort([-theta, theta]))


def test_r_mayor_que_el_estado_usa_el_tope():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(120, 2))
    umbral = np.array([50.0, 150.0])
    pares = dmd.pairs_in(z, z, h=2, ini=1, fin=119, umbral=umbral)
    factor = dmd.factorize(pares.x0, pares.x1)

    K = dmd.operator(factor, r=1000)
    assert K.shape == (factor.dim, factor.dim)
    assert np.allclose(K, dmd.operator(factor, factor.dim))


def test_pesos_uno_es_igual_al_ajuste_sin_pesos():
    rng = np.random.default_rng(2)
    x0 = rng.normal(size=(100, 4))
    x1 = rng.normal(size=(100, 4))
    sin = dmd.factorize(x0, x1)
    con = dmd.factorize(x0, x1, np.ones(100))

    assert np.allclose(sin.s, con.s)
    assert np.allclose(dmd.operator(sin, 3), dmd.operator(con, 3))


def test_pesos_cambian_el_operador():
    rng = np.random.default_rng(3)
    x0 = rng.normal(size=(100, 3))
    x1 = rng.normal(size=(100, 3))
    w = np.ones(100)
    w[:10] = 50.0

    sin = dmd.operator(dmd.factorize(x0, x1), 3)
    con = dmd.operator(dmd.factorize(x0, x1, w), 3)
    assert not np.allclose(sin, con)


# --- Rollout (2.3) ------------------------------------------------------------
def test_k_identidad_devuelve_el_valor_actual_de_cada_serie():
    rng = np.random.default_rng(4)
    estados = rng.normal(size=(10, 6))

    pred = dmd.predict(np.eye(6), np.eye(6), estados, None, MEDIA6, DESV6)
    assert np.allclose(pred, estados)


def test_equivale_a_iterar_paso_a_paso():
    rng = np.random.default_rng(5)
    K = rng.normal(size=(3, 3)) * 0.5
    estados = rng.normal(size=(5, 3))
    paso = estados.copy()
    total = np.zeros_like(estados)
    for _ in range(dmd.STEPS):
        paso = paso @ K.T
        total += paso
    esperado = total / dmd.STEPS

    pred = dmd.predict(K, np.eye(3), estados, None, np.zeros(3), np.ones(3))
    assert np.allclose(pred, esperado)


def test_estado_con_hueco_largo_sin_prediccion():
    frame = _frame(gaps={"s0": (40, 5)})
    pred = _predict_frame(frame)

    # Posiciones 30..100; el hueco 40..44 ensucia el estado hasta t = 44 + 23.
    assert np.isnan(pred[40 - 30 : 44 + 24 - 30]).all()
    assert np.isfinite(pred[68 - 30 :]).all()


def test_fila_t_interpolada_sin_prediccion():
    frame = _frame(gaps={"s0": (40, 3)})
    pred = _predict_frame(frame)

    # El estado es finito (interpolado), pero t = 40, 41, 42 no estan observadas.
    assert np.isnan(pred[40 - 30 : 43 - 30]).all()


def test_retardo_interpolado_con_prediccion():
    frame = _frame(gaps={"s0": (40, 3)})
    pred = _predict_frame(frame)

    # t = 43: fila observada en las 6 series y el retardo interpolado es valido.
    assert frame.observado.iloc[43].all()
    assert np.isfinite(pred[43 - 30]).all()


def test_prediccion_igual_al_valor_actual_con_k_identidad():
    frame = _frame()
    pred = _predict_frame(frame)
    z = frame.values.to_numpy()

    assert np.allclose(pred, z[30 : 101])


def test_control_desconocido_falla():
    rng = np.random.default_rng(6)
    z = rng.normal(size=(80, 2))
    pares = dmd.pairs_in(z, z, h=2, ini=1, fin=79, umbral=np.array([50.0, 150.0]))
    factor = dmd.factorize(pares.x0, pares.x1)

    with pytest.raises(ValueError, match="control"):
        dmd.operator(factor, 2, "inventado")
