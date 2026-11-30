"""Tests del DMDc (`sinca.train.dmdc`, design 4 y 5, D38)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.train import dmdc, dmd, zona_frame

TZ = "America/Santiago"
UMBRAL6 = np.array([50.0, 150.0, 50.0, 150.0, 50.0, 150.0])


def _ventana(
    n: int = 200,
    meteo: int = 9,
    control: bool = True,
    train_fin: int = 140,
) -> zona_frame.Ventana:
    """Ventana sintetica `[MP 6 ; meteo]` con control opcional."""
    index = pd.date_range(pd.Timestamp("2025-01-01", tz=TZ), periods=n, freq="h")
    horas = np.arange(n, dtype=float)
    raw = np.column_stack(
        [10.0 + 3.0 * np.sin(2 * np.pi * horas / 24.0 + i) + i for i in range(6)]
    )
    media = raw[: train_fin + 1].mean(axis=0)
    desv = raw[: train_fin + 1].std(axis=0)
    z = (raw - media) / desv

    meteo_z = None
    if meteo:
        met_raw = np.column_stack(
            [5.0 + 2.0 * np.cos(2 * np.pi * horas / 24.0 + j) for j in range(meteo)]
        )
        meteo_z = (met_raw - met_raw[: train_fin + 1].mean(axis=0)) / met_raw[
            : train_fin + 1
        ].std(axis=0)

    c = None
    if control:
        control_raw = np.column_stack(
            [np.sin(2 * np.pi * horas / 24.0 + j) for j in range(6)]
        )
        extra = np.column_stack(
            [
                np.sin(2 * np.pi * (np.arange(n, n + 23) + j) / 24.0)
                for j in range(6)
            ]
        )
        control_raw = np.vstack([control_raw, extra])
        media_c = control_raw[: train_fin + 1].mean(axis=0)
        desv_c = control_raw[: train_fin + 1].std(axis=0)
        c = (control_raw - media_c) / desv_c

    return zona_frame.Ventana(
        nombre="sintetica",
        index=index,
        z=z,
        raw=raw,
        observado=np.ones((n, 6), dtype=bool),
        target=0.9 * raw + 1.0,
        media=media,
        desv=desv,
        umbrales=UMBRAL6,
        tramos={"train": (0, train_fin), "valid": (train_fin + 1, n - 1)},
        meteo=meteo_z,
        meteo_observado=None if meteo_z is None else np.ones(meteo_z.shape, dtype=bool),
        c=c,
    )


# --- Estados y pares (2.1) ----------------------------------------------------
def test_dimension_del_estado_aumentado():
    assert dmdc.state_dim(_ventana(meteo=9), 72) == 6 * 72 + 9 * 24
    assert dmdc.state_dim(_ventana(meteo=0), 72) == 6 * 72


def test_bloque_de_mp_es_el_de_dmd():
    ventana = _ventana()
    h = 12

    estados = dmdc.states_in(ventana, h, dmdc.METEO_DELAYS - 1, 150)
    mp = dmd.states_in(
        ventana.z, h, dmdc.METEO_DELAYS - 1, 150
    )

    assert np.array_equal(estados[:, : h * 6], mp)
    assert estados.shape[1] == h * 6 + 9 * 24


def test_ningun_par_usa_filas_de_valid():
    pares = dmdc.train_pairs(_ventana(), h=6)

    assert len(pares) > 0
    assert pares.pos.max() == 140
    # La meteo exige 24 retardos: el primer `t+1` utilizable es 24.
    assert pares.pos.min() == 24


def test_peso_solo_con_mp_aunque_la_meteo_sea_alta():
    ventana = _ventana()
    ventana.raw = ventana.raw.copy()
    ventana.raw[50, 0] = 80.0
    ventana.meteo = np.full(ventana.meteo.shape, 1e6)

    pares = dmdc.train_pairs(ventana, h=6, pesos=True)
    peso = dict(zip(pares.pos.tolist(), pares.w.tolist()))

    assert peso[50] == pytest.approx(31.0)
    assert peso[49] == pytest.approx(1.0)


# --- Ajuste (2.2) -------------------------------------------------------------
def test_sistema_con_control_recupera_a_y_b():
    rng = np.random.default_rng(0)
    dim, n_control = 3, 2
    A = np.array([[0.8, 0.1, 0.0], [-0.1, 0.7, 0.2], [0.0, -0.2, 0.6]])
    B = np.array([[0.3, -0.1], [0.2, 0.4], [-0.3, 0.1]])
    n = 3000
    control = rng.normal(size=(n, n_control))
    x = np.zeros((n, dim))
    for t in range(n - 1):
        x[t + 1] = x[t] @ A.T + control[t] @ B.T

    pares = dmdc.Pares(
        x0=x[:-1],
        c=control[:-1],
        x1=x[1:],
        w=np.ones(n - 1),
        pos=np.arange(1, n),
    )
    factor = dmdc.factorize(pares)
    a_hat, b_hat = dmdc.operator(factor, r=dim, control="ridge-1e-4")
    v = dmdc.basis(factor, dim)

    assert a_hat.shape == (dim, dim) and b_hat.shape == (dim, n_control)
    assert np.allclose(a_hat, v.T @ A @ v, atol=5e-3)
    assert np.allclose(b_hat, v.T @ B, atol=1e-3)


def test_sin_calendario_a_es_el_operador_de_dmd():
    rng = np.random.default_rng(1)
    dim = 4
    x0 = rng.normal(size=(200, dim))
    x1 = rng.normal(size=(200, dim))
    pares = dmdc.Pares(
        x0=x0, c=np.empty((200, 0)), x1=x1, w=np.ones(200), pos=np.arange(1, 201)
    )

    factor = dmdc.factorize(pares)
    a_hat, b_hat = dmdc.operator(factor, r=3, control="ridge-1e-4")
    esperado = dmd.operator(dmd.factorize(x0, x1), 3, "ridge-1e-4")

    assert b_hat is None
    assert np.allclose(a_hat, esperado)


def test_pesos_uno_es_igual_al_ajuste_sin_pesos():
    rng = np.random.default_rng(2)
    x0 = rng.normal(size=(150, 4))
    x1 = rng.normal(size=(150, 4))
    c = rng.normal(size=(150, 2))
    pares = dmdc.Pares(x0=x0, c=c, x1=x1, w=np.ones(150), pos=np.arange(1, 151))

    sin = dmdc.factorize(pares, pesos=False)
    con = dmdc.factorize(pares, pesos=True)

    assert np.allclose(sin.s, con.s)
    assert np.allclose(
        dmdc.operator(sin, 3, "ridge-1e-4")[0],
        dmdc.operator(con, 3, "ridge-1e-4")[0],
    )


# --- Rollout (2.3) ------------------------------------------------------------
def _sistema_rollout(dim: int, r: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(dim, r)))
    A = rng.normal(size=(r, r)) * 0.4
    B = rng.normal(size=(r, 6)) * 0.2
    return A, B, q


def test_prediccion_equivale_a_iterar_24_pasos():
    ventana = _ventana(meteo=0, control=True)
    A, B, V = _sistema_rollout(6)
    t = 40
    estados = ventana.z[t : t + 1]

    out = dmdc.predict(
        estados,
        ventana.observado[t : t + 1],
        ventana.c[t : t + 24],
        A,
        B,
        V,
        ventana.media,
        ventana.desv,
    )

    x = estados[0] @ V
    total = np.zeros(len(ventana.media))
    for k in range(1, dmdc.STEPS + 1):
        x = A @ x + B @ ventana.c[t + k - 1]
        total += V @ x
    esperado = total / dmdc.STEPS * ventana.desv + ventana.media

    assert np.allclose(out[0], esperado)


def test_sin_control_da_la_prediccion_de_dmd():
    ventana = _ventana(meteo=0, control=False)
    h = 6
    factor = dmdc.factorize(dmdc.train_pairs(ventana, h))
    A, B = dmdc.operator(factor, r=4, control="ridge-1e-4")
    V = dmdc.basis(factor, 4)

    dmdc_pred = dmdc.predict_range(ventana, A, B, V, h, 50, 120)
    dmd_pred = dmd.predict_range(ventana, A, V, h, 50, 120)

    assert B is None
    assert np.allclose(dmdc_pred, dmd_pred, equal_nan=True)


def test_hueco_de_meteo_de_5_horas_deja_la_fila_sin_prediccion():
    ventana = _ventana()
    ventana.meteo = ventana.meteo.copy()
    ventana.meteo[25:30, 0] = np.nan
    A, B, V = _sistema_rollout(dmdc.state_dim(ventana, 6))

    pred = dmdc.predict_range(ventana, A, B, V, h=6, ini=24, fin=80)

    # El hueco 25..29 ensucia el estado hasta t = 29 + 23.
    assert np.isnan(pred[25 - 24 : 53 - 24]).all()
    assert np.isfinite(pred[53 - 24 :]).all()


def test_fila_t_de_mp_interpolada_no_predice():
    ventana = _ventana()
    ventana.observado = ventana.observado.copy()
    ventana.observado[40] = False
    A, B, V = _sistema_rollout(dmdc.state_dim(ventana, 6))

    pred = dmdc.predict_range(ventana, A, B, V, h=6, ini=24, fin=80)

    assert np.isnan(pred[40 - 24]).all()
    assert np.isfinite(pred[41 - 24]).all()
