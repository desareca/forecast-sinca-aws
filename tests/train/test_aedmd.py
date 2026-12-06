"""Tests del AE con dinamica latente (`sinca.train.aedmd`, design 2 a 5, D47)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.train import aedmd, dmdc, zona_frame

TZ = "America/Santiago"
UMBRAL6 = np.array([50.0, 150.0, 50.0, 150.0, 50.0, 150.0])


def _ventana(n: int = 200, train_fin: int = 140) -> zona_frame.Ventana:
    """Ventana sintetica `[MP 6 ; meteo 5 ; calendario 6]`, con tramo train."""
    index = pd.date_range(pd.Timestamp("2025-01-01", tz=TZ), periods=n, freq="h")
    horas = np.arange(n, dtype=float)
    rng = np.random.default_rng(0)
    raw = np.column_stack(
        [10.0 + 3.0 * np.sin(2 * np.pi * horas / 24.0 + i) + i for i in range(6)]
    )
    raw = raw + 0.1 * rng.standard_normal(raw.shape)
    media = raw[: train_fin + 1].mean(axis=0)
    desv = raw[: train_fin + 1].std(axis=0)
    z = (raw - media) / desv
    met_raw = np.column_stack(
        [5.0 + 2.0 * np.cos(2 * np.pi * horas / 24.0 + j) for j in range(5)]
    )
    meteo = (met_raw - met_raw[: train_fin + 1].mean(axis=0)) / met_raw[
        : train_fin + 1
    ].std(axis=0)
    control_raw = np.column_stack(
        [np.sin(2 * np.pi * np.arange(n + 23) / 24.0 + j) for j in range(6)]
    )
    c = (control_raw - control_raw[: train_fin + 1].mean(axis=0)) / control_raw[
        : train_fin + 1
    ].std(axis=0)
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
        meteo=meteo,
        meteo_observado=np.ones(meteo.shape, dtype=bool),
        c=c,
    )


# --- Redes y reordenamiento (3.1) -------------------------------------------------
@pytest.mark.parametrize("encoder", aedmd.ENCODERS)
@pytest.mark.parametrize("m", [24, 48])
def test_formas_del_encoder_y_decoder(encoder, m):
    torch = pytest.importorskip("torch")
    h, d = 144, 8
    net = aedmd.build_net(encoder, h=h, m=m, d=d)
    x = torch.zeros(3, 6 * h + 5 * m)
    z = net.encode(x)
    assert z.shape == (3, d)
    assert net.decode(z).shape == (3, 6 * h)


def test_entradas_984_y_1104():
    assert 6 * 144 + 5 * 24 == 984
    assert 6 * 144 + 5 * 48 == 1104


def test_reordenamiento_respeta_mp_y_meteo():
    v = _ventana()
    h, m = 12, 4
    ini, fin = h - 1, 50
    x = dmdc.states_in(v, h, ini, fin, m)
    mp, met = aedmd._canales(x, h, m)
    assert mp.shape == (len(x), 6, h)
    assert met.shape == (len(x), 5, m)
    for i in range(len(x)):
        t = ini + i
        for lag in range(h):
            for s in range(6):
                assert mp[i, s, lag] == pytest.approx(v.z[t - lag, s])
        for lag in range(m):
            for s in range(5):
                assert met[i, s, lag] == pytest.approx(v.meteo[t - lag, s])


def test_reordenamiento_no_pierde_ni_repite_valores():
    x = np.arange(3 * (6 * 4 + 5 * 2), dtype=float).reshape(3, -1)
    mp, met = aedmd._canales(x, 4, 2)
    juntos = np.concatenate([mp.reshape(3, -1), met.reshape(3, -1)], axis=1)
    assert sorted(juntos.ravel()) == sorted(x.ravel())


# --- Dinamica latente (3.2) --------------------------------------------------------
def test_ridge_recupera_a_y_b_sin_ruido():
    rng = np.random.default_rng(1)
    z0 = rng.standard_normal((300, 4))
    c = rng.standard_normal((300, 2))
    a_true = 0.5 * rng.standard_normal((4, 4))
    b_true = rng.standard_normal((4, 2))
    z1 = z0 @ a_true.T + c @ b_true.T
    a, b = aedmd.ridge_latente(z0, c, z1, epsilon=1e-10)
    assert np.allclose(a, a_true, atol=1e-6)
    assert np.allclose(b, b_true, atol=1e-6)


def test_ridge_sin_calendario_no_tiene_b():
    rng = np.random.default_rng(2)
    z0 = rng.standard_normal((100, 3))
    a_true = 0.4 * rng.standard_normal((3, 3))
    z1 = z0 @ a_true.T
    a, b = aedmd.ridge_latente(z0, None, z1, epsilon=1e-10)
    assert b is None
    assert np.allclose(a, a_true, atol=1e-6)


def test_rollout_sin_control_es_potencia_de_a():
    rng = np.random.default_rng(3)
    z0 = rng.standard_normal((5, 3))
    a = 0.5 * rng.standard_normal((3, 3))
    out = aedmd.rollout_latente(z0, a, None, None, 4)
    assert out.shape == (5, 4, 3)
    for k in range(1, 5):
        esperado = z0 @ np.linalg.matrix_power(a, k).T
        assert np.allclose(out[:, k - 1], esperado)


def test_rollout_con_control_suma_b_c():
    rng = np.random.default_rng(4)
    z0 = rng.standard_normal((5, 3))
    a = 0.5 * rng.standard_normal((3, 3))
    b = rng.standard_normal((3, 2))
    c = rng.standard_normal((5, 4, 2))
    out = aedmd.rollout_latente(z0, a, b, c, 4)
    z = z0.copy()
    for k in range(4):
        z = z @ a.T + c[:, k] @ b.T
        assert np.allclose(out[:, k], z)


# --- Entrenamiento (3.3) -------------------------------------------------------------
CONFIG = {"encoder": "mlp", "h": 12, "m": 4, "d": 4, "ridge": 1e-3}


def _pares(v, h=12, m=4):
    return dmdc.train_pairs(v, h, m=m)


def test_pasos_repartidos_hasta_24():
    assert list(aedmd._pasos_entrenamiento(6)) == [4, 8, 12, 16, 20, 24]
    assert list(aedmd._pasos_entrenamiento(24)) == list(range(1, 25))


def test_beta_cero_baja_l_rec_y_no_calcula_l_pred():
    pytest.importorskip("torch")
    v = _ventana()
    _, _, _, hist = aedmd.fit_ae(_pares(v), v, CONFIG, 0.0, 30, 0, 6)
    assert hist[-1]["rec"] < hist[0]["rec"]
    assert all(e["pred"] is None for e in hist)


def test_beta_uno_baja_l_pred():
    pytest.importorskip("torch")
    v = _ventana()
    _, _, _, hist = aedmd.fit_ae(_pares(v), v, CONFIG, 1.0, 40, 0, 6)
    assert hist[-1]["pred"] < hist[0]["pred"]


def test_misma_semilla_mismo_resultado():
    pytest.importorskip("torch")
    v = _ventana()
    a1, b1, h1 = _ajuste(v, seed=7)
    a2, b2, h2 = _ajuste(v, seed=7)
    assert np.allclose(a1, a2, atol=1e-6)
    assert [e["rec"] for e in h1] == pytest.approx([e["rec"] for e in h2], abs=1e-6)


def _ajuste(v, seed):
    _, a, b, hist = aedmd.fit_ae(_pares(v), v, CONFIG, 1.0, 3, seed, 6)
    return a, b, hist


def test_historial_tiene_una_entrada_por_epoca():
    pytest.importorskip("torch")
    v = _ventana()
    _, a, b, hist = aedmd.fit_ae(_pares(v), v, CONFIG, 1.0, 5, 0, 6)
    assert len(hist) == 5
    assert all(set(e) == {"rec", "pred"} for e in hist)
    assert a.shape == (4, 4)
    assert b.shape == (4, 6)
