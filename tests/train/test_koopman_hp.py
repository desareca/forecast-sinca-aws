"""Tests del modelo `koopman_hp` (D58-D60)."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from sinca.train import dmdc, zona_frame

TZ = "America/Santiago"
UMBRAL6 = np.array([50.0, 150.0, 50.0, 150.0, 50.0, 150.0])


def _ventana(n: int = 200, train_fin: int = 140, con_meteo: bool = True):
    """Ventana sintetica `[MP 6 ; meteo 5]` con tramos train y valid."""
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
    if con_meteo:
        met_raw = np.column_stack(
            [5.0 + 2.0 * np.cos(2 * np.pi * horas / 24.0 + j) for j in range(5)]
        )
        meteo = (met_raw - met_raw[: train_fin + 1].mean(axis=0)) / met_raw[
            : train_fin + 1
        ].std(axis=0)
        meteo_observado = np.ones(meteo.shape, dtype=bool)
    else:
        meteo, meteo_observado = None, None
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
        meteo_observado=meteo_observado,
        c=None,
    )


def test_koopman_hp_no_importa_torch():
    codigo = (
        "import sys, sinca.train.koopman_hp; "
        "assert 'torch' not in sys.modules, "
        "sorted(m for m in sys.modules if 'torch' in m)"
    )
    subprocess.run([sys.executable, "-c", codigo], check=True)


def test_constantes():
    from sinca.train import koopman_hp

    assert koopman_hp.CORTES == (15, 30, 45, 60)
    assert koopman_hp.FACTORES_W_LIN == (1, 5, 20)
    assert koopman_hp.PARAMS_R == ("sigmoide", "exp")
    assert koopman_hp.E0_HP == 30
    assert koopman_hp.K_PASOS == (1, 4, 8, 12, 16, 20, 24)
    assert koopman_hp.VENTANAS_PRUEBA_HP == (
        "2023-07",
        "2024-01",
        "2024-10",
        "2025-04",
    )


def test_seis_combos():
    from sinca.train import koopman_hp

    combos = {
        (combo["w_lin_factor"], combo["param_r"]) for combo in koopman_hp.COMBOS_HP
    }
    assert len(koopman_hp.COMBOS_HP) == 6
    assert len(combos) == 6
    assert combos == {
        (factor, param_r)
        for factor in koopman_hp.FACTORES_W_LIN
        for param_r in koopman_hp.PARAMS_R
    }


def test_model_pendiente():
    from sinca.train import koopman_hp

    with pytest.raises(NotImplementedError):
        koopman_hp.model(None, {})


# --- Perdida de prediccion ponderada (design 5) -------------------------------
def test_pesos_pred_escenario_de_pico():
    import numpy as np

    from sinca.train import koopman_hp

    real = np.array([[[150.0]], [[10.0]]])
    pesos = koopman_hp.pesos_pred(real, np.array([50.0]))
    assert pesos.shape == (2, 1, 1)
    assert pesos[0, 0, 0] == pytest.approx(101.0)
    assert pesos[1, 0, 0] == pytest.approx(1.0)


def test_perdida_pred_el_pico_pesa_101_veces():
    import numpy as np

    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    real = np.array([[[150.0]], [[10.0]]])
    pred = np.array([[[151.0]], [[10.0]]])
    pesos = koopman_hp.pesos_pred(real, np.array([50.0]))
    valor = koopman_hp.perdida_pred(
        torch.tensor(pred, dtype=torch.float32),
        torch.tensor(real, dtype=torch.float32),
        pesos,
        np.ones(2),
    )
    # El error de la hora de pico (w = 101) es el unico: 101 / 102.
    assert float(valor) == pytest.approx(101.0 / 102.0)


def test_perdida_pred_divisor_es_la_suma_de_pesos():
    import numpy as np

    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    real = np.array([[[150.0]], [[10.0]]])
    pred = real + 1.0
    pesos = koopman_hp.pesos_pred(real, np.array([50.0]))
    valor = koopman_hp.perdida_pred(
        torch.tensor(pred, dtype=torch.float32),
        torch.tensor(real, dtype=torch.float32),
        pesos,
        np.ones(2),
    )
    assert float(valor) == pytest.approx((101.0 * 1.0 + 1.0 * 1.0) / 102.0)
    solo_pico = koopman_hp.perdida_pred(
        torch.tensor(pred, dtype=torch.float32),
        torch.tensor(real, dtype=torch.float32),
        pesos,
        np.array([1.0, 0.0]),
    )
    assert float(solo_pico) == pytest.approx(1.0)


def test_perdida_pred_con_pesos_uno_igual_a_koopman():
    import numpy as np

    torch = pytest.importorskip("torch")
    from sinca.train import koopman, koopman_hp

    rng = np.random.default_rng(0)
    pred = torch.tensor(rng.normal(size=(4, 3, 6)), dtype=torch.float32)
    objetivo = torch.tensor(rng.normal(size=(4, 3, 6)), dtype=torch.float32)
    mascara = np.array([1.0, 1.0, 0.0, 1.0])
    pesos = koopman_hp.pesos_pred(np.zeros((4, 3, 6)), np.full(6, 1e9))
    nuevo = koopman_hp.perdida_pred(pred, objetivo, pesos, mascara)
    viejo = koopman.perdida_pred(pred, objetivo, torch.tensor(mascara))
    assert float(nuevo) == pytest.approx(float(viejo))


# --- Linealidad (design 5) ----------------------------------------------------
def test_perdida_lin_igual_a_koopman():
    import numpy as np

    torch = pytest.importorskip("torch")
    from sinca.train import koopman, koopman_hp

    rng = np.random.default_rng(1)
    zhat = torch.tensor(rng.normal(size=(5, 4, 8)), dtype=torch.float32)
    objetivo = torch.tensor(rng.normal(size=(5, 4, 8)), dtype=torch.float32)
    mascara = np.array([1.0, 0.0, 1.0, 1.0, 1.0])
    _num, _den, lin = koopman_hp.perdida_lin(zhat, objetivo, mascara)
    viejo = koopman.perdida_lin(zhat, objetivo, torch.tensor(mascara))
    assert float(lin) == pytest.approx(float(viejo))


def test_perdida_lin_cero_con_dinamica_exacta():
    import numpy as np

    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    objetivo = torch.tensor(
        np.random.default_rng(2).normal(size=(3, 2, 4)), dtype=torch.float32
    )
    num, den, lin = koopman_hp.perdida_lin(
        objetivo.clone(), objetivo, np.ones(3)
    )
    assert float(num) == pytest.approx(0.0)
    assert float(den) > 0
    assert float(lin) == pytest.approx(0.0)


def test_perdida_lin_valores_a_mano():
    import numpy as np

    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    zhat = torch.tensor([[[0.0, 0.0]], [[0.0, 0.0]]], dtype=torch.float32)
    objetivo = torch.tensor([[[1.0, 0.0]], [[0.0, 2.0]]], dtype=torch.float32)
    num, den, lin = koopman_hp.perdida_lin(zhat, objetivo, np.ones(2))
    # num = media de (1, 4) = 2,5; den = media de (1, 4) = 2,5.
    assert float(num) == pytest.approx(2.5)
    assert float(den) == pytest.approx(2.5)
    assert float(lin) == pytest.approx(1.0)


def test_perdida_lin_gradiente_por_las_dos_vias():
    import numpy as np

    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    rng = np.random.default_rng(3)
    zhat = torch.tensor(
        rng.normal(size=(3, 2, 4)), dtype=torch.float32, requires_grad=True
    )
    objetivo = torch.tensor(
        rng.normal(size=(3, 2, 4)), dtype=torch.float32, requires_grad=True
    )
    num, den, lin = koopman_hp.perdida_lin(zhat, objetivo, np.ones(3))
    lin.backward(retain_graph=True)
    assert zhat.grad is not None and float(zhat.grad.abs().sum()) > 0
    g_obj = objetivo.grad
    assert g_obj is not None and float(g_obj.abs().sum()) > 0
    # El numerador llega al objetivo y el denominador tambien.
    g_num = torch.autograd.grad(num, objetivo, retain_graph=True)[0]
    g_den = torch.autograd.grad(den, objetivo)[0]
    assert float(g_num.abs().sum()) > 0
    assert float(g_den.abs().sum()) > 0


# --- Red y estado aumentado (design 2) ----------------------------------------
def _config(decoder: str = "mlp", aumentado: bool = False) -> dict:
    return {"h": 12, "m": 2, "decoder": decoder, "aumentado": aumentado}


@pytest.mark.parametrize("aumentado", [False, True])
@pytest.mark.parametrize("decoder", ["mlp", "lineal"])
def test_net_hp_formas(decoder, aumentado):
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    v = _ventana()
    pares = dmdc.train_pairs(v, 12, m=2)
    V = koopman_hp.v_proyeccion(pares) if aumentado else None
    red = koopman_hp.build_net_hp(decoder, 12, 2, aumentado=aumentado, V=V)
    x = torch.tensor(np.asarray(pares.x0[:5], dtype=float), dtype=torch.float32)
    z = red.encode(x)
    assert tuple(z.shape) == (5, koopman_hp.D_HP)
    assert tuple(red.decode(z).shape) == (5, 6 * 12)
    if aumentado:
        assert torch.allclose(z[:, : koopman_hp.D_V], x @ red.V)
    else:
        assert not hasattr(red, "V")
    assert float(torch.linalg.norm(z.detach())) > 0


def test_net_hp_decoder_lineal_sin_bias():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    red = koopman_hp.build_net_hp("lineal", 12, 2)
    assert red.dec.bias is None
    assert tuple(red.dec.weight.shape) == (6 * 12, koopman_hp.D_HP)


def test_net_hp_v_fuera_de_los_parametros():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    v = _ventana()
    pares = dmdc.train_pairs(v, 12, m=2)
    V = koopman_hp.v_proyeccion(pares)
    red = koopman_hp.build_net_hp("mlp", 12, 2, aumentado=True, V=V)
    assert not any("V" in nombre for nombre, _ in red.named_parameters())
    assert "V" in dict(red.named_buffers())
    x = torch.tensor(np.asarray(pares.x0[:7], dtype=float), dtype=torch.float32)
    antes = red.encode(x)[:, : koopman_hp.D_V].clone()
    opt = torch.optim.Adam(red.parameters(), lr=1e-3)
    opt.zero_grad()
    red.decode(red.encode(x)).sum().backward()
    opt.step()
    assert torch.allclose(red.encode(x)[:, : koopman_hp.D_V], antes)
    assert torch.allclose(red.encode(x)[:, : koopman_hp.D_V], x @ red.V)


# --- V_r por SVD (design 2) ----------------------------------------------------
def test_v_proyeccion_columnas_ortonormales():
    pytest.importorskip("numpy")
    from sinca.train import koopman_hp

    pares = dmdc.train_pairs(_ventana(), 12, m=2)
    V = koopman_hp.v_proyeccion(pares)
    assert V.shape == (pares.x0.shape[1], koopman_hp.D_V)
    assert np.allclose(V.T @ V, np.eye(koopman_hp.D_V), atol=1e-8)


def test_v_proyeccion_reproduce_la_svd_a_mano():
    from sinca.train import koopman_hp

    pares = dmdc.train_pairs(_ventana(), 12, m=2)
    V = koopman_hp.v_proyeccion(pares)
    u, _s, _vt = np.linalg.svd(np.asarray(pares.x0, dtype=float).T, full_matrices=False)
    assert np.allclose(V, u[:, : koopman_hp.D_V], atol=1e-10)


def test_v_proyeccion_falla_con_rango_menor():
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    pares = dmdc.train_pairs(_ventana(n=40, train_fin=20), 6, m=2)
    assert len(pares) < koopman_hp.D_V
    with pytest.raises(ValueError):
        koopman_hp.v_proyeccion(pares)


def test_v_proyeccion_se_cachea_por_ventana():
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    pares = dmdc.train_pairs(_ventana(), 12, m=2)
    V = koopman_hp.v_proyeccion(pares)
    assert koopman_hp.v_proyeccion(pares) is V


# --- Dinamica `P M P^-1` (design 3) -------------------------------------------
def _bloque(r: float, theta: float) -> np.ndarray:
    cos, sin = np.cos(theta), np.sin(theta)
    return np.array([[r * cos, -r * sin], [r * sin, r * cos]])


def _dinamica(param_r: str = "sigmoide", con_aumentado: bool = False, d: int = 4):
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    return koopman_hp.DinamicaHP(d, param_r=param_r, con_aumentado=con_aumentado)


def test_dinamica_hp_a_inicial_igual_a_ridge():
    pytest.importorskip("torch")
    from sinca.train import koopman, koopman_hp

    A = np.zeros((4, 4))
    A[:2, :2] = _bloque(0.8, 0.5)
    A[2, 2] = 0.5
    A[3, 3] = 0.3
    inicio = koopman.iniciar_modal(A)
    din = koopman_hp.DinamicaHP(
        4,
        n2=inicio["n2"],
        n1=inicio["n1"],
        P_init=inicio["P"],
        r_init=inicio["r"],
        theta_init=inicio["theta"],
    )
    assert np.allclose(din.matriz().detach().numpy(), A, atol=1e-8)


@pytest.mark.parametrize("param_r", ["sigmoide", "exp"])
def test_dinamica_hp_modulo_menor_que_1(param_r):
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    din = _dinamica(param_r)
    valor = torch.tensor([30.0, -30.0])
    with torch.no_grad():
        if din.p is not None:
            din.p.copy_(valor)
        else:
            din.s.copy_(valor)
    assert din.lambda_max() < 1.0
    valores = np.linalg.eigvals(din.matriz().detach().numpy())
    assert float(np.abs(valores).max()) < 1.0


def test_dinamica_hp_cota_de_s():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    din = _dinamica("exp")
    with torch.no_grad():
        din.s.copy_(torch.tensor([5.0, 5.0]))
    r = din.r().detach().numpy()
    assert np.allclose(r, koopman_hp.R_MIN_HP)
    assert (r > 0).all()


def test_dinamica_hp_r_a_mano():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    sig = _dinamica("sigmoide")
    with torch.no_grad():
        sig.p.copy_(torch.tensor([0.0, 0.0]))
    assert np.allclose(sig.r().detach().numpy(), 0.5)

    exp = _dinamica("exp")
    with torch.no_grad():
        exp.s.copy_(torch.tensor([float(np.log(0.5)), float(np.log(0.5))]))
    assert np.allclose(exp.r().detach().numpy(), 0.5)


def test_dinamica_hp_gradiente_de_p_solo_con_aumentado():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    P = np.eye(4) + np.random.default_rng(0).standard_normal((4, 4)) * 0.1
    din = koopman_hp.DinamicaHP(
        4, con_aumentado=True, P_init=P, r_init=np.full(2, 0.9)
    )
    z = torch.randn(3, 4)
    (din.matriz() @ z.double().T).sum().backward()
    assert din.P.grad is not None
    assert float(din.P.grad.abs().sum()) > 0


def test_dinamica_hp_p_fija_sin_aumentado():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    P = np.eye(4) + np.random.default_rng(1).standard_normal((4, 4)) * 0.1
    din = koopman_hp.DinamicaHP(4, P_init=P)
    assert not isinstance(din.P, torch.nn.Parameter)
    assert not din.P.requires_grad
    assert all(param is not din.P for param in din.parametros())
    opt = torch.optim.Adam(din.parametros(), lr=1e-3)
    z = torch.randn(3, 4)
    (din.matriz() @ z.double().T).sum().backward()
    opt.step()
    assert np.allclose(din.P.detach().numpy(), P)


def test_dinamica_hp_p_y_p_inversa_en_float64():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    din = _dinamica(con_aumentado=False)
    assert din.P.dtype == torch.float64
    assert din.inversa().dtype == torch.float64
    assert din.matriz().dtype == torch.float64
    assert np.isfinite(din.cond_P())


# --- Precalentado (design 4) ---------------------------------------------------
def test_calentar_hp_baja_lrec_y_crece_la_curva():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    v = _ventana()
    pares = dmdc.train_pairs(v, 12, m=2)
    _red, curva = koopman_hp.calentar_hp(pares, v, _config(), seed=0, epocas=3)
    assert [punto["epoca"] for punto in curva] == [1, 2, 3]
    assert curva[-1]["rec"] < curva[0]["rec"]


def test_calentar_hp_no_cambia_la_parte_fija():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    v = _ventana()
    pares = dmdc.train_pairs(v, 12, m=2)
    red, _curva = koopman_hp.calentar_hp(
        pares, v, _config(aumentado=True), seed=0, epocas=2
    )
    x = torch.tensor(np.asarray(pares.x0[:6], dtype=float), dtype=torch.float32)
    assert torch.allclose(red.encode(x)[:, : koopman_hp.D_V], x @ red.V, atol=1e-6)
    assert np.allclose(red.V.numpy(), koopman_hp.v_proyeccion(pares))


def test_iniciar_hp_reproduce_la_dinamica_del_ridge():
    import torch

    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    class _Red:
        def encode(self, x):
            return x

    rng = np.random.default_rng(0)
    # `A` con autovalores 0,8 +- 0,3i (modulo 0,854): el ridge la recupera.
    a_verdadera = np.array([[0.8, -0.3], [0.3, 0.8]])
    x0 = rng.normal(size=(200, 2))
    pares = dmdc.Pares(
        x0=x0,
        c=np.zeros((200, 6)),
        x1=x0 @ a_verdadera.T,
        w=np.ones(200),
        pos=np.arange(1, 201),
    )
    config = {"h": 1, "m": 2, "d": 2}
    pre = koopman_hp.iniciar_hp(_Red(), pares, config)
    assert np.allclose(pre["A_r"], a_verdadera, atol=1e-3)
    assert np.allclose(
        pre["dinamica"].matriz().detach().numpy(), a_verdadera, atol=1e-3
    )
    assert pre["pre"]["red"] is pre["red"] and pre["pre"]["A"] is pre["A_r"]


def test_iniciar_hp_no_toca_la_red():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    v = _ventana()
    config = _config()
    pares = dmdc.train_pairs(v, 12, m=2)
    red, _curva = koopman_hp.calentar_hp(pares, v, config, seed=0, epocas=2)
    x = torch.tensor(np.asarray(pares.x0, dtype=float), dtype=torch.float32)
    with torch.no_grad():
        antes = red.encode(x).numpy().astype(float)
    pre = koopman_hp.iniciar_hp(red, pares, config)
    with torch.no_grad():
        despues = red.encode(x).numpy().astype(float)
    assert np.allclose(antes, despues)
    assert pre["pre"]["A"] is pre["A_r"]
    assert pre["pre"]["red"] is red


class _NetFalso:
    """Red de juguete: latente = primeras 2 series; `decode` rellena con 0."""

    def encode(self, x):
        return x[:, :2]

    def decode(self, z):
        import torch

        return torch.cat([z, torch.zeros(len(z), 4)], dim=1)


def test_medir_w_lin_hp_valores_a_mano():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    v = _ventana(con_meteo=False)
    config = {"h": 1, "m": 2, "d": 2}
    pares = dmdc.train_pairs(v, 1, m=2)
    # Con A = 0 el rollout da 0 y `L_lin` = 1; `L_rec` promedia las 6 series.
    esperado = float(np.mean(np.asarray(pares.x0)[:, 2:6] ** 2)) * 4.0 / 6.0
    w = koopman_hp.medir_w_lin_hp(
        _NetFalso(), np.zeros((2, 2)), None, pares, v, config
    )
    assert w == pytest.approx(esperado, rel=1e-5)
