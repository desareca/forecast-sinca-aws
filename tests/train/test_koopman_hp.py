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
