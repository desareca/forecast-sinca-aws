"""Tests del modelo `koopman_hp` (D58-D60)."""
from __future__ import annotations

import subprocess
import sys

import pytest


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
