"""Tests del modelo `koopman` (D55)."""
from __future__ import annotations

import subprocess
import sys

import pytest


def test_koopman_no_importa_torch():
    codigo = (
        "import sys, sinca.train.koopman; "
        "assert 'torch' not in sys.modules, "
        "sorted(m for m in sys.modules if 'torch' in m)"
    )
    subprocess.run([sys.executable, "-c", codigo], check=True)


def test_constantes():
    from sinca.train import koopman

    assert koopman.K_PASOS == (1, 4, 8, 12, 16, 20, 24)
    assert koopman.D_KOOP == (64, 128)
    assert [config["d"] for config in koopman.CONFIGS_KOOP] == [64, 128]
    assert koopman.VENTANAS_PRUEBA == ("2023-07", "2024-01", "2024-10", "2025-04")


# --- Regla de epocas (design 11, D57) -----------------------------------------
CURVA = {
    0: 100.0,
    5: 90.0,
    10: 85.0,
    15: 83.5,
    20: 83.0,
    25: 82.5,
    30: 82.4,
}


def test_regla_epocas_del_escenario():
    from sinca.train import koopman

    assert koopman.regla_epocas(CURVA) == 30
    assert koopman.regla_epocas(sorted(CURVA.items())) == 30


def test_regla_epocas_mejora_justo_en_el_borde():
    from sinca.train import koopman

    # Epoca 10: mejora exactamente 1 %, no cuenta; la 15 si (empeora).
    curva = [(0, 100.0), (5, 95.0), (10, 99.0), (15, 98.8)]
    assert koopman.regla_epocas(curva) == 15


def test_regla_epocas_curva_que_no_se_aplana():
    from sinca.train import koopman

    curva = [(0, 100.0), (5, 81.0), (10, 65.0), (15, 52.0), (20, 41.0)]
    assert koopman.regla_epocas(curva) is None


def test_regla_epocas_ignora_antes_del_minimo():
    from sinca.train import koopman

    # La epoca 5 se aplana, pero no cuenta antes de `minimo`.
    curva = [(0, 100.0), (5, 99.5), (10, 98.0)]
    assert koopman.regla_epocas(curva) is None


# --- Redes (design 2) ---------------------------------------------------------
@pytest.mark.parametrize("encoder", ["mlp", "gru"])
@pytest.mark.parametrize("d", [64, 128])
def test_formas_del_encoder_y_decoder(encoder, d):
    torch = pytest.importorskip("torch")
    from sinca.train import koopman

    net = koopman.build_net_koopman(encoder, h=144, m=24, d=d)
    x = torch.zeros(3, 984)
    z = net.encode(x)
    assert z.shape == (3, d)
    assert net.decode(z).shape == (3, 864)


def test_gru_lee_la_hora_t_al_final():
    torch = pytest.importorskip("torch")
    from sinca.train import aedmd, koopman

    torch.manual_seed(0)
    h, m, d = 6, 2, 4
    net = koopman.build_net_koopman("gru", h, m, d)
    x = torch.randn(2, 6 * h + 5 * m)
    mp, met = aedmd._canales(x, h, m)
    # El estado trae `t` en el indice 0; la secuencia va de la hora mas vieja a `t`.
    mp_lag = mp.transpose(1, 2)  # (n, h, 6), indice 0 = t
    secuencia = torch.stack([mp_lag[:, i] for i in range(h - 1, -1, -1)], dim=1)
    salida, _ = net.gru(net.mp_hora(secuencia))
    esperado = net.enc(
        torch.cat([salida[:, -1], net.met(met.reshape(len(x), -1))], dim=1)
    )
    assert torch.allclose(net.encode(x), esperado, atol=1e-6)


def test_meteo_no_entra_al_decoder():
    pytest.importorskip("torch")
    from sinca.train import koopman

    for encoder in ("mlp", "gru"):
        net = koopman.build_net_koopman(encoder, h=12, m=4, d=8)
        assert net.dec[0].in_features == 8
        assert net.dec[-1].out_features == 6 * 12


# --- Dinamica modal y libre (design 3) ----------------------------------------
def test_modal_modulo_menor_que_1():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman

    din = koopman.DinamicaModal(8)
    with torch.no_grad():
        din.p.copy_(torch.tensor([30.0, -30.0, 5.0, -5.0]))
        din.theta.copy_(torch.linspace(-3.0, 3.0, 4))
    assert din.lambda_max() < 1.0


def test_modal_gradiente_a_p_y_theta():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman

    din = koopman.DinamicaModal(6)
    with torch.no_grad():
        din.p.copy_(torch.randn(3))
        din.theta.copy_(torch.linspace(-1.0, 1.5, 3))
    z = torch.randn(4, 6)
    din.rollout(z, None, 1).pow(2).sum().backward()
    assert din.p.grad is not None and din.p.grad.abs().sum() > 0
    assert din.theta.grad is not None and din.theta.grad.abs().sum() > 0


def test_sin_calendario_no_hay_b():
    pytest.importorskip("torch")
    from sinca.train import koopman

    assert koopman.DinamicaModal(8).B is None
    assert koopman.DinamicaLibre(8).B is None


def test_calendario_crea_b():
    pytest.importorskip("torch")
    from sinca.features.build import CALENDARIO_COLS
    from sinca.train import koopman

    din = koopman.DinamicaModal(8, con_calendario=True)
    assert din.B is not None and din.B.shape == (8, len(CALENDARIO_COLS))


def test_rollout_igual_a_la_potencia():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman

    A = torch.diag(torch.tensor([0.5, 0.8, -0.3, 0.1]))
    din = koopman.DinamicaLibre(4, A_init=A)
    z = torch.randn(5, 4)
    out = din.rollout(z, None, 3)
    esperado = z @ torch.linalg.matrix_power(din.A, 3).T
    assert torch.allclose(out[:, -1], esperado, atol=1e-6)
