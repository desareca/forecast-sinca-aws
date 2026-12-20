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


def _ventana_ar(n: int = 200, train_fin: int = 140):
    """Ventana sintetica AR(1) estable (0,5), con la meteo de `_ventana`."""
    import dataclasses

    base = _ventana(n=n, train_fin=train_fin)
    rng = np.random.default_rng(1)
    raw = np.zeros((n, 6))
    for s in range(6):
        for t in range(1, n):
            raw[t, s] = 0.5 * raw[t - 1, s] + rng.standard_normal()
    media = raw[: train_fin + 1].mean(axis=0)
    desv = raw[: train_fin + 1].std(axis=0)
    z = (raw - media) / desv
    return dataclasses.replace(
        base, raw=raw, media=media, desv=desv, z=z, target=0.9 * raw + 1.0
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


def test_combos_producto_y_defaults():
    from sinca.train import koopman_hp

    assert koopman_hp.FACTORES_W_LIN == (1, 5, 20)
    assert koopman_hp.PARAMS_R == ("sigmoide", "exp")
    assert koopman_hp.COMBOS_HP == koopman_hp.combos()
    assert koopman_hp.combos([0.2, 5], ["sigmoide"]) == [
        {"w_lin_factor": 0.2, "param_r": "sigmoide"},
        {"w_lin_factor": 5, "param_r": "sigmoide"},
    ]
    assert koopman_hp.combos([1, 5], ["sigmoide", "exp"]) == [
        {"w_lin_factor": 1, "param_r": "sigmoide"},
        {"w_lin_factor": 1, "param_r": "exp"},
        {"w_lin_factor": 5, "param_r": "sigmoide"},
        {"w_lin_factor": 5, "param_r": "exp"},
    ]


def test_combo_id_entero_y_decimal():
    from sinca.train import koopman_hp

    assert koopman_hp.combo_id({"w_lin_factor": 1, "param_r": "sigmoide"}) == "x1_sigmoide"
    assert koopman_hp.combo_id({"w_lin_factor": 5.0, "param_r": "exp"}) == "x5_exp"
    assert koopman_hp.combo_id({"w_lin_factor": 0.2, "param_r": "sigmoide"}) == "x0.2_sigmoide"


def test_config_hp_pasa_ponderar():
    from sinca.train import koopman_hp

    assert koopman_hp._config_hp({"h": 6, "m": 2})["ponderar"] is True
    assert koopman_hp._config_hp({"h": 6, "m": 2, "ponderar": False})["ponderar"] is False


def test_config_hp_pasa_params_nuevos():
    from sinca.train import koopman_hp

    base = koopman_hp._config_hp({"h": 6, "m": 2})
    assert base["dinamica"] == "modal"
    assert base["capas"] == [512, 256]
    assert base["dropout"] == 0.0
    assert base["weight_decay"] == 0.0
    assert base["cortes"] == list(koopman_hp.CORTES)
    config = koopman_hp._config_hp(
        {
            "h": 6,
            "m": 2,
            "dinamica": "ridge_epoca",
            "capas": [128, 64],
            "d": 64,
            "dropout": 0.1,
            "weight_decay": 0.1,
            "cortes": [5, 10, 15, 30],
        }
    )
    assert config["dinamica"] == "ridge_epoca"
    assert config["capas"] == [128, 64]
    assert config["d"] == 64
    assert config["dropout"] == 0.1
    assert config["weight_decay"] == 0.1
    assert config["cortes"] == [5, 10, 15, 30]


def test_config_hp_pasa_l_lin_y_redes_busqueda():
    from sinca.train import koopman_hp

    base = koopman_hp._config_hp({"h": 6, "m": 2})
    assert base["l_lin"] == "z2"
    assert base["redes_busqueda"] is None
    redes = {"ventanas": ["2023-07", "test"], "semillas": [0]}
    config = koopman_hp._config_hp(
        {"h": 6, "m": 2, "l_lin": "centrada", "redes_busqueda": redes}
    )
    assert config["l_lin"] == "centrada"
    assert config["redes_busqueda"] == redes


def test_model_con_prueba_sin_epochs_especificas():
    from sinca.train import koopman_hp

    # La prueba corta usa las constantes del modulo (epocas y cortes).
    assert koopman_hp.EPOCAS_PRUEBA_HP == 60
    assert [c["w_lin_factor"] for c in koopman_hp.COMBOS_PRUEBA_HP] == [1, 20]
    assert [c["param_r"] for c in koopman_hp.COMBOS_PRUEBA_HP] == ["sigmoide", "exp"]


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


def test_perdida_pred_sin_ponderar_es_media_de_e2():
    import numpy as np

    torch = pytest.importorskip("torch")
    from sinca.train import koopman, koopman_hp

    rng = np.random.default_rng(4)
    pred = torch.tensor(rng.normal(size=(4, 3, 6)), dtype=torch.float32)
    objetivo = torch.tensor(rng.normal(size=(4, 3, 6)), dtype=torch.float32)
    mascara = np.array([1.0, 1.0, 0.0, 1.0])
    pesos = np.full((4, 3, 6), 101.0)
    sin_pesos = koopman_hp.perdida_pred(
        pred, objetivo, pesos, mascara, ponderar=False
    )
    viejo = koopman.perdida_pred(pred, objetivo, torch.tensor(mascara))
    assert float(sin_pesos) == pytest.approx(float(viejo))
    err = (pred - objetivo) ** 2
    esperado = (err * torch.tensor(mascara)[:, None, None]).sum() / (
        mascara.sum() * err.shape[1] * err.shape[2]
    )
    assert float(sin_pesos) == pytest.approx(float(esperado))


def test_perdida_pred_sin_ponderar_valores_a_mano():
    import numpy as np

    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    real = np.array([[[150.0]], [[10.0]]])
    pred = np.array([[[151.0]], [[12.0]]])
    pesos = koopman_hp.pesos_pred(real, np.array([50.0]))
    valor = koopman_hp.perdida_pred(
        torch.tensor(pred, dtype=torch.float32),
        torch.tensor(real, dtype=torch.float32),
        pesos,
        np.ones(2),
        ponderar=False,
    )
    assert float(valor) == pytest.approx((1.0 + 4.0) / 2.0)


def test_tensores_fit_sin_ponderar_pesos_igual_a_mascara():
    import numpy as np

    from sinca.train import dmdc, koopman_hp

    v = _ventana()
    pares = dmdc.train_pairs(v, 1, m=2)
    datos = koopman_hp._tensores_fit(
        pares, v, {"h": 1, "m": 2, "ponderar": False}
    )
    mascara = datos["mascara"]
    pesos = datos["pesos"]
    assert pesos.shape == (len(mascara), len(koopman_hp.K_PASOS), 6)
    assert np.all(pesos[mascara] == 1.0)
    assert np.all(pesos[~mascara] == 0.0)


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


# --- Perdida `L_lin` centrada (D63, design 2) ---------------------------------
def test_perdida_lin_centrada_prediccion_exacta_es_cero():
    import numpy as np

    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    rng = np.random.default_rng(4)
    z8 = torch.tensor(rng.normal(size=(6, 8, 5)), dtype=torch.float64)
    num, den, eps, lin = koopman_hp.perdida_lin_centrada(
        z8[:, 1:].clone(), z8, np.ones(6)
    )
    assert float(num) == pytest.approx(0.0, abs=1e-12)
    assert float(den) > 0
    assert float(eps) >= 0
    assert float(lin) == pytest.approx(0.0, abs=1e-12)


def test_perdida_lin_centrada_escala_y_desplazamiento():
    import numpy as np

    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    rng = np.random.default_rng(5)
    z8 = torch.tensor(rng.normal(size=(7, 8, 4)), dtype=torch.float64)
    zhat = torch.tensor(rng.normal(size=(7, 7, 4)), dtype=torch.float64)
    mascara = np.array([1, 0, 1, 1, 0, 1, 1], dtype=float)
    _n, _d, _e, base = koopman_hp.perdida_lin_centrada(zhat, z8, mascara)
    a, b = 2.5, -1.7
    _n2, _d2, _e2, movido = koopman_hp.perdida_lin_centrada(
        a * zhat + b, a * z8 + b, mascara
    )
    assert float(movido) == pytest.approx(float(base), rel=1e-6)


def test_perdida_lin_centrada_ruido_puro_aprox_ocho_septimos():
    import numpy as np

    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    torch.manual_seed(0)
    z8 = torch.randn(4000, 8, 8, dtype=torch.float64)
    zhat = torch.zeros(4000, 7, 8, dtype=torch.float64)
    _num, _den, _eps, lin = koopman_hp.perdida_lin_centrada(
        zhat, z8, np.ones(4000)
    )
    assert 1.05 < float(lin) < 1.2


def test_perdida_lin_centrada_latente_constante_es_finito():
    import numpy as np

    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    z8 = torch.full((4, 8, 3), 2.0, dtype=torch.float64, requires_grad=True)
    zhat = torch.zeros(4, 7, 3, dtype=torch.float64, requires_grad=True)
    num, den, eps, lin = koopman_hp.perdida_lin_centrada(
        zhat, z8, np.ones(4)
    )
    assert float(den) == pytest.approx(0.0, abs=1e-12)
    assert float(eps) == pytest.approx(0.0, abs=1e-12)
    assert float(num) > 0
    assert torch.isfinite(lin)
    lin.backward()
    assert torch.isfinite(zhat.grad).all()
    assert torch.isfinite(z8.grad).all()
    z88 = torch.full((4, 8, 3), 2.0, dtype=torch.float64)
    _n, _d, _e, exacto = koopman_hp.perdida_lin_centrada(
        z88[:, 1:], z88, np.ones(4)
    )
    assert float(exacto) == pytest.approx(0.0, abs=1e-12)


def test_perdida_lin_centrada_gradientes():
    import numpy as np

    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    rng = np.random.default_rng(6)
    z8 = torch.tensor(
        rng.normal(size=(5, 8, 4)), dtype=torch.float64, requires_grad=True
    )
    zhat = torch.tensor(
        rng.normal(size=(5, 7, 4)), dtype=torch.float64, requires_grad=True
    )
    _num, _den, _eps, lin = koopman_hp.perdida_lin_centrada(
        zhat, z8, np.ones(5)
    )
    lin.backward()
    assert zhat.grad is not None and torch.isfinite(zhat.grad).all()
    assert float(zhat.grad.abs().sum()) > 0
    assert z8.grad is not None and torch.isfinite(z8.grad).all()
    assert float(z8.grad[:, 0].abs().sum()) > 0
    assert float(z8.grad[:, 1:].abs().sum()) > 0


def test_perdida_lin_centrada_valores_a_mano():
    import numpy as np

    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    z8 = torch.tensor(
        [
            [[float(i)] for i in range(8)],
            [[0.0] for _ in range(8)],
        ],
        dtype=torch.float64,
    )
    zhat = torch.tensor(
        [
            [[float(i - 1)] for i in range(1, 8)],
            [[1.0] for _ in range(7)],
        ],
        dtype=torch.float64,
    )
    num, den, eps, lin = koopman_hp.perdida_lin_centrada(
        zhat, z8, np.ones(2)
    )
    assert float(num) == pytest.approx(1.0)
    assert float(den) == pytest.approx(42.0 / 16.0)
    assert float(eps) == pytest.approx(1e-3 * 91.0 / 16.0)
    assert float(lin) == pytest.approx(1.0 / (42.0 / 16.0 + 1e-3 * 91.0 / 16.0))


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


def test_net_hp_defaults_iguales():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    torch.manual_seed(0)
    red = koopman_hp.build_net_hp("mlp", 12, 2)
    nombres = list(red.state_dict())
    assert nombres == [
        "enc.0.weight", "enc.0.bias",
        "enc.2.weight", "enc.2.bias",
        "enc.4.weight", "enc.4.bias",
        "dec.0.weight", "dec.0.bias",
        "dec.2.weight", "dec.2.bias",
        "dec.4.weight", "dec.4.bias",
    ]
    dim = 6 * 12 + 5 * 2
    assert tuple(red.enc[0].weight.shape) == (512, dim)
    assert tuple(red.enc[2].weight.shape) == (256, 512)
    assert tuple(red.enc[4].weight.shape) == (koopman_hp.D_HP, 256)
    assert tuple(red.dec[0].weight.shape) == (256, koopman_hp.D_HP)
    assert tuple(red.dec[2].weight.shape) == (512, 256)
    assert tuple(red.dec[4].weight.shape) == (6 * 12, 512)
    assert not any(isinstance(m, torch.nn.Dropout) for m in red.modules())


def test_net_hp_dropout_solo_en_capas_internas():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    red = koopman_hp.build_net_hp("mlp", 12, 2, dropout=0.5)
    assert isinstance(red.enc[-1], torch.nn.Linear)
    assert isinstance(red.dec[-1], torch.nn.Linear)
    assert sum(isinstance(m, torch.nn.Dropout) for m in red.modules()) == 4
    x = torch.randn(4, 6 * 12 + 5 * 2)
    red.eval()
    assert torch.allclose(red.encode(x), red.encode(x))
    assert torch.allclose(red.decode(red.encode(x)), red.decode(red.encode(x)))
    red.train()
    assert not torch.allclose(red.encode(x), red.encode(x))


def test_net_hp_capas_y_d_cambian_formas():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    red = koopman_hp.build_net_hp("mlp", 12, 2, d=64, capas=[128, 64], dropout=0.1)
    assert red.capas == [128, 64]
    assert red.dropout == 0.1
    assert tuple(red.enc[0].weight.shape) == (128, 6 * 12 + 5 * 2)
    assert tuple(red.enc[-1].weight.shape) == (64, 64)
    assert tuple(red.dec[0].weight.shape) == (64, 64)
    assert tuple(red.dec[-1].weight.shape) == (6 * 12, 128)
    lineal = koopman_hp.build_net_hp("lineal", 12, 2, d=64, capas=[128, 64])
    assert tuple(lineal.enc[-1].weight.shape) == (64, 64)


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


# --- Estabilidad de A (design 4) ------------------------------------------------
def test_estabilizar_autovalor_real_fuera_del_disco():
    from sinca.train import koopman_hp

    A = np.diag([1.05, 0.5, 0.3])
    est = koopman_hp.estabilizar(A)
    assert est["recortes"] == 1
    assert est["rho_ridge"] == pytest.approx(1.05)
    valores = np.linalg.eigvals(est["A"])
    assert float(np.abs(valores).max()) == pytest.approx(0.999)
    assert np.allclose(np.sort(np.abs(valores)), [0.3, 0.5, 0.999])


def test_estabilizar_par_complejo_fuera_del_disco():
    from sinca.train import koopman_hp

    theta = 0.7
    A = _bloque(1.02, theta)
    est = koopman_hp.estabilizar(A)
    assert est["recortes"] == 2
    assert est["rho_ridge"] == pytest.approx(1.02)
    a_est = est["A"]
    assert np.isrealobj(a_est)
    valores = np.linalg.eigvals(a_est)
    modulos = np.abs(valores)
    assert np.allclose(modulos, 0.999)
    angulos = np.sort(np.angle(valores))
    assert np.allclose(angulos, [-theta, theta])


def test_estabilizar_sin_recorte_devuelve_la_misma_matriz():
    from sinca.train import koopman_hp

    A = _bloque(0.8, 0.4)
    est = koopman_hp.estabilizar(A)
    assert est["recortes"] == 0
    assert est["A"] is A
    assert est["rho_ridge"] == pytest.approx(0.8)
    assert np.isfinite(est["cond_V"])


def test_estabilizar_cuenta_recortes_y_rho():
    from sinca.train import koopman_hp

    A = np.zeros((4, 4))
    A[:2, :2] = _bloque(1.02, 0.5)
    A[2, 2] = 1.05
    A[3, 3] = 0.3
    est = koopman_hp.estabilizar(A)
    assert est["recortes"] == 3
    assert est["rho_ridge"] == pytest.approx(1.05)
    assert np.isfinite(est["cond_V"])
    assert float(np.abs(np.linalg.eigvals(est["A"])).max()) <= 0.999 + 1e-12


class _NetIdentidad:
    """Red de juguete cuyo encoder devuelve la entrada."""

    def encode(self, x):
        return x


def _pares_ridge(n: int = 400, d: int = 4, q: int = 2, escala: float = 1.0):
    rng = np.random.default_rng(0)
    theta = 0.3
    cos, sin = np.cos(theta), np.sin(theta)
    A = np.zeros((d, d))
    A[:2, :2] = np.array([[0.8 * cos, -0.8 * sin], [0.8 * sin, 0.8 * cos]]) * escala
    A[2, 2] = 0.5 * escala
    A[3, 3] = 0.3 * escala
    B = (
        np.array(
            [[0.1, -0.2], [0.05, 0.02], [-0.03, 0.04], [0.01, -0.01]]
        )
        * escala
    )
    x0 = rng.normal(size=(n, d))
    c = rng.normal(size=(n, q))
    x1 = x0 @ A.T + c @ B.T
    return A, B, x0, c, x1


def test_dinamica_ridge_recupera_a_y_b_conocidas():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    A, B, x0, c, x1 = _pares_ridge(escala=1e-3)
    din = koopman_hp.DinamicaRidge(x0.shape[1])
    din.actualizar(_NetIdentidad(), x0, x1, c)
    assert din.recortes == 0
    assert np.allclose(din.matriz().numpy(), A, atol=1e-6)
    assert np.allclose(din.B.numpy(), B, atol=1e-6)


def test_dinamica_ridge_a_y_b_sin_gradiente():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    _A, _B, x0, c, x1 = _pares_ridge(escala=1e-3)
    din = koopman_hp.DinamicaRidge(x0.shape[1])
    din.actualizar(_NetIdentidad(), x0, x1, c)
    assert din.parametros() == []
    assert not din.A.requires_grad
    assert not din.matriz().requires_grad
    assert not din.B.requires_grad


def test_dinamica_ridge_modos_da_d_autovalores():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    _A, _B, x0, c, x1 = _pares_ridge()
    din = koopman_hp.DinamicaRidge(x0.shape[1])
    din.actualizar(_NetIdentidad(), x0, x1, c)
    modos = din.modos()
    assert len(modos["r"]) == x0.shape[1]
    assert len(modos["theta"]) == x0.shape[1]
    assert all(0.0 <= r <= 1.0 for r in modos["r"])
    assert din.lambda_max() <= 1.0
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


def test_medir_w_lin_hp_z2_igual_a_koopman():
    pytest.importorskip("torch")
    from sinca.train import koopman, koopman_hp

    v = _ventana(con_meteo=False)
    config = {"h": 1, "m": 2, "d": 2, "l_lin": "z2"}
    pares = dmdc.train_pairs(v, 1, m=2)
    red = _NetFalso()
    A = np.zeros((2, 2))
    hp = koopman_hp.medir_w_lin_hp(red, A, None, pares, v, config)
    base = koopman.medir_w_lin(red, A, None, pares, v, config)
    assert hp == pytest.approx(base, rel=1e-6)


def test_medir_w_lin_hp_centrada_finito_y_positivo():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    v = _ventana(con_meteo=False)
    config = {"h": 1, "m": 2, "d": 2, "l_lin": "centrada", "seed": 0}
    pares = dmdc.train_pairs(v, 1, m=2)
    w = koopman_hp.medir_w_lin_hp(
        _NetFalso(), np.zeros((2, 2)), None, pares, v, config
    )
    assert np.isfinite(w)
    assert w > 0


def test_medir_w_lin_base_mediana_y_archivo(monkeypatch):
    """Relanzamiento (design 8): mediana de 4 ventanas y documento."""
    import dataclasses

    from sinca.train import koopman_hp

    nombres = ("2023-07", "2024-01", "2024-10", "2025-04")
    ventanas = [
        dataclasses.replace(_ventana(con_meteo=False), nombre=nombre)
        for nombre in nombres
    ]
    valores = {"2023-07": 2.0, "2024-01": 10.0, "2024-10": 4.0, "2025-04": 6.0}
    llamadas = []

    def pre(ventana, config, seed):
        llamadas.append((ventana.nombre, int(seed)))
        return {"red": None, "A_r": None, "B_r": None, "pares": None}

    def medir(red, a_r, b_r, pares, ventana, config):
        return valores[ventana.nombre]

    monkeypatch.setattr(koopman_hp, "_precalentado", pre)
    monkeypatch.setattr(koopman_hp, "medir_w_lin_hp", medir)
    valor, doc = koopman_hp.medir_w_lin_base(ventanas, {"h": 6, "m": 2}, 0)

    assert valor == pytest.approx(5.0)
    assert doc == {
        "valor": pytest.approx(5.0),
        "mediana_de": list(nombres),
        "por_ventana": valores,
        "semilla": 0,
    }
    assert llamadas == [(nombre, 0) for nombre in nombres]


def test_w_lin_base_numerico_no_mide(monkeypatch):
    from sinca.train import koopman_hp

    def prohibido(*args, **kwargs):
        raise AssertionError("con w_lin_base numerico no mide")

    monkeypatch.setattr(koopman_hp, "medir_w_lin_base", prohibido)
    valor, doc = koopman_hp._w_lin_base_fija(
        {"w_lin_base": 2.5, "seed": 0}, [], {"h": 6, "m": 2}
    )
    assert valor is None and doc is None


def test_w_lin_de_cada_combo_es_valor_por_factor(monkeypatch):
    """Spec 'Mediana y archivo': el w_lin de cada combo es valor x factor."""
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    koopman_hp.limpiar_cache_pre()
    koopman_hp.limpiar_cache_v()
    v = _ventana()
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "capas": [8, 8],
        "fase": "fija",
        "l_lin": "centrada",
        "calibracion": {"modo": "apartar"},
        "w_lin_base": 5.0,
    }
    capturados = []

    def fit_falso(red, dinamica, pares, ventana, cfg, epocas, seed, **kwargs):
        capturados.append(float(kwargs.get("w_lin", 1.0)))
        return {"historial": [], "lambda_max": 0.9}

    monkeypatch.setattr(koopman_hp, "fit_hp", fit_falso)
    for factor in (1, 5):
        ajuste = koopman_hp.ajustar_hp(
            v,
            config,
            {"w_lin_factor": factor, "param_r": "sigmoide"},
            seed=0,
            cortes=(1,),
        )
        assert ajuste["w_lin"] == pytest.approx(5.0 * factor)
    assert capturados == pytest.approx([5.0, 25.0])


# --- Entrenamiento con cortes (design 5) ---------------------------------------
def _ajuste_base(v, config: dict, param_r: str = "sigmoide", epocas_pre: int = 2):
    """Precalentado corto y dinamica modal lista para `fit_hp`."""
    import copy

    from sinca.train import koopman_hp

    pares = dmdc.train_pairs(v, int(config["h"]), m=int(config["m"]))
    red, _curva = koopman_hp.calentar_hp(pares, v, config, seed=0, epocas=epocas_pre)
    pre = koopman_hp.iniciar_hp(red, pares, config)
    modal = pre["modal"]
    red = copy.deepcopy(pre["red"])
    dinamica = koopman_hp.DinamicaHP(
        int(np.asarray(modal["P"]).shape[0]),
        n2=modal["n2"],
        n1=modal["n1"],
        param_r=param_r,
        con_aumentado=bool(config.get("aumentado", False)),
        P_init=modal["P"],
        B_init=pre["B_r"],
        r_init=modal["r"],
        theta_init=modal["theta"],
    )
    return pares, red, dinamica, pre


def test_fit_hp_baja_las_perdidas():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana()
    config = {**_config(), "d": 64}
    pares, red, dinamica, _pre = _ajuste_base(v, config)
    ajuste = koopman_hp.fit_hp(
        red, dinamica, pares, v, config, 8, 0, w_lin=1.0, cortes=(4, 8)
    )
    historial = ajuste["historial"]
    assert len(historial) == 8
    assert historial[-1]["rec"] < historial[0]["rec"]
    assert historial[-1]["pred"] < historial[0]["pred"]
    assert historial[-1]["lin"] < historial[0]["lin"]
    assert set(ajuste["cortes"]) == {4, 8}


def test_fit_hp_determinista_por_semilla():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana()
    config = {**_config(), "d": 32}
    pares_a, red_a, din_a, _pre_a = _ajuste_base(v, config)
    pares_b, red_b, din_b, _pre_b = _ajuste_base(v, config)
    a = koopman_hp.fit_hp(red_a, din_a, pares_a, v, config, 3, 7, cortes=(3,))
    b = koopman_hp.fit_hp(red_b, din_b, pares_b, v, config, 3, 7, cortes=(3,))
    estados_b = b["net"].state_dict()
    for nombre, pa in a["net"].state_dict().items():
        assert float((pa - estados_b[nombre]).abs().max()) < 1e-6, nombre
    for fila_a, fila_b in zip(a["historial"], b["historial"]):
        assert set(fila_a) == set(fila_b)
        for clave, valor in fila_a.items():
            assert valor == pytest.approx(fila_b[clave])


def test_fit_hp_historial_sesenta_epocas():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana()
    config = {"h": 6, "m": 2, "d": 16}
    pares, red, dinamica, _pre = _ajuste_base(v, config)
    ajuste = koopman_hp.fit_hp(
        red, dinamica, pares, v, config, 60, 0, w_lin=1.0, cortes=(60,)
    )
    historial = ajuste["historial"]
    assert len(historial) == 60
    for punto in historial:
        assert {"rec", "pred", "lin", "num_lin", "den_lin"} <= set(punto)
        assert punto["lin"] == pytest.approx(
            punto["num_lin"] / max(punto["den_lin"], 1e-12)
        )


def test_fit_hp_con_l_lin_centrada_historial_finito():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana()
    config = {"h": 6, "m": 2, "d": 16, "l_lin": "centrada"}
    pares, red, dinamica, _pre = _ajuste_base(v, config)
    ajuste = koopman_hp.fit_hp(
        red, dinamica, pares, v, config, 3, 0, w_lin=1.0, cortes=(3,)
    )
    historial = ajuste["historial"]
    assert len(historial) == 3
    for punto in historial:
        assert {"rec", "pred", "lin", "num_lin", "den_lin", "eps_lin"} <= set(punto)
        for clave, valor in punto.items():
            assert np.isfinite(valor), clave


def test_fit_hp_regresion_sin_l_lin_vs_z2():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana()
    base = {"h": 6, "m": 2, "d": 16}
    pares_a, red_a, din_a, _pre = _ajuste_base(v, base)
    pares_b, red_b, din_b, _pre = _ajuste_base(v, base)
    sin = koopman_hp.fit_hp(
        red_a, din_a, pares_a, v, base, 2, 0, w_lin=1.0, cortes=(2,)
    )
    con = koopman_hp.fit_hp(
        red_b, din_b, pares_b, v, {**base, "l_lin": "z2"}, 2, 0, w_lin=1.0, cortes=(2,)
    )
    assert len(sin["historial"]) == len(con["historial"]) == 2
    for fila_sin, fila_con in zip(sin["historial"], con["historial"]):
        assert set(fila_sin) == set(fila_con)
        for clave, valor in fila_sin.items():
            assert valor == pytest.approx(fila_con[clave])
    for nombre, valor in sin["net"].state_dict().items():
        assert float((valor - con["net"].state_dict()[nombre]).abs().max()) < 1e-6


def test_fit_hp_epoca_cero_fija_pesos_iguales():
    """Relanzamiento (design 7): epoca 0 sin paso del optimizador."""
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana()
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "capas": [8, 8],
        "fase": "fija",
        "l_lin": "centrada",
    }
    pares, red, dinamica, _pre = _ajuste_base(v, config, epocas_pre=1)
    antes_red = {
        nombre: valor.detach().clone() for nombre, valor in red.state_dict().items()
    }
    antes_din = [p.detach().clone() for p in dinamica.parametros()]
    ajuste = koopman_hp.fit_hp(red, dinamica, pares, v, config, 0, 0, cortes=())
    historial = ajuste["historial"]
    assert len(historial) == 1
    fila = historial[0]
    assert fila["epoca"] == 0
    assert {"rec", "pred", "lin", "num_lin", "den_lin"} <= set(fila)
    for clave in ("rec", "pred", "lin", "num_lin", "den_lin"):
        assert np.isfinite(fila[clave]), clave
    for antes, valor in zip(antes_din, dinamica.parametros()):
        if valor.numel():
            assert float((valor.detach() - antes).abs().max()) == 0.0
    for nombre, valor in red.state_dict().items():
        assert float((valor.detach() - antes_red[nombre]).abs().max()) == 0.0


@pytest.mark.parametrize("dinamica", ["modal", "ridge_epoca"])
@pytest.mark.parametrize("l_lin", ["centrada", "z2"])
def test_fit_hp_epoca_cero_reproduce_w_lin_base(dinamica, l_lin):
    """Relanzamiento (design 7): `rec`/`lin` de la epoca 0 es `w_lin` medido."""
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana()
    config = {
        "h": 6,
        "m": 2,
        "d": 16,
        "capas": [8, 8],
        "fase": "fija",
        "l_lin": l_lin,
        "dinamica": dinamica,
    }
    pares, red, din, pre = _ajuste_base(v, config, epocas_pre=2)
    if dinamica == "ridge_epoca":
        din = koopman_hp.DinamicaRidge(
            int(np.asarray(pre["A_r"]).shape[0]),
            A_init=pre["A_r"],
            B_init=pre["B_r"],
        )
    medido = koopman_hp.medir_w_lin_hp(
        pre["red"], pre["A_r"], pre["B_r"], pares, v, config
    )
    assert np.isfinite(medido)
    ajuste = koopman_hp.fit_hp(red, din, pares, v, config, 0, 0, cortes=())
    fila = ajuste["historial"][0]
    assert fila["epoca"] == 0
    cociente = fila["rec"] / fila["lin"]
    assert cociente == pytest.approx(medido, rel=1e-5)


def test_fit_hp_sin_fija_historial_sin_epoca_cero():
    """Regresion (design 11): sin `fija`, el historial no cambia."""
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana()
    base = {"h": 6, "m": 2, "d": 8, "capas": [8, 8]}
    pares_a, red_a, din_a, _pre = _ajuste_base(v, base)
    pares_b, red_b, din_b, _pre = _ajuste_base(v, base)
    sin = koopman_hp.fit_hp(
        red_a, din_a, pares_a, v, base, 2, 0, w_lin=1.0, cortes=(2,)
    )
    con = koopman_hp.fit_hp(
        red_b,
        din_b,
        pares_b,
        v,
        {**base, "fase": "busqueda"},
        2,
        0,
        w_lin=1.0,
        cortes=(2,),
    )
    assert len(sin["historial"]) == len(con["historial"]) == 2
    assert sin["historial"][0]["epoca"] == 1
    for fila_sin, fila_con in zip(sin["historial"], con["historial"]):
        assert set(fila_sin) == set(fila_con)
        for clave, valor in fila_sin.items():
            assert valor == pytest.approx(fila_con[clave])
    for nombre, valor in sin["net"].state_dict().items():
        assert float((valor - con["net"].state_dict()[nombre]).abs().max()) < 1e-6


def test_optimizador_hp_decay_solo_sobre_la_red():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    def _par(weight_decay: float):
        red = koopman_hp.build_net_hp("mlp", 6, 2, d=8, capas=[8, 8])
        din = koopman_hp.DinamicaHP(8, n2=4, n1=0)
        with torch.no_grad():
            for p in red.parameters():
                p.add_(1.0)
        antes_red = [p.detach().clone() for p in red.parameters()]
        antes_din = [p.detach().clone() for p in din.parametros()]
        opt = koopman_hp._optimizador_hp(red, din.parametros(), weight_decay)
        for p in (*red.parameters(), *din.parametros()):
            p.grad = torch.zeros_like(p)
        opt.step()
        return opt, red, din, antes_red, antes_din

    opt, red, din, antes_red, antes_din = _par(0.1)
    assert isinstance(opt, torch.optim.AdamW)
    assert all(
        float((p.detach() - a).norm()) > 0
        and float(p.detach().norm()) < float(a.norm())
        for p, a in zip(red.parameters(), antes_red)
    )
    for p, a in zip(din.parametros(), antes_din):
        assert torch.allclose(p.detach(), a)

    opt0, red0, din0, antes_red0, antes_din0 = _par(0.0)
    assert isinstance(opt0, torch.optim.Adam)
    for p, a in zip(red0.parameters(), antes_red0):
        assert torch.allclose(p.detach(), a)
    for p, a in zip(din0.parametros(), antes_din0):
        assert torch.allclose(p.detach(), a)


def test_llave_pre_distingue_params_nuevos():
    from sinca.train import koopman_hp

    v = _ventana()
    base = {"h": 6, "m": 2, "d": 16}
    clave = koopman_hp._llave_pre(v, base, 0)
    assert koopman_hp._llave_pre(v, {**base, "dropout": 0.1}, 0) != clave
    assert koopman_hp._llave_pre(v, {**base, "capas": [128, 64]}, 0) != clave
    assert koopman_hp._llave_pre(v, {**base, "weight_decay": 0.1}, 0) != clave
    assert koopman_hp._llave_pre(v, {**base, "dropout": 0.0}, 0) == clave


def test_fit_hp_corte_igual_a_corrida_corta():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana()
    config = {"h": 6, "m": 2, "d": 16}
    pares_a, red_a, din_a, _pre_a = _ajuste_base(v, config)
    pares_b, red_b, din_b, _pre_b = _ajuste_base(v, config)
    largo = koopman_hp.fit_hp(
        red_a, din_a, pares_a, v, config, 20, 0, cortes=(15,)
    )
    corte_red = largo["cortes"][15]["red"]
    corte_din = largo["cortes"][15]["dinamica"]
    corto = koopman_hp.fit_hp(red_b, din_b, pares_b, v, config, 15, 0)
    for nombre, valor in corto["net"].state_dict().items():
        assert float((valor - corte_red.state_dict()[nombre]).abs().max()) < 1e-6
    assert np.allclose(
        corte_din.matriz().detach().numpy(),
        corto["dinamica"].matriz().detach().numpy(),
        atol=1e-6,
    )


# --- Dinamica por ridge en cada epoca (design 4 y 5) ---------------------------
def _ajuste_ridge(v, config: dict, epocas_pre: int = 1):
    import copy

    from sinca.train import koopman_hp

    pares = dmdc.train_pairs(v, int(config["h"]), m=int(config["m"]))
    red, _curva = koopman_hp.calentar_hp(pares, v, config, seed=0, epocas=epocas_pre)
    pre = koopman_hp.iniciar_hp(red, pares, config)
    red = copy.deepcopy(pre["red"])
    dinamica = koopman_hp.DinamicaRidge(
        int(np.asarray(pre["A_r"]).shape[0]),
        A_init=pre["A_r"],
        B_init=pre["B_r"],
    )
    return pares, red, dinamica, pre


def _ventana_con_calendario(n: int = 120, train_fin: int = 90):
    import dataclasses

    rng = np.random.default_rng(2)
    base = _ventana(n=n, train_fin=train_fin)
    return dataclasses.replace(base, c=rng.normal(size=(n, 6)))


def test_fit_hp_ridge_a_y_b_fijas_en_la_epoca(monkeypatch):
    pytest.importorskip("torch")
    import torch

    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana_con_calendario(n=600, train_fin=560)
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "capas": [16, 16],
        "dinamica": "ridge_epoca",
    }
    pares, red, dinamica, _pre = _ajuste_ridge(v, config)
    epocas: dict[str, list] = {"listas": []}
    original_actualizar = koopman_hp.DinamicaRidge.actualizar

    def actualizar(self, *args, **kwargs):
        epocas["listas"].append([])
        return original_actualizar(self, *args, **kwargs)

    monkeypatch.setattr(koopman_hp.DinamicaRidge, "actualizar", actualizar)
    original_rollout = koopman_hp.aedmd.rollout_latente

    def rollout(z, A, B, c, pasos):
        def copia(valor):
            if torch.is_tensor(valor):
                return valor.detach().cpu().double().numpy().copy()
            return None if valor is None else np.asarray(valor, dtype=float).copy()

        epocas["listas"][-1].append((copia(A), copia(B)))
        return original_rollout(z, A, B, c, pasos)

    monkeypatch.setattr(koopman_hp.aedmd, "rollout_latente", rollout)
    koopman_hp.fit_hp(red, dinamica, pares, v, config, 2, 0, cortes=())
    assert len(epocas["listas"]) == 2
    for lista in epocas["listas"]:
        assert len(lista) > 1
        for A, B in lista[1:]:
            assert np.array_equal(A, lista[0][0])
            assert B is not None and np.array_equal(B, lista[0][1])


def test_fit_hp_ridge_optimizador_solo_ve_la_red(monkeypatch):
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana()
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "capas": [16, 16],
        "dinamica": "ridge_epoca",
    }
    pares, red, dinamica, _pre = _ajuste_ridge(v, config)
    vistos: list[list] = []
    original = koopman_hp._optimizador_hp

    def espia(red_opt, params_dinamica, weight_decay=0.0):
        vistos.append(list(params_dinamica))
        opt = original(red_opt, params_dinamica, weight_decay)
        ids_red = {id(p) for p in red_opt.parameters()}
        ids_opt = {id(p) for grupo in opt.param_groups for p in grupo["params"]}
        assert ids_opt == ids_red
        return opt

    monkeypatch.setattr(koopman_hp, "_optimizador_hp", espia)
    koopman_hp.fit_hp(red, dinamica, pares, v, config, 1, 0, cortes=())
    assert vistos == [[]]


def test_fit_hp_ridge_a_del_corte_es_el_ridge_de_la_red_del_corte():
    pytest.importorskip("torch")
    import torch

    from sinca.train import aedmd, koopman, koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana()
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "capas": [16, 16],
        "dinamica": "ridge_epoca",
    }
    pares, red, dinamica, _pre = _ajuste_ridge(v, config)
    ajuste = koopman_hp.fit_hp(red, dinamica, pares, v, config, 2, 0, cortes=(2,))
    corte = ajuste["cortes"][2]
    red_corte = corte["red"]
    din_corte = corte["dinamica"]
    with torch.no_grad():
        x0 = torch.tensor(np.asarray(pares.x0, dtype=float), dtype=torch.float32)
        x1 = torch.tensor(np.asarray(pares.x1, dtype=float), dtype=torch.float32)
        z0 = red_corte.encode(x0).numpy().astype(float)
        z1 = red_corte.encode(x1).numpy().astype(float)
    a_r, _b_r = aedmd.ridge_latente(z0, None, z1, koopman.RIDGE_KOOP)
    esperado = koopman_hp.estabilizar(a_r)
    assert din_corte.recortes == esperado["recortes"]
    assert np.allclose(
        din_corte.matriz().detach().cpu().numpy(), esperado["A"], atol=1e-9
    )


def test_fit_hp_ridge_historial_finito_con_recortes_y_rho():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana()
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "capas": [16, 16],
        "dinamica": "ridge_epoca",
    }
    pares, red, dinamica, _pre = _ajuste_ridge(v, config)
    ajuste = koopman_hp.fit_hp(red, dinamica, pares, v, config, 3, 0, cortes=(2, 3))
    assert len(ajuste["historial"]) == 3
    for fila in ajuste["historial"]:
        assert {"recortes", "rho_ridge"} <= set(fila)
        assert isinstance(fila["recortes"], int)
        assert 0 <= fila["recortes"] <= 8
        for clave, valor in fila.items():
            assert np.isfinite(valor), clave


# --- Evaluacion de un corte (design 6) -----------------------------------------
def test_evaluar_corte_ridge_sin_recortes_igual_a_ridge():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana_ar()
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "capas": [16, 16],
        "dinamica": "ridge_epoca",
    }
    pares, _red, _din, pre = _ajuste_base(v, config, epocas_pre=1)
    dinamica = koopman_hp.DinamicaRidge(8, A_init=pre["A_r"], B_init=pre["B_r"])
    assert dinamica.recortes == 0
    resultado = koopman_hp.evaluar_corte(
        v,
        pre["red"],
        dinamica,
        pre,
        pares,
        config,
        tramo="valid",
        semilla=0,
        corte=1,
    )
    aprendida = resultado["predicciones"]["aprendida"]["valid"]
    ridge = resultado["predicciones"]["ridge"]["valid"]
    assert np.allclose(aprendida, ridge, atol=1e-9, equal_nan=True)
    assert np.allclose(resultado["A_ridge"], pre["A_r"], atol=1e-9)


def test_evaluar_corte_sin_valid_devuelve_solo_train():
    pytest.importorskip("torch")
    import dataclasses

    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    v = dataclasses.replace(_ventana(), tramos={"train": (0, 140)})
    config = {"h": 6, "m": 2, "d": 16}
    pares, red, dinamica, pre = _ajuste_base(v, config)
    resultado = koopman_hp.evaluar_corte(
        v, red, dinamica, pre, pares, config, tramo="valid", semilla=0, corte=1
    )
    for variante in ("aprendida", "ridge", "pre"):
        assert list(resultado["predicciones"][variante]) == ["train"]
    assert {fila["tramo"] for fila in resultado["linealidad"]} == {"train"}


def test_evaluar_corte_ridge_igual_al_calculado_a_mano():
    pytest.importorskip("torch")
    from sinca.train import aedmd, koopman, koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana()
    config = {"h": 6, "m": 2, "d": 16}
    pares, red, dinamica, pre = _ajuste_base(v, config)
    resultado = koopman_hp.evaluar_corte(
        v, red, dinamica, pre, pares, config, tramo="valid", semilla=0, corte=1
    )
    import torch

    with torch.no_grad():
        z0 = red.encode(torch.tensor(pares.x0, dtype=torch.float32)).numpy().astype(float)
        z1 = red.encode(torch.tensor(pares.x1, dtype=torch.float32)).numpy().astype(float)
    a_r, b_r = aedmd.ridge_latente(z0, None, z1, koopman.RIDGE_KOOP)
    ini, fin = v.tramos["valid"]
    esperado = aedmd.predict_range_ae(v, red, a_r, b_r, 6, 2, ini, fin)
    assert np.allclose(
        resultado["predicciones"]["ridge"]["valid"], esperado, equal_nan=True
    )
    assert np.allclose(resultado["A_ridge"], a_r, atol=1e-9)


def test_media_rmse_valor_a_mano():
    from sinca.train import koopman_hp

    v = _ventana()
    ini, fin = v.tramos["valid"]
    target = np.asarray(v.target, dtype=float)[ini : fin + 1]
    pred = target - 2.0
    assert koopman_hp._media_rmse(v, pred, "valid") == pytest.approx(2.0)


def test_predecir_filas_hp_coincide_con_predict_range_ae():
    pytest.importorskip("torch")
    from sinca.train import aedmd, koopman_hp

    v = _ventana()
    ini, fin = v.tramos["valid"]
    A = np.diag([0.9, 0.9])
    esperado = aedmd.predict_range_ae(v, _NetFalso(), A, None, 1, 2, ini, fin)
    filas = [0, 3, 7, 12, 30, 58]
    obtenido = koopman_hp.predecir_filas_hp(
        v, _NetFalso(), A, None, 1, 2, ini, fin, filas
    )
    assert np.allclose(obtenido, esperado[filas], atol=1e-6, equal_nan=True)


def test_predecir_filas_hp_rechaza_log1p():
    import dataclasses

    from sinca.train import koopman_hp

    v = dataclasses.replace(_ventana(), transformacion="log1p")
    with pytest.raises(ValueError, match="identidad|ninguna|log1p"):
        koopman_hp.predecir_filas_hp(
            v, _NetFalso(), np.diag([0.9, 0.9]), None, 1, 2, 0, 19, [0]
        )


def test_evaluar_corte_ridge_trae_hp_corte():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana_ar()
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "capas": [16, 16],
        "dinamica": "ridge_epoca",
    }
    pares, _red, _din, pre = _ajuste_base(v, config, epocas_pre=1)
    dinamica = koopman_hp.DinamicaRidge(8, A_init=pre["A_r"], B_init=pre["B_r"])
    resultado = koopman_hp.evaluar_corte(
        v,
        pre["red"],
        dinamica,
        pre,
        pares,
        config,
        tramo="valid",
        semilla=0,
        combo={"w_lin_factor": 1, "param_r": "sigmoide"},
        corte=2,
    )
    filas = resultado["hp_corte"]
    assert len(filas) == 1
    fila = filas[0]
    assert set(fila) == {
        "ventana",
        "tramo",
        "semilla",
        "combo",
        "corte",
        "rmse_train",
        "rmse_eval",
        "n_train",
        "n_eval",
        "recortes",
        "rho_ridge",
    }
    assert fila["tramo"] == "valid"
    assert fila["combo"] == "x1_sigmoide" and fila["corte"] == 2
    assert np.isfinite(fila["rmse_train"]) and np.isfinite(fila["rmse_eval"])
    assert fila["n_train"] == len(range(0, 141, koopman_hp.PASO_RMSE_TRAIN))
    assert fila["n_eval"] == 59


class _DinamicaFija:
    """Dinamica de juguete: `A` constante y sin control."""

    def __init__(self, A, r):
        self._A = np.asarray(A, dtype=float)
        self._r = list(r)
        self.B = None

    def matriz(self):
        import torch

        return torch.tensor(self._A, dtype=torch.float64)

    def lambda_max(self):
        return float(np.abs(np.linalg.eigvals(self._A)).max())

    def cond_P(self):
        return 1.0

    def modos(self):
        return {"r": self._r, "theta": [0.0] * len(self._r)}


def _ventana_recursiva(n: int = 80, train_fin: int = 60, inicio: str = "2025-09-01"):
    """Ventana de 6 series cuya pareja (0, 1) sigue `z_{t+1} = 0,9 z_t`."""
    from sinca.train import zona_frame

    index = pd.date_range(pd.Timestamp(inicio, tz=TZ), periods=n, freq="h")
    base = np.zeros((n, 2))
    base[0] = [1.0, -0.5]
    for t in range(1, n):
        base[t] = 0.9 * base[t - 1]
    z = np.column_stack([base, np.full((n, 4), 0.5)])
    raw = 10.0 + np.abs(z)
    return zona_frame.Ventana(
        nombre="recursiva",
        index=index,
        z=z,
        raw=raw,
        observado=np.ones((n, 6), dtype=bool),
        target=raw.copy(),
        media=np.zeros(6),
        desv=np.ones(6),
        umbrales=UMBRAL6,
        tramos={"train": (0, train_fin), "valid": (train_fin + 1, n - 1)},
        meteo=None,
        meteo_observado=None,
        c=None,
    )


def test_diagnosticos_hp_rho_cero_con_dinamica_exacta():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    v = _ventana_recursiva()
    config = {"h": 1, "m": 2}
    filas, _err = koopman_hp._diagnosticos_hp(
        v,
        _NetFalso(),
        np.diag([0.9, 0.9]),
        None,
        config,
        "valid",
        0,
        {"w_lin_factor": 1, "param_r": "sigmoide"},
        1,
        "aprendida",
    )
    assert filas
    assert sum(fila["num_lin"] for fila in filas) == pytest.approx(0.0, abs=1e-6)
    assert sum(fila["den_lin"] for fila in filas) > 0


def test_diagnosticos_hp_quieto_y_den_lin_a_mano():
    pytest.importorskip("torch")
    from sinca.train import gec, koopman_hp

    v = _ventana_recursiva()
    ini, fin = v.tramos["valid"]
    filas, _err = koopman_hp._diagnosticos_hp(
        v,
        _NetFalso(),
        np.zeros((2, 2)),
        None,
        {"h": 1, "m": 2},
        "valid",
        0,
        None,
        1,
        "aprendida",
    )
    z = np.asarray(v.z, dtype=float)[:, :2]
    for k in (1, 4):
        filas_k = [fila for fila in filas if fila["k"] == k]
        esperado_den = 0.0
        esperado_quieto = 0.0
        for i in range(fin - ini + 1 - k):
            esperado_den += float((z[ini + i + k] ** 2).sum())
            esperado_quieto += float(((z[ini + i] - z[ini + i + k]) ** 2).sum())
        assert sum(fila["den_lin"] for fila in filas_k) == pytest.approx(
            esperado_den
        )
        assert sum(fila["quieto"] for fila in filas_k) == pytest.approx(
            esperado_quieto
        )
        assert sum(fila["num_lin"] for fila in filas_k) == pytest.approx(
            esperado_den
        )
        assert sum(fila["n"] for fila in filas_k) == fin - ini + 1 - k


def test_diagnosticos_hp_zona_15_y_16_de_septiembre():
    pytest.importorskip("torch")
    from sinca.train import gec, koopman_hp

    v = _ventana_recursiva(n=140, train_fin=100, inicio="2025-09-11")
    # La ventana cubre el 15 y el 16 de septiembre.
    ini, fin = v.tramos["valid"]
    filas, _err = koopman_hp._diagnosticos_hp(
        v,
        _NetFalso(),
        np.zeros((2, 2)),
        None,
        {"h": 1, "m": 2},
        "valid",
        0,
        None,
        1,
        "aprendida",
    )
    zonas = gec.zone_mask(v.index[ini : fin + 1])
    for k in (1, 12):
        filas_k = [fila for fila in filas if fila["k"] == k]
        n_gec = sum(fila["n"] for fila in filas_k if fila["zona"] == gec.ZONA_GEC)
        n_fuera = sum(fila["n"] for fila in filas_k if fila["zona"] == gec.ZONA_FUERA)
        assert n_gec == int(zonas[: len(zonas) - k].sum())
        assert n_fuera == int((~zonas[: len(zonas) - k]).sum())
        assert n_gec > 0 and n_fuera > 0


def test_evaluar_corte_modos_con_cond_p():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    v = _ventana()
    config = {"h": 6, "m": 2, "d": 16}
    pares, red, dinamica, pre = _ajuste_base(v, config)
    resultado = koopman_hp.evaluar_corte(
        v, red, dinamica, pre, pares, config, tramo="valid", semilla=0, corte=3
    )
    assert resultado["modos"]
    for fila in resultado["modos"]:
        assert fila["corte"] == 3 and np.isfinite(fila["cond_P"])
        assert fila["r"] < 1.0


# --- Una ventana, un combo y una semilla ---------------------------------------
def test_ajustar_hp_comparte_el_precalentado(monkeypatch):
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    v = _ventana()
    config = {**_config(), "d": 16, "w_lin_base": 1.0}
    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    llamadas = {"n": 0}
    original = koopman_hp.calentar_hp

    def contar(*args, **kwargs):
        llamadas["n"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(koopman_hp, "calentar_hp", contar)
    resultados = [
        koopman_hp.ajustar_hp(v, config, combo, seed=0, cortes=(1,))
        for combo in koopman_hp.COMBOS_HP
    ]
    assert llamadas["n"] == 1
    assert all(r["A_ridge"] is resultados[0]["A_ridge"] for r in resultados)
    assert all(r["B_ridge"] is resultados[0]["B_ridge"] for r in resultados)
    assert all("valid" in r["cortes"][1]["predicciones"]["pre"] for r in resultados)


def test_ajustar_hp_con_ridge_epoca_arma_dinamica_ridge_estabilizada(monkeypatch):
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    v = _ventana()
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "capas": [16, 16],
        "w_lin_base": 1.0,
        "dinamica": "ridge_epoca",
    }
    combo = {"w_lin_factor": 1, "param_r": "sigmoide"}
    ajuste = koopman_hp.ajustar_hp(
        v, config, combo, seed=0, cortes=(1,), con_redes=True
    )
    corte = ajuste["cortes"][1]
    assert isinstance(corte["dinamica"], koopman_hp.DinamicaRidge)
    pre = koopman_hp._precalentado(v, config, 0)
    info = koopman_hp.estabilizar(pre["A_r"])
    esperados = np.sort(np.abs(np.linalg.eigvals(info["A"])))
    vistos = np.sort([fila["r"] for fila in ajuste["modos_inicio"]])
    assert len(ajuste["modos_inicio"]) == 8
    assert np.allclose(vistos, esperados, atol=1e-9)
    max_r = max(fila["r"] for fila in ajuste["modos_inicio"])
    assert max_r < 1.0, max_r


def test_ajustar_hp_modal_regresion_historial_y_predicciones(monkeypatch):
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    v = _ventana()
    base = {"h": 6, "m": 2, "d": 8, "capas": [16, 16], "w_lin_base": 1.0}
    combo = {"w_lin_factor": 1, "param_r": "sigmoide"}
    sin = koopman_hp.ajustar_hp(v, base, combo, seed=0, cortes=(1,))
    koopman_hp.limpiar_cache_pre()
    con = koopman_hp.ajustar_hp(
        v, {**base, "dinamica": "modal"}, combo, seed=0, cortes=(1,)
    )
    for fila_sin, fila_con in zip(sin["historial"], con["historial"]):
        assert set(fila_sin) == set(fila_con)
        for clave, valor in fila_sin.items():
            assert valor == pytest.approx(fila_con[clave])
    for variante in ("aprendida", "ridge", "pre"):
        np.testing.assert_allclose(
            sin["cortes"][1]["predicciones"][variante]["valid"],
            con["cortes"][1]["predicciones"][variante]["valid"],
            equal_nan=True,
        )


# --- Busqueda, eleccion y reajuste (design 7 y 8) -----------------------------
def _ventana_falsa_hp(nombre: str, tramos: dict, n: int = 20):
    """Ventana minima para la busqueda y el reajuste (sin entrenar)."""
    from types import SimpleNamespace

    index = pd.date_range(pd.Timestamp("2025-01-01", tz=TZ), periods=n, freq="h")
    return SimpleNamespace(
        nombre=nombre,
        tramos=tramos,
        target=np.ones((n, 6)),
        umbrales=UMBRAL6,
        index=index,
    )


def _puntaje_por_valor_hp(monkeypatch):
    """`metrics.rmse_pond` devuelve el valor de la prediccion (filas a mano)."""
    from sinca.train import koopman_hp

    monkeypatch.setattr(
        koopman_hp.metrics, "rmse_pond", lambda y, p, u: float(p[0])
    )


def _conteos_por_valor_hp(monkeypatch, tabla: dict):
    """`_icap_counts` segun el valor de la prediccion (tp, fp, fn, tn, dias)."""

    def falso(_v, pred, _t, filas=None):
        clave = round(float(pred[0, 0]), 1)
        tp, fp, fn, tn = tabla.get(clave, (0, 0, 0, 0))
        return tp, fp, fn, tn, tp + fp + fn + tn

    monkeypatch.setattr(dmdc, "_icap_counts", falso)


def _stub_busqueda(monkeypatch, valores: dict, test_valores: dict | None = None):
    """`ajustar_hp` falso: predicciones constantes por (combo, corte)."""
    from sinca.train import koopman_hp

    def falso(
        ventana,
        _config,
        combo,
        seed=0,
        cortes=koopman_hp.CORTES,
        tramo="valid",
        con_redes=False,
    ):
        clave = koopman_hp.combo_id(combo)
        ini, fin = ventana.tramos[tramo]
        evaluaciones = {}
        for corte in cortes:
            valor = valores.get((clave, int(corte)), 90.0)
            if tramo == "test" and test_valores is not None:
                valor = test_valores.get((clave, int(corte)), valor)
            arr = np.full((fin - ini + 1, 6), float(valor))
            evaluaciones[int(corte)] = {
                "predicciones": {
                    "aprendida": {tramo: arr},
                    "ridge": {tramo: arr},
                    "pre": {tramo: arr},
                },
                "linealidad": [],
                "error": [],
                "modos": [],
            }
        return {
            "semilla": int(seed),
            "cortes": evaluaciones,
            "historial": [],
            "curva_pre": [],
            "modos_inicio": [],
        }

    monkeypatch.setattr(koopman_hp, "ajustar_hp", falso)


def _busqueda_con_valores(monkeypatch, valores: dict, test_valores=None, semillas=None):
    from sinca.train import koopman_hp

    _puntaje_por_valor_hp(monkeypatch)
    _stub_busqueda(monkeypatch, valores, test_valores)
    ventana = _ventana_falsa_hp("w", {"train": (0, 9), "valid": (10, 19)})
    test = _ventana_falsa_hp("test", {"train": (0, 9), "test": (10, 19)})
    return koopman_hp.search_hp(
        [ventana], test, {"h": 6, "m": 2, "d": 16}, semillas=semillas
    )


def test_search_elige_dentro_del_2_por_ciento_y_el_borde_entra(monkeypatch):
    _conteos_por_valor_hp(
        monkeypatch, {50.0: (4, 0, 2, 0), 51.0: (6, 0, 0, 0), 90.0: (0, 0, 0, 0)}
    )
    valores = {("x1_sigmoide", 15): 50.0, ("x5_sigmoide", 30): 51.0}
    resultado = _busqueda_con_valores(monkeypatch, valores)

    assert len(resultado["rows"]) == 24
    filas = {(row["w_lin_factor"], row["param_r"], row["corte"]): row for row in resultado["rows"]}
    assert filas[(5, "sigmoide", 30)]["en_tolerancia"] is True
    assert resultado["elegida"] == {
        "w_lin_factor": 5,
        "param_r": "sigmoide",
        "corte": 30,
    }

    valores[("x5_sigmoide", 30)] = 51.5
    resultado = _busqueda_con_valores(monkeypatch, valores)
    assert resultado["elegida"] == {
        "w_lin_factor": 1,
        "param_r": "sigmoide",
        "corte": 15,
    }


def test_search_empate_de_f1_gana_el_menor_puntaje(monkeypatch):
    _conteos_por_valor_hp(monkeypatch, {20.0: (5, 0, 0, 0)})
    valores = {("x1_sigmoide", 15): 20.0, ("x1_exp", 15): 20.0}
    resultado = _busqueda_con_valores(monkeypatch, valores)
    con_f1 = [row for row in resultado["rows"] if row["f1"] is not None]
    assert len(con_f1) == 2
    assert resultado["elegida"]["param_r"] == "sigmoide"


def test_search_sin_f1_gana_el_menor_puntaje(monkeypatch):
    _conteos_por_valor_hp(monkeypatch, {})
    valores = {("x1_sigmoide", 15): 20.0, ("x1_exp", 15): 20.2}
    resultado = _busqueda_con_valores(monkeypatch, valores)
    assert all(row["f1"] is None for row in resultado["rows"])
    assert resultado["elegida"] == {
        "w_lin_factor": 1,
        "param_r": "sigmoide",
        "corte": 15,
    }


def test_search_el_test_no_decide(monkeypatch):
    _conteos_por_valor_hp(monkeypatch, {})
    valores = {("x1_sigmoide", 15): 20.0, ("x1_exp", 15): 20.2}
    uno = _busqueda_con_valores(monkeypatch, valores)
    otro = _busqueda_con_valores(
        monkeypatch,
        valores,
        test_valores={("x1_exp", 15): 1.0, ("x1_sigmoide", 15): 99.0},
    )
    assert uno["elegida"] == otro["elegida"]
    filas = {
        (row["w_lin_factor"], row["param_r"]): row
        for row in otro["rows"]
        if row["corte"] == 15
    }
    assert filas[(1, "exp")]["test_rmse_pond"] == pytest.approx(1.0)


def _stub_busqueda_por_semilla(
    monkeypatch,
    valores: dict,
    por_defecto: float = 90.0,
    fila_nan: tuple | None = None,
):
    """`ajustar_hp` falso: prediccion constante por (combo, corte, semilla)."""
    from sinca.train import koopman_hp

    def falso(
        ventana,
        _config,
        combo,
        seed=0,
        cortes=koopman_hp.CORTES,
        tramo="valid",
        con_redes=False,
    ):
        clave = koopman_hp.combo_id(combo)
        ini, fin = ventana.tramos[tramo]
        filas = fin - ini + 1
        evaluaciones = {}
        for corte in cortes:
            valor = valores.get((clave, int(corte), int(seed)), por_defecto)
            arr = np.full((filas, 6), float(valor))
            if fila_nan is not None:
                clave_nan, fila = fila_nan
                if (clave, int(corte), int(seed)) == clave_nan:
                    arr[fila, :] = np.nan
            evaluaciones[int(corte)] = {
                "predicciones": {
                    "aprendida": {tramo: arr},
                    "ridge": {tramo: arr},
                    "pre": {tramo: arr},
                },
                "linealidad": [],
                "error": [],
                "modos": [],
            }
        return {
            "semilla": int(seed),
            "cortes": evaluaciones,
            "historial": [],
            "curva_pre": [],
            "modos_inicio": [],
        }

    monkeypatch.setattr(koopman_hp, "ajustar_hp", falso)


def test_search_ensamble_es_la_media_y_configs_por_semilla(monkeypatch):
    from sinca.train import koopman_hp

    _puntaje_por_valor_hp(monkeypatch)
    _conteos_por_valor_hp(monkeypatch, {})
    valores = {
        ("x1_sigmoide", 15, 0): 10.0,
        ("x1_sigmoide", 15, 1): 12.0,
        ("x1_sigmoide", 15, 2): 14.0,
    }
    _stub_busqueda_por_semilla(monkeypatch, valores)
    ventana = _ventana_falsa_hp("w", {"train": (0, 9), "valid": (10, 19)})
    test = _ventana_falsa_hp("test", {"train": (0, 9), "test": (10, 19)})
    resultado = koopman_hp.search_hp(
        [ventana],
        test,
        {"h": 6, "m": 2, "d": 16},
        combos=[{"w_lin_factor": 1, "param_r": "sigmoide"}],
        cortes=(15,),
        semillas=[0, 1, 2],
    )

    ensamble = resultado["candidatos"][("w", "x1_sigmoide", 15)]["aprendida"]
    assert ensamble[0, 0] == pytest.approx(12.0)
    row = resultado["rows"][0]
    assert row["puntaje"] == pytest.approx(12.0)
    assert row["semillas"] == [0, 1, 2]
    assert [d["semilla"] for d in row["por_semilla"]] == [0, 1, 2]
    assert [d["puntaje"] for d in row["por_semilla"]] == pytest.approx(
        [10.0, 12.0, 14.0]
    )
    assert all(set(d) == {"semilla", "puntaje", "f1", "tp", "fp", "fn", "dias"} for d in row["por_semilla"])


def test_search_fila_sin_todas_las_semillas_queda_fuera(monkeypatch):
    from sinca.train import koopman_hp

    _puntaje_por_valor_hp(monkeypatch)
    _conteos_por_valor_hp(monkeypatch, {})
    valores = {("x1_sigmoide", 15, 0): 10.0, ("x1_sigmoide", 15, 1): 10.0}
    _stub_busqueda_por_semilla(
        monkeypatch, valores, fila_nan=(("x1_sigmoide", 15, 1), 0)
    )
    capturado: dict = {}
    original = koopman_hp._media_rmse_pond

    def capturar(ventana, pred, tramo, filas=None):
        capturado["filas"] = None if filas is None else filas.copy()
        return original(ventana, pred, tramo, filas=filas)

    monkeypatch.setattr(koopman_hp, "_media_rmse_pond", capturar)
    ventana = _ventana_falsa_hp("w", {"train": (0, 9), "valid": (10, 19)})
    test = _ventana_falsa_hp("test", {"train": (0, 9), "test": (10, 19)})
    resultado = koopman_hp.search_hp(
        [ventana],
        test,
        {"h": 6, "m": 2, "d": 16},
        combos=[{"w_lin_factor": 1, "param_r": "sigmoide"}],
        cortes=(15,),
        semillas=[0, 1],
    )

    ensamble = resultado["candidatos"][("w", "x1_sigmoide", 15)]["aprendida"]
    assert np.isnan(ensamble[0]).all()
    assert capturado["filas"] is not None
    assert not capturado["filas"][0]
    assert capturado["filas"][1:].all()


def test_search_con_semillas_el_test_no_decide(monkeypatch):
    _conteos_por_valor_hp(monkeypatch, {})
    valores = {("x1_sigmoide", 15): 20.0, ("x1_exp", 15): 20.2}
    uno = _busqueda_con_valores(monkeypatch, valores, semillas=[0, 1])
    otro = _busqueda_con_valores(
        monkeypatch,
        valores,
        test_valores={("x1_exp", 15): 1.0, ("x1_sigmoide", 15): 99.0},
        semillas=[0, 1],
    )
    assert uno["elegida"] == otro["elegida"]


def test_regresion_defaults_nuevos_misma_busqueda(monkeypatch):
    from sinca.train import koopman_hp

    _puntaje_por_valor_hp(monkeypatch)
    _conteos_por_valor_hp(monkeypatch, {20.0: (4, 1, 1, 2)})
    valores = {
        ("x1_sigmoide", 15): 20.0,
        ("x5_exp", 45): 21.0,
        ("x20_sigmoide", 60): 22.0,
    }
    _stub_busqueda(monkeypatch, valores)
    ventana = _ventana_falsa_hp("w", {"train": (0, 9), "valid": (10, 19)})
    test = _ventana_falsa_hp("test", {"train": (0, 9), "test": (10, 19)})
    cfg = {"h": 6, "m": 2, "d": 16}
    sin = koopman_hp.search_hp([ventana], test, cfg)
    con = koopman_hp.search_hp(
        [ventana],
        test,
        {
            **cfg,
            "ponderar": True,
            "factores_w_lin": [1, 5, 20],
            "params_r": ["sigmoide", "exp"],
            "semillas_busqueda": [0],
            "l_lin": "z2",
        },
        combos=koopman_hp.combos([1, 5, 20], ["sigmoide", "exp"]),
        semillas=[0],
        redes=None,
    )
    assert len(sin["rows"]) == len(con["rows"]) == 24
    assert sin["rows"] == con["rows"]
    assert sin["elegida"] == con["elegida"]
    assert sin["redes"] is None and con["redes"] is None
    for clave, dato in sin["candidatos"].items():
        assert np.allclose(
            dato["aprendida"], con["candidatos"][clave]["aprendida"], equal_nan=True
        )


def test_search_redes_busqueda_guarda_ocho_y_sin_pedirlas_ninguna(monkeypatch):
    pytest.importorskip("torch")
    import dataclasses

    from sinca.train import aedmd, koopman_hp

    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "decoder": "lineal",
        "aumentado": False,
        "w_lin_base": 1.0,
    }
    ventana = dataclasses.replace(_ventana(n=80, train_fin=60), nombre="v00")
    test = dataclasses.replace(
        _ventana(n=80, train_fin=60),
        nombre="test",
        tramos={"train": (0, 60), "test": (61, 79)},
    )
    combos = koopman_hp.combos([1, 5], ["sigmoide"])
    con = koopman_hp.search_hp(
        [ventana],
        test,
        config,
        combos=combos,
        cortes=(1, 2),
        semillas=[0],
        redes={"ventanas": ["v00", "test"], "semillas": [0]},
    )
    esperadas = {
        koopman_hp.nombre_red_busqueda(v, c, 0, corte)
        for v in ("v00", "test")
        for c in ("x1_sigmoide", "x5_sigmoide")
        for corte in (1, 2)
    }
    assert set(con["redes"]) == esperadas
    assert len(con["redes"]) == 8

    nombre = koopman_hp.nombre_red_busqueda("test", "x5_sigmoide", 0, 2)
    cargada = koopman_hp.cargar_red(con["redes"][nombre])
    assert cargada["meta"]["combo"] == "x5_sigmoide"
    A, B = koopman_hp._matriz_y_b(cargada["dinamica"], test)
    ini, fin = test.tramos["test"]
    pred = aedmd.predict_range_ae(
        test, cargada["red"], A, B, 6, 2, ini, fin
    )
    esperado = con["candidatos"][("test", "x5_sigmoide", 2)]["aprendida"]
    assert np.allclose(pred, esperado, atol=1e-5, equal_nan=True)

    sin = koopman_hp.search_hp(
        [ventana], test, config, combos=combos[:1], cortes=(1,), semillas=[0]
    )
    assert sin["redes"] is None


def test_search_redes_final_aumentado_guarda_solo_ultimo_corte(monkeypatch):
    """Relanzamiento (design 7): `redes = 'final'` con `V_r` en el archivo."""
    pytest.importorskip("torch")
    import dataclasses

    from sinca.train import aedmd, koopman_hp

    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    config = {
        "h": 12,
        "m": 2,
        "d": koopman_hp.D_HP,
        "capas": [16, 16],
        "decoder": "lineal",
        "aumentado": True,
        "w_lin_base": 1.0,
        "fase": "fija",
        "calibracion": {"modo": "apartar"},
    }
    ventana = dataclasses.replace(_ventana(n=260, train_fin=200), nombre="v00")
    test = dataclasses.replace(
        _ventana(n=260, train_fin=200),
        nombre="test",
        tramos={"train": (0, 200), "test": (201, 259)},
    )
    combos = koopman_hp.combos([1], ["sigmoide"])
    resultado = koopman_hp.search_hp(
        [ventana],
        test,
        config,
        combos=combos,
        cortes=(1, 2),
        semillas=[0],
        redes="final",
        sin_eleccion=True,
    )
    esperadas = {
        koopman_hp.nombre_red_busqueda(v, "x1_sigmoide", 0, 2)
        for v in ("v00", "test")
    }
    assert set(resultado["redes"]) == esperadas
    assert resultado["redes_esperadas"] == 2

    nombre = koopman_hp.nombre_red_busqueda("test", "x1_sigmoide", 0, 2)
    cargada = koopman_hp.cargar_red(resultado["redes"][nombre])
    assert cargada["V"] is not None
    assert cargada["V"].shape == (6 * 12 + 5 * 2, koopman_hp.D_V)
    assert cargada["meta"]["corte"] == 2
    A, B = koopman_hp._matriz_y_b(cargada["dinamica"], test)
    ini, fin = test.tramos["test"]
    pred = aedmd.predict_range_ae(test, cargada["red"], A, B, 12, 2, ini, fin)
    esperado = resultado["candidatos"][("test", "x1_sigmoide", 2)]["aprendida"]
    assert np.allclose(pred, esperado, atol=1e-5, equal_nan=True)


def test_search_ridge_epoca_hp_corte_16_filas(monkeypatch):
    pytest.importorskip("torch")
    import dataclasses

    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "capas": [16, 16],
        "decoder": "lineal",
        "aumentado": False,
        "w_lin_base": 1.0,
        "dinamica": "ridge_epoca",
    }
    ventana = dataclasses.replace(_ventana(n=80, train_fin=60), nombre="v00")
    test = dataclasses.replace(
        _ventana(n=80, train_fin=60),
        nombre="test",
        tramos={"train": (0, 60), "test": (61, 79)},
    )
    combos = koopman_hp.combos([1, 5], ["sigmoide"])
    resultado = koopman_hp.search_hp(
        [ventana],
        test,
        config,
        combos=combos,
        cortes=(1, 2),
        semillas=[0, 1],
    )
    filas = resultado["hp_corte"]
    assert filas is not None
    assert len(filas) == 16
    for fila in filas:
        for campo in ("rmse_train", "rmse_eval", "recortes", "rho_ridge"):
            assert np.isfinite(fila[campo])
        assert fila["n_train"] > 0 and fila["n_eval"] > 0
    assert {fila["tramo"] for fila in filas} == {"valid", "test"}
    assert {fila["corte"] for fila in filas} == {1, 2}

    modal = koopman_hp.search_hp(
        [ventana],
        test,
        {k: v for k, v in config.items() if k != "dinamica"},
        combos=combos[:1],
        cortes=(1,),
        semillas=[0],
    )
    assert modal["hp_corte"] is None


def test_search_redes_busqueda_ventana_desconocida_falla():
    from sinca.train import koopman_hp

    ventana = _ventana_falsa_hp("w", {"train": (0, 9), "valid": (10, 19)})
    test = _ventana_falsa_hp("test", {"train": (0, 9), "test": (10, 19)})
    with pytest.raises(ValueError, match="2023-07"):
        koopman_hp.search_hp(
            [ventana],
            test,
            {"h": 6, "m": 2, "d": 16},
            combos=[{"w_lin_factor": 1, "param_r": "sigmoide"}],
            cortes=(15,),
            redes={"ventanas": ["2023-07"], "semillas": [0]},
        )


def test_regresion_khp_mlp_valida_con_defaults_nuevos():
    import json
    from pathlib import Path

    from sinca.train import config

    root = Path(__file__).resolve().parents[2]
    spec = json.loads((root / "campaigns" / "khp-mlp.json").read_text(encoding="utf-8"))
    params = config.validate_params("koopman_hp", spec["params"])
    assert params["fase"] == "busqueda"
    assert params["ponderar"] is True
    assert params["factores_w_lin"] == [1, 5, 20]
    assert params["params_r"] == ["sigmoide", "exp"]
    assert params["semillas_busqueda"] == [0]


def test_regresion_defaults_fit_y_w_lin_iguales_a_antes():
    import hashlib

    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    v = _ventana(con_meteo=False)
    cfg = {"h": 1, "m": 2, "d": 2, "l_lin": "centrada", "seed": 0}
    pares = dmdc.train_pairs(v, 1, m=2)
    w = koopman_hp.medir_w_lin_hp(
        _NetFalso(), np.zeros((2, 2)), None, pares, v, cfg
    )
    assert float(w) == pytest.approx(0.62616612142921, rel=1e-9)

    koopman_hp.limpiar_cache_v()
    v2 = _ventana()
    base = {"h": 6, "m": 2, "d": 16}
    pares2, red, din, _pre = _ajuste_base(v2, base)
    ajuste = koopman_hp.fit_hp(
        red, din, pares2, v2, base, 2, 0, w_lin=1.0, cortes=(2,)
    )
    esperado = [
        (1, 0.94730693, 0.96373224, 0.29745822),
        (2, 0.91493386, 0.88922679, 0.180188),
    ]
    for fila, (epoca, rec, pred, lin) in zip(ajuste["historial"], esperado):
        assert fila["epoca"] == epoca
        assert fila["rec"] == pytest.approx(rec, abs=1e-7)
        assert fila["pred"] == pytest.approx(pred, abs=1e-7)
        assert fila["lin"] == pytest.approx(lin, abs=1e-7)
    sd = ajuste["net"].state_dict()
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode())
        h.update(sd[k].detach().cpu().numpy().tobytes())
    assert h.hexdigest() == "7e99178c101aa9facd5bf68ebff2c2950d1ee0596a7c89d32b43596ebeeb8b99"


def test_regresion_defaults_busqueda_igual_a_antes(monkeypatch):
    import dataclasses
    import hashlib

    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "decoder": "lineal",
        "aumentado": False,
        "w_lin_base": 1.0,
    }
    ventana = dataclasses.replace(_ventana(n=80, train_fin=60), nombre="v00")
    test = dataclasses.replace(
        _ventana(n=80, train_fin=60),
        nombre="test",
        tramos={"train": (0, 60), "test": (61, 79)},
    )
    res = koopman_hp.search_hp(
        [ventana],
        test,
        config,
        combos=koopman_hp.combos([1, 5], ["sigmoide"]),
        cortes=(1, 2),
        semillas=[0],
    )
    assert res["elegida"] == {
        "w_lin_factor": 1.0,
        "param_r": "sigmoide",
        "corte": 2,
    }
    esperados = [
        (1, 1, 2.00080979, 2.00080979),
        (1, 2, 1.99930720, 1.99930720),
        (5, 1, 2.00149179, 2.00149179),
        (5, 2, 1.99937546, 1.99937546),
    ]
    for fila, (factor, corte, puntaje, test_rmse) in zip(res["rows"], esperados):
        assert fila["combo"]["w_lin_factor"] == factor
        assert fila["corte"] == corte
        assert fila["puntaje"] == pytest.approx(puntaje, abs=1e-7)
        assert fila["test_rmse_pond"] == pytest.approx(test_rmse, abs=1e-7)
    h = hashlib.sha256()
    for clave in sorted(res["candidatos"]):
        dato = res["candidatos"][clave]
        for var in ("aprendida", "ridge"):
            arr = dato[var]
            h.update(str(clave).encode())
            h.update(var.encode())
            if arr is not None:
                h.update(np.nan_to_num(np.asarray(arr, dtype=float)).tobytes())
    for k in sorted(res["pre"]):
        h.update(k.encode())
        h.update(np.nan_to_num(np.asarray(res["pre"][k], dtype=float)).tobytes())
    assert h.hexdigest() == "72d985a9029e8e8d0e083c35bf6429f9d53488d42a076b7fd77cf923b17d1029"


def test_search_dos_combos_dos_semillas_precalentados_y_entrenamientos(monkeypatch):
    pytest.importorskip("torch")
    import dataclasses

    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "decoder": "lineal",
        "aumentado": False,
        "w_lin_base": 1.0,
    }
    combos = koopman_hp.combos([1, 5], ["sigmoide"])
    ventanas = [
        dataclasses.replace(_ventana(n=80, train_fin=60), nombre=f"v{i:02d}")
        for i in range(3)
    ]
    test = dataclasses.replace(
        _ventana(n=80, train_fin=60),
        nombre="test",
        tramos={"train": (0, 60), "test": (61, 79)},
    )
    entrenamientos = {"n": 0}
    precalentados = {"n": 0}
    original_ajustar = koopman_hp.ajustar_hp
    original_calentar = koopman_hp.calentar_hp

    def contar_ajustar(*args, **kwargs):
        entrenamientos["n"] += 1
        return original_ajustar(*args, **kwargs)

    def contar_calentar(*args, **kwargs):
        precalentados["n"] += 1
        return original_calentar(*args, **kwargs)

    monkeypatch.setattr(koopman_hp, "ajustar_hp", contar_ajustar)
    monkeypatch.setattr(koopman_hp, "calentar_hp", contar_calentar)
    resultado = koopman_hp.search_hp(
        ventanas, test, config, combos=combos, cortes=(1,), semillas=[0, 1]
    )
    assert entrenamientos["n"] == 16
    assert precalentados["n"] == 8
    assert len(resultado["rows"]) == 2
    assert all(row["semillas"] == [0, 1] for row in resultado["rows"])
    assert all(len(row["por_semilla"]) == 2 for row in resultado["rows"])


def test_filas_busqueda_trae_semillas_ensamble_y_pre(monkeypatch):
    from sinca.train import koopman_hp

    _puntaje_por_valor_hp(monkeypatch)
    _conteos_por_valor_hp(monkeypatch, {})
    valores = {
        ("x1_sigmoide", 15, 0): 10.0,
        ("x1_sigmoide", 15, 1): 14.0,
        ("x5_sigmoide", 15, 0): 20.0,
        ("x5_sigmoide", 15, 1): 24.0,
    }
    _stub_busqueda_por_semilla(monkeypatch, valores)
    ventana = _ventana_falsa_hp("w", {"train": (0, 9), "valid": (10, 19)})
    test = _ventana_falsa_hp("test", {"train": (0, 9), "test": (10, 19)})
    combos = koopman_hp.combos([1, 5], ["sigmoide"])
    resultado = koopman_hp.search_hp(
        [ventana],
        test,
        {"h": 6, "m": 2, "d": 16},
        combos=combos,
        cortes=(15,),
        semillas=[0, 1],
    )
    slugs = ["s0", "s1", "s2", "s3", "s4", "s5"]
    filas = koopman_hp._filas_busqueda(resultado, [ventana, test], slugs)

    sel = filas[
        (filas["ventana"] == "w")
        & (filas["combo"] == "x1_sigmoide")
        & (filas["corte"] == 15)
        & (filas["variante"] == "aprendida")
    ]
    assert sorted(sel["semilla"].unique().tolist()) == [-1, 0, 1]
    ensamble = sel[sel["semilla"] == -1]["s0"].iloc[0]
    sem0 = sel[sel["semilla"] == 0]["s0"].iloc[0]
    sem1 = sel[sel["semilla"] == 1]["s0"].iloc[0]
    assert ensamble == pytest.approx(12.0)
    assert ensamble == pytest.approx((sem0 + sem1) / 2.0)

    pre = filas[filas["variante"] == "pre"]
    bloques = pre.groupby(["ventana", "tramo", "semilla"]).size()
    assert len(bloques) == 4  # 2 ventanas x 2 semillas
    assert all(n == 10 for n in bloques)
    assert sorted(pre["semilla"].unique().tolist()) == [0, 1]
    assert pre["combo"].isna().all() and pre["corte"].isna().all()


def test_search_conteo_78_entrenamientos_y_13_precalentados(monkeypatch):
    pytest.importorskip("torch")
    import dataclasses

    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "decoder": "lineal",
        "aumentado": False,
        "w_lin_base": 1.0,
    }
    ventanas = [
        dataclasses.replace(_ventana(n=80, train_fin=60), nombre=f"v{i:02d}")
        for i in range(12)
    ]
    test = dataclasses.replace(
        _ventana(n=80, train_fin=60),
        nombre="test",
        tramos={"train": (0, 60), "test": (61, 79)},
    )
    entrenamientos = {"n": 0}
    precalentados = {"n": 0}
    original_ajustar = koopman_hp.ajustar_hp
    original_calentar = koopman_hp.calentar_hp

    def contar_ajustar(*args, **kwargs):
        entrenamientos["n"] += 1
        return original_ajustar(*args, **kwargs)

    def contar_calentar(*args, **kwargs):
        precalentados["n"] += 1
        return original_calentar(*args, **kwargs)

    monkeypatch.setattr(koopman_hp, "ajustar_hp", contar_ajustar)
    monkeypatch.setattr(koopman_hp, "calentar_hp", contar_calentar)
    resultado = koopman_hp.search_hp(ventanas, test, config, cortes=(1,))
    assert entrenamientos["n"] == 78
    assert precalentados["n"] == 13
    assert len(resultado["rows"]) == 6
    assert resultado["elegida"]["corte"] == 1


def _red_falsa_hp():
    """Red minima para serializar en los conteos del reajuste."""
    import torch
    from torch import nn

    class Falsa(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(2, 2))

    return Falsa()


def _stub_repass(monkeypatch, llamadas: list):
    """`ajustar_hp` falso con redes minimas para contar y serializar."""
    from sinca.train import koopman_hp

    def falso(
        ventana,
        _config,
        _combo,
        seed=0,
        cortes=koopman_hp.CORTES,
        tramo="valid",
        con_redes=False,
    ):
        llamadas.append((ventana.nombre, int(seed), tramo))
        ini, fin = ventana.tramos[tramo]
        arr = np.zeros((fin - ini + 1, 6))
        evaluaciones = {}
        for corte in cortes:
            evaluaciones[int(corte)] = {
                "predicciones": {
                    "aprendida": {tramo: arr},
                    "ridge": {tramo: arr},
                    "pre": {tramo: arr},
                },
                "linealidad": [],
                "error": [],
                "modos": [],
                "red": _red_falsa_hp(),
                "dinamica": koopman_hp.DinamicaHP(4, n2=2, n1=0),
            }
        return {
            "semilla": int(seed),
            "cortes": evaluaciones,
            "historial": [],
            "curva_pre": [],
            "modos_inicio": [],
        }

    monkeypatch.setattr(koopman_hp, "ajustar_hp", falso)


def test_repass_conteo_111_y_120_redes(monkeypatch):
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    llamadas: list = []
    _stub_repass(monkeypatch, llamadas)
    ventanas = [
        _ventana_falsa_hp(f"v{i:02d}", {"train": (0, 9), "valid": (10, 19)})
        for i in range(36)
    ]
    test = _ventana_falsa_hp("test", {"train": (0, 9), "test": (10, 19)})
    config = {"h": 6, "m": 2, "d": 8}
    elegida = {"w_lin_factor": 1, "param_r": "sigmoide", "corte": 45}

    repaso = koopman_hp.repass_hp(ventanas, test, config, elegida)
    assert len(llamadas) == 111
    assert len(repaso["redes"]) == 120
    c45 = [nombre for nombre in repaso["redes"] if nombre.endswith("_c45.pt")]
    assert len(c45) == 111
    assert "v00_s0_c45.pt" in repaso["redes"]
    assert "test_s0_c30.pt" in repaso["redes"]
    assert repaso["arrays"]["aprendida"][("v00", "valid")].shape == (10, 6)
    assert repaso["arrays"]["aprendida"][("test", "test")].shape == (10, 6)

    llamadas.clear()
    otro = koopman_hp.repass_hp(
        ventanas, test, config, {**elegida, "corte": 60}
    )
    assert len(llamadas) == 111
    assert len(otro["redes"]) == 120
    assert len([n for n in otro["redes"] if n.endswith("_c60.pt")]) == 111


def test_repass_semilla_0_reproduce_la_busqueda(monkeypatch):
    pytest.importorskip("torch")
    import dataclasses

    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "decoder": "lineal",
        "aumentado": False,
        "w_lin_base": 1.0,
    }
    ventana = dataclasses.replace(_ventana(n=100, train_fin=70), nombre="w")
    test = dataclasses.replace(
        _ventana(n=100, train_fin=70),
        nombre="test",
        tramos={"train": (0, 70), "test": (71, 99)},
    )
    combo = {"w_lin_factor": 1, "param_r": "sigmoide"}
    busqueda = koopman_hp.search_hp(
        [ventana], test, config, combos=[combo], cortes=(1,)
    )
    repaso = koopman_hp.repass_hp(
        [ventana], test, config, busqueda["elegida"], semillas=1, cortes=(1,)
    )
    esperado = busqueda["candidatos"][("test", "x1_sigmoide", 1)]["aprendida"]
    obtenido = repaso["test_por_semilla"][(0, 1)]
    assert np.allclose(esperado, obtenido, atol=1e-4, equal_nan=True)


# --- Redes guardadas (design 9) -----------------------------------------------
def test_serializar_red_reproduce_la_prediccion_del_corte(monkeypatch):
    pytest.importorskip("torch")
    from sinca.train import aedmd, koopman_hp

    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    config = {
        "h": 6,
        "m": 2,
        "d": 16,
        "decoder": "lineal",
        "aumentado": False,
        "w_lin_base": 1.0,
    }
    v = _ventana()
    ajuste = koopman_hp.ajustar_hp(
        v,
        config,
        {"w_lin_factor": 1, "param_r": "sigmoide"},
        seed=0,
        cortes=(2,),
        con_redes=True,
    )
    corte = ajuste["cortes"][2]
    meta = {
        "ventana": v.nombre,
        "semilla": 0,
        "corte": 2,
        "combo": "x1_sigmoide",
        "aumentado": False,
        "decoder": "lineal",
        "d": 16,
        "h": 6,
        "m": 2,
    }
    datos = koopman_hp.serializar_red(corte["red"], corte["dinamica"], None, meta)
    cargada = koopman_hp.cargar_red(datos)
    assert cargada["meta"] == {**meta, "capas": [512, 256], "dropout": 0.0}
    assert cargada["V"] is None
    A, B = koopman_hp._matriz_y_b(cargada["dinamica"], v)
    ini, fin = v.tramos["valid"]
    pred = aedmd.predict_range_ae(v, cargada["red"], A, B, 6, 2, ini, fin)
    assert np.allclose(
        pred, corte["predicciones"]["aprendida"]["valid"], atol=1e-5, equal_nan=True
    )


def test_serializar_red_con_capas_y_dropout_reproduce_prediccion():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    red = koopman_hp.build_net_hp(
        "mlp", 12, 2, d=64, capas=[128, 64], dropout=0.1
    )
    dinamica = koopman_hp.DinamicaHP(64)
    meta = {
        "ventana": "sintetica",
        "semilla": 0,
        "corte": 1,
        "combo": "x1_sigmoide",
        "aumentado": False,
        "decoder": "mlp",
        "d": 64,
        "h": 12,
        "m": 2,
    }
    x = torch.randn(5, 6 * 12 + 5 * 2)
    red.eval()
    with torch.no_grad():
        esperado = red.decode(red.encode(x))
    datos = koopman_hp.serializar_red(red, dinamica, None, meta)
    cargada = koopman_hp.cargar_red(datos)
    assert cargada["meta"]["capas"] == [128, 64]
    assert cargada["meta"]["dropout"] == 0.1
    assert cargada["red"].capas == [128, 64]
    assert cargada["red"].dropout == 0.1
    with torch.no_grad():
        obtenido = cargada["red"].decode(cargada["red"].encode(x))
    assert torch.allclose(obtenido, esperado, atol=1e-5)


def test_serializar_red_con_dinamica_ridge_reproduce_prediccion(monkeypatch):
    pytest.importorskip("torch")
    import dataclasses

    from sinca.train import aedmd, koopman_hp

    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "capas": [16, 16],
        "decoder": "lineal",
        "aumentado": False,
        "w_lin_base": 1.0,
        "dinamica": "ridge_epoca",
    }
    base = _ventana_ar()
    horas = np.arange(len(base.index), dtype=float)
    calendario = np.column_stack(
        [np.sin(2 * np.pi * horas / 24.0), np.cos(2 * np.pi * horas / 24.0)]
    )
    v = dataclasses.replace(base, c=calendario)
    ajuste = koopman_hp.ajustar_hp(
        v,
        config,
        {"w_lin_factor": 1, "param_r": "sigmoide"},
        seed=0,
        cortes=(2,),
        con_redes=True,
    )
    corte = ajuste["cortes"][2]
    assert isinstance(corte["dinamica"], koopman_hp.DinamicaRidge)
    assert corte["dinamica"].B is not None
    meta = {
        "ventana": v.nombre,
        "semilla": 0,
        "corte": 2,
        "combo": "x1_sigmoide",
        "aumentado": False,
        "decoder": "lineal",
        "d": 8,
        "h": 6,
        "m": 2,
    }
    datos = koopman_hp.serializar_red(corte["red"], corte["dinamica"], None, meta)
    cargada = koopman_hp.cargar_red(datos)
    assert isinstance(cargada["dinamica"], koopman_hp.DinamicaRidge)
    assert np.allclose(
        cargada["dinamica"].A.numpy(),
        corte["dinamica"].A.numpy(),
        atol=0,
    )
    assert np.allclose(
        cargada["dinamica"].B.numpy(),
        corte["dinamica"].B.numpy(),
        atol=0,
    )
    A, B = koopman_hp._matriz_y_b(cargada["dinamica"], v)
    ini, fin = v.tramos["valid"]
    pred = aedmd.predict_range_ae(v, cargada["red"], A, B, 6, 2, ini, fin)
    assert np.allclose(
        pred, corte["predicciones"]["aprendida"]["valid"], atol=1e-5, equal_nan=True
    )


def test_ridge_epoca_con_aumentado_estabiliza_y_reproduce(monkeypatch):
    """Relanzamiento (design 4): `ridge_epoca` + aumentado con `V_r` fijo."""
    pytest.importorskip("torch")
    import torch

    from sinca.train import aedmd, koopman_hp

    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    config = {
        "h": 12,
        "m": 2,
        "d": koopman_hp.D_HP,
        "decoder": "lineal",
        "aumentado": True,
        "w_lin_base": 1.0,
        "dinamica": "ridge_epoca",
    }
    v = _ventana(n=260, train_fin=200)
    ajuste = koopman_hp.ajustar_hp(
        v,
        config,
        {"w_lin_factor": 1, "param_r": "sigmoide"},
        seed=0,
        cortes=(2,),
        con_redes=True,
    )
    corte = ajuste["cortes"][2]
    dinamica = corte["dinamica"]
    assert isinstance(dinamica, koopman_hp.DinamicaRidge)
    assert dinamica.con_aumentado
    assert dinamica.A.shape == (koopman_hp.D_HP, koopman_hp.D_HP)
    eigen = np.linalg.eigvals(dinamica.A.detach().numpy().astype(float))
    assert float(np.abs(eigen).max()) < 1.0

    red = corte["red"]
    assert not any("V" in nombre for nombre, _ in red.named_parameters())
    V = koopman_hp.v_proyeccion(dmdc.train_pairs(v, 12, m=2))
    assert np.allclose(red.V.numpy(), V)
    x = torch.tensor(
        np.asarray(dmdc.train_pairs(v, 12, m=2).x0[:12], dtype=float),
        dtype=torch.float32,
    )
    with torch.no_grad():
        z = red.encode(x)
        fijo = x @ red.V
    assert z.shape[1] == koopman_hp.D_HP
    assert torch.allclose(z[:, : koopman_hp.D_V], fijo, atol=1e-5)

    meta = {
        "ventana": v.nombre,
        "semilla": 0,
        "corte": 2,
        "combo": "x1_sigmoide",
        "aumentado": True,
        "decoder": "lineal",
        "d": koopman_hp.D_HP,
        "h": 12,
        "m": 2,
    }
    datos = koopman_hp.serializar_red(red, dinamica, None, meta)
    cargada = koopman_hp.cargar_red(datos)
    assert cargada["V"] is not None
    assert isinstance(cargada["dinamica"], koopman_hp.DinamicaRidge)
    A, B = koopman_hp._matriz_y_b(cargada["dinamica"], v)
    ini, fin = v.tramos["valid"]
    pred = aedmd.predict_range_ae(v, cargada["red"], A, B, 12, 2, ini, fin)
    assert np.allclose(
        pred, corte["predicciones"]["aprendida"]["valid"], atol=1e-5, equal_nan=True
    )


def test_cargar_red_antigua_sin_capas_ni_dropout_usa_defaults():
    torch = pytest.importorskip("torch")
    import io

    from sinca.train import koopman_hp

    h, m, d = 12, 2, 16
    red = koopman_hp.build_net_hp("mlp", h, m, d=d)
    dinamica = koopman_hp.DinamicaHP(d)
    meta = {
        "ventana": "sintetica",
        "semilla": 0,
        "corte": 1,
        "combo": "x1_sigmoide",
        "aumentado": False,
        "decoder": "mlp",
        "d": d,
        "h": h,
        "m": m,
    }
    datos = koopman_hp.serializar_red(red, dinamica, None, meta)
    doc = torch.load(io.BytesIO(datos), map_location="cpu", weights_only=False)
    doc["meta"].pop("capas")
    doc["meta"].pop("dropout")
    buffer = io.BytesIO()
    torch.save(doc, buffer)
    cargada = koopman_hp.cargar_red(buffer.getvalue())
    assert cargada["red"].capas == [512, 256]
    assert cargada["red"].dropout == 0.0
    assert tuple(cargada["red"].enc[0].weight.shape) == (512, 6 * h + 5 * m)


def test_serializar_red_con_aumentado_guarda_v_y_p(monkeypatch):
    pytest.importorskip("torch")
    from sinca.train import aedmd, koopman_hp

    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    config = {
        "h": 12,
        "m": 2,
        "d": koopman_hp.D_HP,
        "decoder": "lineal",
        "aumentado": True,
        "w_lin_base": 1.0,
    }
    v = _ventana(n=260, train_fin=200)
    ajuste = koopman_hp.ajustar_hp(
        v,
        config,
        {"w_lin_factor": 1, "param_r": "sigmoide"},
        seed=0,
        cortes=(1,),
        con_redes=True,
    )
    corte = ajuste["cortes"][1]
    meta = {
        "ventana": v.nombre,
        "semilla": 0,
        "corte": 1,
        "combo": "x1_sigmoide",
        "aumentado": True,
        "decoder": "lineal",
        "d": koopman_hp.D_HP,
        "h": 12,
        "m": 2,
    }
    datos = koopman_hp.serializar_red(corte["red"], corte["dinamica"], None, meta)
    cargada = koopman_hp.cargar_red(datos)
    assert cargada["V"] is not None
    assert cargada["dinamica"].P.dtype.is_floating_point
    A, B = koopman_hp._matriz_y_b(cargada["dinamica"], v)
    ini, fin = v.tramos["valid"]
    pred = aedmd.predict_range_ae(v, cargada["red"], A, B, 12, 2, ini, fin)
    assert np.allclose(
        pred, corte["predicciones"]["aprendida"]["valid"], atol=1e-5, equal_nan=True
    )




# --- Calibracion Grupo 1 en koopman_hp (design 2, 5 y 9) ------------------------
CAL_FINAL = {"modo": "final", "alpha": 0.02, "control": False}
CAL_APARTAR = {"modo": "apartar"}


def _ventana_bloques(semanas: int = 42):
    """Ventana sintetica con train de `semanas` y bloques apartados."""
    n = (semanas + 2) * 168
    train_fin = semanas * 168 - 1
    v = _ventana(n=n, train_fin=train_fin)
    v.nombre = "bloques"
    v.tramos = {"train": (0, train_fin), "valid": (train_fin + 1, n - 1)}
    return v


def test_pares_sin_bloques_koopman_hp_sin_fuga():
    from sinca.train import calibracion, koopman_hp

    v = _ventana_bloques()
    pares = koopman_hp._pares_sin_bloques(v, 6, 2, CAL_FINAL)
    completos = dmdc.train_pairs(v, 6, m=2)
    assert 0 < len(pares) < len(completos)
    bloques = calibracion.bloques(v, 6)
    base = np.asarray(pares.pos, dtype=int) - 1
    assert bloques.entrenamiento[base].all()
    for b_ini, b_fin in bloques.rangos:
        cruza = (base + 24 >= b_ini) & (base - 6 + 1 <= b_fin)
        assert not cruza.any()


def test_precalentado_ajustar_hp_usan_pares_sin_bloques(monkeypatch):
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    koopman_hp.limpiar_cache_pre()
    v = _ventana_bloques()
    config = {"h": 6, "m": 2, "d": 4, "capas": [8, 8], "calibracion": CAL_FINAL}
    base_cfg = {k: val for k, val in config.items() if k != "calibracion"}
    assert koopman_hp._llave_pre(v, base_cfg, 0) != koopman_hp._llave_pre(v, config, 0)

    pre = koopman_hp._precalentado(v, config, 0)
    bloques = koopman_hp._bloques_hp(v, 6)
    assert bloques.registro["pares_perdidos_pct"] > 0
    base = np.asarray(pre["pares"].pos, dtype=int) - 1
    assert bloques.entrenamiento[base].all()
    assert len(pre["pares"]) < len(dmdc.train_pairs(v, 6, m=2))

    capturados = []

    def fit_falso(red, dinamica, pares, ventana, cfg, epocas, seed, **kwargs):
        capturados.append(pares)
        return {"historial": [], "cortes": {}, "lambda_max": 0.9}

    monkeypatch.setattr(koopman_hp, "fit_hp", fit_falso)
    koopman_hp.ajustar_hp(
        v, config, {"w_lin_factor": 1, "param_r": "sigmoide"}, seed=0, cortes=(1,)
    )
    assert len(capturados) == 1
    base = np.asarray(capturados[0].pos, dtype=int) - 1
    assert bloques.entrenamiento[base].all()


def test_hp_corte_fija_sin_bloques_en_train_modal(monkeypatch):
    """Relanzamiento (design 7): `hp_corte` en `modal` con `fija` y sin bloques."""
    pytest.importorskip("torch")
    from sinca.train import calibracion, koopman_hp

    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    koopman_hp.limpiar_cache_pre()
    koopman_hp.limpiar_cache_v()
    v = _ventana_bloques()
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "capas": [8, 8],
        "fase": "fija",
        "dinamica": "modal",
        "l_lin": "centrada",
        "calibracion": CAL_APARTAR,
    }
    ajuste = koopman_hp.ajustar_hp(
        v, config, {"w_lin_factor": 1, "param_r": "sigmoide"}, seed=0, cortes=(1,)
    )
    filas = ajuste["cortes"][1]["hp_corte"]
    assert len(filas) == 1
    fila = filas[0]
    for campo in (
        "ventana",
        "tramo",
        "semilla",
        "combo",
        "corte",
        "rmse_train",
        "rmse_eval",
        "n_train",
        "n_eval",
        "recortes",
        "rho_ridge",
    ):
        assert campo in fila
    assert fila["tramo"] == "valid"
    assert fila["combo"] == "x1_sigmoide"
    assert fila["corte"] == 1
    assert np.isfinite(fila["rmse_train"]) and np.isfinite(fila["rmse_eval"])
    assert fila["recortes"] == 0
    bloques = calibracion.bloques(v, 6)
    ini_t, fin_t = v.tramos["train"]
    rel = np.arange(0, fin_t - ini_t + 1, koopman_hp.PASO_RMSE_TRAIN)
    en_bloque = np.zeros(len(v.index), dtype=bool)
    for b_ini, b_fin in bloques.rangos:
        en_bloque[b_ini : b_fin + 1] = True
    esperado = int(np.sum(~en_bloque[ini_t + rel]))
    assert 0 < esperado < len(rel)
    assert fila["n_train"] == esperado


def test_hp_corte_fija_ridge_cuenta_solo_filas_fuera_de_bloques(monkeypatch):
    """Relanzamiento (design 7): `hp_corte` en `ridge_epoca` con `fija`."""
    pytest.importorskip("torch")
    from sinca.train import calibracion, koopman_hp

    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    koopman_hp.limpiar_cache_pre()
    koopman_hp.limpiar_cache_v()
    v = _ventana_bloques()
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "capas": [8, 8],
        "fase": "fija",
        "dinamica": "ridge_epoca",
        "l_lin": "centrada",
        "calibracion": CAL_APARTAR,
    }
    ajuste = koopman_hp.ajustar_hp(
        v, config, {"w_lin_factor": 1, "param_r": "sigmoide"}, seed=0, cortes=(1,)
    )
    filas = ajuste["cortes"][1]["hp_corte"]
    assert len(filas) == 1
    fila = filas[0]
    assert np.isfinite(fila["rmse_train"]) and np.isfinite(fila["rmse_eval"])
    assert np.isfinite(fila["rho_ridge"])
    bloques = calibracion.bloques(v, 6)
    ini_t, fin_t = v.tramos["train"]
    rel = np.arange(0, fin_t - ini_t + 1, koopman_hp.PASO_RMSE_TRAIN)
    abs_pos = ini_t + rel
    fuera = np.ones(len(rel), dtype=bool)
    for b_ini, b_fin in bloques.rangos:
        fuera &= ~((abs_pos >= b_ini) & (abs_pos <= b_fin))
    esperado = int(np.sum(fuera))
    assert 0 < esperado < len(rel)
    assert fila["n_train"] == esperado


def test_fija_reconstruccion_instante_t_denormalizado(monkeypatch):
    """Relanzamiento (design 7): reconstruccion = `decode(encode(x))` en t."""
    torch = pytest.importorskip("torch")
    from sinca.train import aedmd, dmd, dmdc, koopman_hp

    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    koopman_hp.limpiar_cache_pre()
    koopman_hp.limpiar_cache_v()
    v = _ventana()
    config = {
        "h": 6,
        "m": 2,
        "d": 8,
        "capas": [8, 8],
        "fase": "fija",
        "dinamica": "modal",
        "l_lin": "centrada",
        "calibracion": CAL_APARTAR,
    }
    ajuste = koopman_hp.ajustar_hp(
        v,
        config,
        {"w_lin_factor": 1, "param_r": "sigmoide"},
        seed=0,
        cortes=(1,),
        con_redes=True,
    )
    corte = ajuste["cortes"][1]
    red = corte["red"]
    ini, fin = v.tramos["valid"]
    lo = aedmd._lo(v, 6, 2, ini)
    states = dmdc.states_in(v, 6, lo, fin, 2)
    mask = dmd.state_mask(states, v.observado[lo : fin + 1])
    x = torch.tensor(np.nan_to_num(states), dtype=torch.float32)
    with torch.no_grad():
        r_z = red.decode(red.encode(x))[:, :6].numpy().astype(float)
    filas = (
        r_z * np.asarray(v.desv, dtype=float)[:6]
        + np.asarray(v.media, dtype=float)[:6]
    )
    esperado = np.full((fin - ini + 1, 6), np.nan)
    esperado[lo - ini :] = np.where(mask[:, None], filas, np.nan)
    rec = corte["reconstruccion"]
    assert rec.shape == esperado.shape
    assert np.allclose(rec, esperado, equal_nan=True)
    assert np.isfinite(rec).any()


def test_pares_sin_bloques_apartar_sin_fuga():
    """Relanzamiento (design 1): `apartar` usa solo los pares fuera de bloques."""
    from sinca.train import calibracion, koopman_hp

    v = _ventana_bloques()
    pares = koopman_hp._pares_sin_bloques(v, 6, 2, CAL_APARTAR)
    completos = dmdc.train_pairs(v, 6, m=2)
    assert 0 < len(pares) < len(completos)
    bloques = calibracion.bloques(v, 6)
    base = np.asarray(pares.pos, dtype=int) - 1
    assert bloques.entrenamiento[base].all()
    for b_ini, b_fin in bloques.rangos:
        cruza = (base + 24 >= b_ini) & (base - 6 + 1 <= b_fin)
        assert not cruza.any()


def test_sin_apartar_koopman_hp_usa_todos_los_pares():
    """Sin `calibracion` los pares del train no cambian (design 1 y 11)."""
    from sinca.train import koopman_hp

    v = _ventana_bloques()
    completos = dmdc.train_pairs(v, 6, m=2)
    pares = koopman_hp._pares_sin_bloques(v, 6, 2, None)
    assert len(pares) == len(completos)
    assert np.array_equal(pares.pos, completos.pos)
    assert np.allclose(pares.x0, completos.x0)
    assert np.allclose(pares.x1, completos.x1)


def test_koopman_hp_apartar_sin_fuga_y_sin_calibrar(monkeypatch):
    """`apartar` aparta los bloques y deja la prediccion cruda de la red."""
    pytest.importorskip("torch")
    from sinca.train import aedmd, koopman_hp

    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    koopman_hp.limpiar_cache_pre()
    v = _ventana_bloques()
    config = {"h": 6, "m": 2, "d": 4, "capas": [8, 8], "calibracion": CAL_APARTAR}
    pre = koopman_hp._precalentado(v, config, 0)
    bloques = koopman_hp._bloques_hp(v, 6)
    base = np.asarray(pre["pares"].pos, dtype=int) - 1
    assert bloques.entrenamiento[base].all()
    assert len(pre["pares"]) < len(dmdc.train_pairs(v, 6, m=2))

    ajuste = koopman_hp.ajustar_hp(
        v,
        config,
        {"w_lin_factor": 1, "param_r": "sigmoide"},
        seed=0,
        cortes=(1,),
        con_redes=True,
    )
    corte = ajuste["cortes"][1]
    assert corte["calibracion"] is None
    assert "sin_calibrar" not in corte["predicciones"]
    A, B = koopman_hp._matriz_y_b(corte["dinamica"], v)
    ini, fin = v.tramos["valid"]
    cruda = aedmd.predict_range_ae(v, corte["red"], A, B, 6, 2, ini, fin)
    assert np.allclose(
        corte["predicciones"]["aprendida"]["valid"], cruda, equal_nan=True
    )


def test_koopman_hp_sin_calibracion_defaults_identicos(monkeypatch):
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    v = _ventana(n=200, train_fin=140)
    base = {"h": 6, "m": 2, "d": 8, "capas": [16, 16], "w_lin_base": 1.0}
    combo = {"w_lin_factor": 1, "param_r": "sigmoide"}
    sin = koopman_hp.ajustar_hp(
        v, base, combo, seed=0, cortes=(1,), con_redes=True
    )
    koopman_hp.limpiar_cache_pre()
    con = koopman_hp.ajustar_hp(
        v, {**base, "calibracion": None}, combo, seed=0, cortes=(1,), con_redes=True
    )
    assert sin["cortes"][1]["calibracion"] is None
    assert "sin_calibrar" not in sin["cortes"][1]["predicciones"]
    assert "sin_calibrar" not in con["cortes"][1]["predicciones"]
    for clave in ("aprendida", "ridge", "pre"):
        np.testing.assert_allclose(
            sin["cortes"][1]["predicciones"][clave]["valid"],
            con["cortes"][1]["predicciones"][clave]["valid"],
            equal_nan=True,
        )
    for fila_a, fila_b in zip(sin["historial"], con["historial"]):
        assert fila_a == pytest.approx(fila_b)
    for nombre, valor in sin["cortes"][1]["red"].state_dict().items():
        assert float(
            (valor - con["cortes"][1]["red"].state_dict()[nombre]).abs().max()
        ) < 1e-6


def test_calibrar_corte_valor_a_mano(monkeypatch):
    from sinca.train import calibracion, config, koopman_hp

    v = _ventana_bloques()
    bloques = calibracion.bloques(v, 6)

    def falso(ventana, red, A, B, h, m, ini, fin, filas):
        rel = np.asarray(filas, dtype=int)
        return 2.0 * np.asarray(ventana.target, dtype=float)[ini + rel] + 1.0

    monkeypatch.setattr(koopman_hp, "predecir_filas_hp", falso)
    salida = []
    datos = koopman_hp._calibrar_corte(
        v, None, None, None, 6, 2, bloques, 0.02, semilla=1, salida=salida
    )
    esperado_n = sum(
        int(np.sum(bloques.calibracion[ini : fin + 1]))
        for ini, fin in bloques.rangos
    )
    assert esperado_n > 0
    for s in range(6):
        assert datos["a"][s] == pytest.approx(-0.5, abs=1e-9)
        assert datos["b"][s] == pytest.approx(0.5, abs=1e-9)
        assert datos["n"][s] == esperado_n
    assert len(salida) == 1
    tabla = salida[0]
    assert list(tabla.columns) == [
        "ventana",
        "semilla",
        "serie",
        "timestamp",
        "y_true",
        "y_pred",
    ]
    assert set(tabla["semilla"]) == {1}
    assert set(tabla["ventana"]) == {v.nombre}
    for slug in config.ALL_SERIES:
        sub = tabla[tabla["serie"] == slug]
        assert len(sub) == esperado_n
        assert np.allclose(sub["y_pred"], 2.0 * sub["y_true"] + 1.0)


def test_evaluar_corte_con_calibracion_final_difiere_y_guarda_ab():
    pytest.importorskip("torch")
    from sinca.train import aedmd, koopman_hp

    v = _ventana_bloques()
    config = {
        "h": 6,
        "m": 2,
        "d": 2,
        "calibracion": dict(CAL_FINAL),
    }
    pares = koopman_hp._pares_sin_bloques(v, 6, 2, CAL_FINAL)
    A = np.diag([0.5, 0.5])
    red = _NetFalso()
    pre = {"pre": {"red": red, "A": A, "B": None}, "red": red, "A": A, "B": None}
    dinamica = koopman_hp.DinamicaRidge(2, A_init=A, B_init=None)
    resultado = koopman_hp.evaluar_corte(
        v, red, dinamica, pre, pares, config, tramo="valid", semilla=0, corte=1
    )
    datos = resultado["calibracion"]
    assert datos is not None
    for s in range(6):
        assert np.isfinite(datos["a"][s]) and np.isfinite(datos["b"][s])
        assert datos["n"][s] > 0
    assert "sin_calibrar" in resultado["predicciones"]
    ini, fin = v.tramos["valid"]
    crudo = resultado["predicciones"]["sin_calibrar"]["valid"]
    crudo_esperado = aedmd.predict_range_ae(v, red, A, None, 6, 2, ini, fin)
    assert np.allclose(crudo, crudo_esperado, equal_nan=True)
    calibrada = resultado["predicciones"]["aprendida"]["valid"]
    for s in range(6):
        esperada = np.maximum(0.0, datos["a"][s] + datos["b"][s] * crudo[:, s])
        assert np.allclose(calibrada[:, s], esperada, equal_nan=True)
    assert not np.allclose(calibrada, crudo, equal_nan=True)


# --- Calibracion Grupo 2 en koopman_hp (design 6 y 7) -------------------------
CAL_EPOCA = {"modo": "epoca", "alpha": 0.02, "control": False}
CAL_EPOCA_CTL = {"modo": "epoca", "alpha": 0.02, "control": True}


def _ventana_bloques_gec(semanas: int = 10):
    """Como `_ventana_bloques` con fechas dentro de la temporada GEC."""
    import dataclasses

    v = _ventana_bloques(semanas)
    index = pd.date_range(
        pd.Timestamp("2025-04-01", tz=TZ), periods=len(v.index), freq="h"
    )
    return dataclasses.replace(v, index=index)


def _ajuste_base_epoca(v, config: dict, param_r: str = "sigmoide"):
    """Precalentado y dinamica modal con los pares sin bloques (modo epoca)."""
    import copy

    from sinca.train import koopman_hp

    pares = koopman_hp._pares_sin_bloques(
        v, int(config["h"]), int(config["m"]), config.get("calibracion")
    )
    red, _curva = koopman_hp.calentar_hp(pares, v, config, seed=0, epocas=1)
    pre = koopman_hp.iniciar_hp(red, pares, config)
    modal = pre["modal"]
    red = copy.deepcopy(pre["red"])
    dinamica = koopman_hp.DinamicaHP(
        int(np.asarray(modal["P"]).shape[0]),
        n2=modal["n2"],
        n1=modal["n1"],
        param_r=param_r,
        con_aumentado=bool(config.get("aumentado", False)),
        P_init=modal["P"],
        B_init=pre["B_r"],
        r_init=modal["r"],
        theta_init=modal["theta"],
    )
    return pares, red, dinamica, pre


def test_tensores_fit_epoca_trae_y_cal_y_pesos():
    from sinca.train import calibracion, koopman_hp

    v = _ventana_bloques_gec(10)
    config = {"h": 6, "m": 2, "d": 4, "calibracion": CAL_EPOCA}
    pares = koopman_hp._pares_sin_bloques(v, 6, 2, CAL_EPOCA)
    datos = koopman_hp._tensores_fit(pares, v, config)
    t = np.asarray(pares.pos, dtype=int) - 1
    target = np.asarray(v.target, dtype=float)
    esperado = target[t + 24][:, :6]
    assert np.allclose(datos["y_cal"], esperado, equal_nan=True)
    umbrales = np.asarray(v.umbrales, dtype=float)[:6]
    pesos = 1.0 + calibracion.ALPHA * np.maximum(0.0, esperado - umbrales)
    assert np.allclose(datos["pesos_cal"], pesos, equal_nan=True)
    assert set(datos["mascara_cal"]) <= {False, True}
    assert datos["mascara_cal"].any()
    base = koopman_hp._tensores_fit(pares, v, {"h": 6, "m": 2, "d": 4})
    assert "y_cal" not in base and "pesos_cal" not in base


def test_perdida_cal_valor_a_mano():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    torch.manual_seed(0)
    n, k = 4, 3
    pred = torch.randn(n, k, 6, dtype=torch.float32)
    y_cal = torch.randn(n, 6, dtype=torch.float32)
    w_cal = torch.ones(n, 6, dtype=torch.float32)
    suma = np.array([1.0, 1.0, 1.0])
    sigma = torch.tensor([2.0, 1.0, 0.5, 3.0, 1.5, 2.5], dtype=torch.float32)
    media = torch.tensor([0.1, -0.2, 0.3, 0.0, 0.5, -0.1], dtype=torch.float32)
    g_t = torch.tensor([[1.0], [0.0], [1.0], [1.0]], dtype=torch.float32)
    z_cal = torch.randn(n, 6, dtype=torch.float32)
    mascara = torch.tensor([1.0, 1.0, 0.0, 1.0], dtype=torch.float32)
    ceros = torch.zeros(6)
    unos = torch.ones(6)
    obtenido = koopman_hp.perdida_cal(
        pred,
        y_cal,
        w_cal,
        mascara,
        sigma,
        media,
        g_t,
        z_cal,
        ceros,
        unos,
        ceros,
    )
    yhat = pred.mean(dim=1).numpy() * sigma.numpy() + media.numpy()
    error = ((y_cal.numpy() - yhat) / sigma.numpy()) ** 2
    sel = mascara.numpy()[:, None]
    esperado = float(
        np.mean((error * sel).sum(axis=0) / np.maximum(sel.sum(axis=0), 1.0))
    )
    assert float(obtenido) == pytest.approx(esperado, rel=1e-5)
    assert np.isfinite(float(obtenido))


def test_fit_hp_sin_calibracion_regresion():
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    v = _ventana(n=200, train_fin=140)
    base = {"h": 6, "m": 2, "d": 4, "capas": [8, 8]}
    pares_a, red_a, din_a, _ = _ajuste_base(v, base)
    pares_b = dmdc.train_pairs(v, 6, m=2)
    red_b, _curva = koopman_hp.calentar_hp(pares_b, v, base, seed=0, epocas=2)
    pre_b = koopman_hp.iniciar_hp(red_b, pares_b, base)
    modal = pre_b["modal"]
    din_b = koopman_hp.DinamicaHP(
        int(np.asarray(modal["P"]).shape[0]),
        n2=modal["n2"],
        n1=modal["n1"],
        param_r="sigmoide",
        P_init=modal["P"],
        B_init=pre_b["B_r"],
        r_init=modal["r"],
        theta_init=modal["theta"],
    )
    import copy

    red_b = copy.deepcopy(pre_b["red"])
    sin = koopman_hp.fit_hp(red_a, din_a, pares_a, v, base, 2, 0, cortes=(2,))
    con = koopman_hp.fit_hp(
        red_b, din_b, pares_b, v, {**base, "calibracion": None}, 2, 0, cortes=(2,)
    )
    for fila_sin, fila_con in zip(sin["historial"], con["historial"]):
        assert set(fila_sin) == set(fila_con)
        for clave, valor in fila_sin.items():
            assert valor == pytest.approx(fila_con[clave])
    for nombre, valor in sin["net"].state_dict().items():
        assert float((valor - con["net"].state_dict()[nombre]).abs().max()) < 1e-6


def test_fit_hp_epoca_abe_sin_gradiente_y_perdida_finita(monkeypatch):
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    v = _ventana_bloques_gec(10)
    config = {"h": 6, "m": 2, "d": 4, "capas": [8, 8], "calibracion": CAL_EPOCA}
    pares, red, dinamica, _pre = _ajuste_base_epoca(v, config)
    vistos = {}
    original_cal = koopman_hp.perdida_cal

    def capturar(*args, **kwargs):
        a, b, c = args[-3], args[-2], args[-1]
        vistos.setdefault("abc", []).append((a, b, c))
        return original_cal(*args, **kwargs)

    monkeypatch.setattr(koopman_hp, "perdida_cal", capturar)
    parametros = []
    original_opt = koopman_hp._optimizador_hp

    def espia(red_arg, params_din, weight_decay=0.0):
        parametros.append((red_arg, list(params_din)))
        return original_opt(red_arg, params_din, weight_decay)

    monkeypatch.setattr(koopman_hp, "_optimizador_hp", espia)
    net_inicial = {
        k: v.clone() for k, v in red.state_dict().items()
    }
    ajuste = koopman_hp.fit_hp(
        red, dinamica, pares, v, config, 2, 0, w_lin=1.0, cortes=()
    )
    assert len(parametros) == 1
    red_arg, params_din = parametros[0]
    ids_red = {id(p) for p in red_arg.parameters()}
    ids_din = {id(p) for p in params_din}
    for a, b, c in vistos["abc"]:
        for tensor in (a, b, c):
            assert not tensor.requires_grad
    assert ids_red.isdisjoint(ids_din)
    historial = ajuste["historial"]
    assert len(historial) == 2
    for fila in historial:
        assert np.isfinite(fila["cal"]) and fila["cal"] >= 0
        assert fila["pred"] is None
        assert fila["a"] == [0.0] * 6
        assert fila["b"] == [1.0] * 6
        assert fila["c"] == [0.0] * 6
    cambio = sum(
        float((valor - net_inicial[nombre]).abs().max())
        for nombre, valor in ajuste["net"].state_dict().items()
    )
    assert cambio > 0


def test_calibrar_epoca_predice_bloques_y_ajusta_v241(monkeypatch):
    from sinca.train import calibracion, gec, koopman_hp

    v = _ventana_bloques_gec(10)
    bloques = calibracion.bloques(v, 6)
    rangos = []

    def falso(ventana, red, A, B, h, m, ini, fin, filas):
        rangos.append((ini, fin))
        rel = np.asarray(filas, dtype=int)
        return np.tile(
            (ini + rel).astype(float)[:, None], (1, 6)
        )

    monkeypatch.setattr(koopman_hp, "predecir_filas_hp", falso)
    vistos = []

    def ajustar(y, yhat, x_t, umbral, mask_gec, alpha=calibracion.ALPHA):
        vistos.append(
            (
                np.asarray(y).shape,
                np.asarray(yhat).copy(),
                np.asarray(x_t).copy(),
                np.asarray(mask_gec).copy(),
                float(alpha),
            )
        )
        return -1.0, 1.5, 0.25

    monkeypatch.setattr(calibracion, "ajustar_v241", ajustar)
    xt = calibracion.media_movil_24h(v.raw)[:, :6]
    g = gec.zone_mask(v.index)
    datos = koopman_hp._calibrar_epoca(
        v, object(), None, None, 6, 2, bloques, 0.02, xt, g
    )
    assert rangos == list(bloques.rangos)
    total = int(bloques.calibracion.sum())
    esperado_yhat = np.concatenate(
        [
            (ini + np.arange(fin - ini + 1, dtype=int))[
                bloques.calibracion[ini : fin + 1]
            ].astype(float)
            for ini, fin in bloques.rangos
        ]
    )
    esperado_xt = np.concatenate(
        [
            xt[ini : fin + 1][bloques.calibracion[ini : fin + 1]]
            for ini, fin in bloques.rangos
        ],
        axis=0,
    )
    esperado_g = np.concatenate(
        [
            g[ini : fin + 1][bloques.calibracion[ini : fin + 1]]
            for ini, fin in bloques.rangos
        ]
    )
    assert esperado_g.any()
    assert len(vistos) == 6
    for s, (forma, yhat, x_t, mask_gec, alpha) in enumerate(vistos):
        assert forma == (total,)
        assert yhat == pytest.approx(esperado_yhat)
        assert x_t == pytest.approx(esperado_xt[:, s])
        assert np.array_equal(mask_gec, esperado_g)
        assert alpha == pytest.approx(0.02)
    assert datos["a"] == [-1.0] * 6
    assert datos["b"] == [1.5] * 6
    assert datos["c"] == [0.25] * 6
    assert all(n == total for n in datos["n"])

    monkeypatch.setattr(
        calibracion,
        "ajustar_v241",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no llama")),
    )
    control = koopman_hp._calibrar_epoca(
        v, object(), None, None, 6, 2, bloques, 0.02, xt, g, control=True
    )
    assert control["a"] == [0.0] * 6
    assert control["b"] == [1.0] * 6
    assert control["c"] == [0.0] * 6


def test_fit_hp_epoca_identidad_cortes_y_trio_por_epoca(monkeypatch):
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    v = _ventana_bloques_gec(10)
    config = {"h": 6, "m": 2, "d": 4, "capas": [8, 8], "calibracion": CAL_EPOCA}
    pares, red, dinamica, _pre = _ajuste_base_epoca(v, config)
    monkeypatch.setattr(
        koopman_hp,
        "_calibrar_epoca",
        lambda *a, **k: {
            "a": [-1.0] * 6,
            "b": [1.5] * 6,
            "c": [0.2] * 6,
            "n": [10] * 6,
        },
    )
    capturas = {}

    def en_corte(epoca, red_corte, din_corte, cal_epoca=None):
        capturas[int(epoca)] = cal_epoca
        return {"red": red_corte, "dinamica": din_corte, "calibracion": cal_epoca}

    ajuste = koopman_hp.fit_hp(
        red,
        dinamica,
        pares,
        v,
        config,
        5,
        0,
        cortes=(1, 2, 3, 4, 5),
        en_corte=en_corte,
    )
    historial = ajuste["historial"]
    for fila in historial[:3]:
        assert fila["a"] == [0.0] * 6
        assert fila["b"] == [1.0] * 6
        assert fila["c"] == [0.0] * 6
        assert fila["n"] == [10] * 6
    assert historial[3]["a"] == pytest.approx([-0.3] * 6)
    assert historial[3]["b"] == pytest.approx([1.15] * 6)
    assert historial[3]["c"] == pytest.approx([0.06] * 6)
    assert historial[4]["a"] == pytest.approx([-0.51] * 6)
    assert historial[4]["b"] == pytest.approx([1.255] * 6)
    assert historial[4]["c"] == pytest.approx([0.102] * 6)
    for epoca in range(1, 6):
        trio = capturas[epoca]
        fila = historial[epoca - 1]
        assert trio["a"] == pytest.approx(fila["a"])
        assert trio["b"] == pytest.approx(fila["b"])
        assert trio["c"] == pytest.approx(fila["c"])
        assert trio["n"] == fila["n"]
        assert trio["epoca"] == epoca


def test_fit_hp_epoca_cotas_abc(monkeypatch):
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    v = _ventana_bloques_gec(10)
    config = {"h": 6, "m": 2, "d": 4, "capas": [8, 8], "calibracion": CAL_EPOCA}
    pares, red, dinamica, _pre = _ajuste_base_epoca(v, config)
    monkeypatch.setattr(
        koopman_hp,
        "_calibrar_epoca",
        lambda *a, **k: {
            "a": [-5.0] * 6,
            "b": [5.0] * 6,
            "c": [5.0] * 6,
            "n": [10] * 6,
        },
    )
    ajuste = koopman_hp.fit_hp(
        red, dinamica, pares, v, config, 4, 0, cortes=()
    )
    ultima = ajuste["historial"][-1]
    assert all(v <= 0.0 for v in ultima["a"])
    assert all(1.0 <= v <= 2.0 for v in ultima["b"])
    assert all(v >= 0.0 for v in ultima["c"])
    assert ultima["a"] == pytest.approx([-1.5] * 6)
    assert ultima["b"] == pytest.approx([2.0] * 6)
    assert ultima["c"] == pytest.approx([1.5] * 6)


def test_ajustar_hp_epoca_ridge_corte_5_trio_y_evaluacion(monkeypatch):
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    v = _ventana_bloques_gec(10)
    config = {
        "h": 6,
        "m": 2,
        "d": 4,
        "capas": [8, 8],
        "dinamica": "ridge_epoca",
        "w_lin_base": 1.0,
        "calibracion": CAL_EPOCA,
    }
    monkeypatch.setattr(
        koopman_hp,
        "_calibrar_epoca",
        lambda *a, **k: {
            "a": [-1.0] * 6,
            "b": [1.5] * 6,
            "c": [0.2] * 6,
            "n": [10] * 6,
        },
    )
    combo = {"w_lin_factor": 1, "param_r": "sigmoide"}
    ajuste = koopman_hp.ajustar_hp(
        v, config, combo, seed=0, cortes=(5,), con_redes=True
    )
    corte = ajuste["cortes"][5]
    assert isinstance(corte["dinamica"], koopman_hp.DinamicaRidge)
    datos = corte["calibracion"]
    assert datos["epoca"] == 5
    assert datos["a"] == pytest.approx([-0.51] * 6)
    assert datos["b"] == pytest.approx([1.255] * 6)
    assert datos["c"] == pytest.approx([0.102] * 6)
    assert datos["n"] == [10] * 6
    crudo = corte["predicciones"]["sin_calibrar"]["valid"]
    calibrada = corte["predicciones"]["aprendida"]["valid"]
    assert not np.allclose(calibrada, crudo, equal_nan=True)
    assert "red" in corte and "dinamica" in corte


def test_fit_hp_epoca_control_identidad_y_misma_perdida_epoca_1(monkeypatch):
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    v = _ventana_bloques_gec(10)
    base = {"h": 6, "m": 2, "d": 4, "capas": [8, 8]}
    cfg_ep = {**base, "calibracion": CAL_EPOCA}
    cfg_ctl = {**base, "calibracion": CAL_EPOCA_CTL}
    monkeypatch.setattr(
        koopman_hp,
        "_calibrar_epoca",
        lambda *a, **k: {
            "a": [-1.0] * 6,
            "b": [1.5] * 6,
            "c": [0.2] * 6,
            "n": [10] * 6,
        },
    )
    pares_a, red_a, din_a, _ = _ajuste_base_epoca(v, cfg_ep)
    pares_b, red_b, din_b, _ = _ajuste_base_epoca(v, cfg_ctl)
    aux = koopman_hp.fit_hp(
        red_a, din_a, pares_a, v, cfg_ep, 4, 3, cortes=()
    )
    ctl = koopman_hp.fit_hp(
        red_b, din_b, pares_b, v, cfg_ctl, 4, 3, cortes=()
    )
    hist_ep = aux["historial"]
    hist_ctl = ctl["historial"]
    assert hist_ep[0]["a"] == [0.0] * 6
    assert hist_ep[0]["b"] == [1.0] * 6
    assert hist_ep[0]["c"] == [0.0] * 6
    assert hist_ep[0]["cal"] == pytest.approx(hist_ctl[0]["cal"])
    assert hist_ep[0]["rec"] == pytest.approx(hist_ctl[0]["rec"])
    for fila in hist_ctl:
        assert fila["a"] == [0.0] * 6
        assert fila["b"] == [1.0] * 6
        assert fila["c"] == [0.0] * 6
    assert hist_ep[3]["a"] == pytest.approx([-0.3] * 6)
    assert hist_ep[3]["b"] == pytest.approx([1.15] * 6)
    assert hist_ep[3]["c"] == pytest.approx([0.06] * 6)
