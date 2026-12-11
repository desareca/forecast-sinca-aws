"""Tests del modelo `koopman` (D55)."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from sinca.train import dmdc, zona_frame

TZ = "America/Santiago"
UMBRAL6 = np.array([50.0, 150.0, 50.0, 150.0, 50.0, 150.0])


def _ventana(
    n: int = 200,
    train_fin: int = 140,
    con_meteo: bool = True,
    con_calendario: bool = False,
    nombre: str = "sintetica",
):
    """Ventana sintetica `[MP 6 ; meteo 5 ; calendario 6]` con tramo train."""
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
    if con_calendario:
        from sinca.features.build import CALENDARIO_COLS

        c = np.random.default_rng(2).standard_normal((n, len(CALENDARIO_COLS)))
    else:
        c = None
    return zona_frame.Ventana(
        nombre=nombre,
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
        c=c,
    )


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
    h, m, d = 12, 2, 4
    net = koopman.build_net_koopman("gru", h, m, d)
    assert net.pasos == 2
    x = torch.randn(2, 6 * h + 5 * m)
    mp, met = aedmd._canales(x, h, m)
    # Mas antigua primero y bloques de 6 h: el ultimo bloque es t-5..t y la hora
    # `t` queda al final del bloque de cada serie.
    bloques = torch.flip(mp, dims=(-1,)).reshape(2, 6, 2, 6).permute(0, 2, 1, 3)
    bloques = bloques.reshape(2, 2, 36)
    for serie in range(6):
        assert torch.allclose(bloques[:, -1, serie * 6 + 5], mp[:, serie, 0])
    salida, _ = net.gru(net.mp_bloque(bloques))
    esperado = net.enc(
        torch.cat([salida[:, -1], net.met(met.reshape(len(x), -1))], dim=1)
    )
    assert torch.allclose(net.encode(x), esperado, atol=1e-6)


def test_gru_usa_24_bloques_de_6_horas():
    torch = pytest.importorskip("torch")
    from sinca.train import aedmd, koopman

    torch.manual_seed(0)
    h, m, d = 144, 3, 8
    net = koopman.build_net_koopman("gru", h, m, d)
    assert net.pasos == 24
    assert net.mp_bloque[0].in_features == 36
    assert net.gru.input_size == 32
    assert net.gru.hidden_size == 64
    x = torch.randn(2, 6 * h + 5 * m)
    mp, met = aedmd._canales(x, h, m)
    bloques = torch.flip(mp, dims=(-1,)).reshape(2, 6, 24, 6).permute(0, 2, 1, 3)
    bloques = bloques.reshape(2, 24, 36)
    for serie in range(6):
        assert torch.allclose(bloques[:, -1, serie * 6 + 5], mp[:, serie, 0])
    salida, _ = net.gru(net.mp_bloque(bloques))
    esperado = net.enc(
        torch.cat([salida[:, -1], net.met(met.reshape(len(x), -1))], dim=1)
    )
    assert torch.allclose(net.encode(x), esperado, atol=1e-6)


def test_gru_usa_las_horas_25_a_144():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman

    torch.manual_seed(0)
    h, m, d = 144, 2, 8
    net = koopman.build_net_koopman("gru", h, m, d)
    x = torch.randn(1, 6 * h + 5 * m)
    x2 = x.clone()
    # Cambia solo las horas 25 a 144 (posiciones 24*6 en adelante): la GRU las
    # recorre en los primeros bloques, asi que el `encode` cambia.
    x2[:, 24 * 6 : 6 * h] = torch.randn(1, (h - 24) * 6)
    assert not torch.allclose(x, x2)
    assert not torch.allclose(net.encode(x), net.encode(x2), atol=1e-6)


def test_mlp_sin_cambios():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman

    h, m, d = 144, 3, 8
    torch.manual_seed(0)
    net = koopman.build_net_koopman("mlp", h, m, d)
    torch.manual_seed(1)
    x = torch.randn(2, 6 * h + 5 * m)
    z = net.encode(x)
    assert z.shape == (2, d)
    # Misma red con la misma semilla: misma salida.
    torch.manual_seed(0)
    otra = koopman.build_net_koopman("mlp", h, m, d)
    assert torch.allclose(z, otra.encode(x), atol=1e-6)
    # La MLP sigue leyendo el estado completo: la hora 144 tambien pesa.
    x2 = x.clone()
    x2[:, 6 * h - 6 : 6 * h] = torch.randn(2, 6)
    assert not torch.allclose(net.encode(x), net.encode(x2), atol=1e-6)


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


# --- Precalentado (design 4) ---------------------------------------------------
def _config(d: int = 4, h: int = 6, m: int = 2) -> dict:
    return {"encoder": "mlp", "h": h, "m": m, "d": d}


def test_calentar_ae_baja_lrec():
    pytest.importorskip("torch")
    from sinca.train import koopman

    v = _ventana()
    config = _config()
    pares = dmdc.train_pairs(v, config["h"], m=config["m"])
    _net, historial, curvas = koopman.calentar_ae(pares, v, config, 5, seed=0)
    assert len(historial) == 5 and curvas == []
    assert historial[-1] < historial[0]


def test_calentar_ae_determinista():
    pytest.importorskip("torch")
    from sinca.train import koopman

    v = _ventana()
    config = _config()
    pares = dmdc.train_pairs(v, config["h"], m=config["m"])
    net1, hist1, _ = koopman.calentar_ae(pares, v, config, 3, seed=7)
    net2, hist2, _ = koopman.calentar_ae(pares, v, config, 3, seed=7)
    assert hist1 == hist2
    for (clave, valor), (clave2, valor2) in zip(
        net1.state_dict().items(), net2.state_dict().items()
    ):
        assert clave == clave2
        assert np.allclose(valor.numpy(), valor2.numpy())


def test_calentar_ae_curva_cada_cinco_con_epoca_0():
    pytest.importorskip("torch")
    from sinca.train import koopman

    v = _ventana()
    config = _config()
    pares = dmdc.train_pairs(v, config["h"], m=config["m"])
    _net, _hist, curvas = koopman.calentar_ae(pares, v, config, 12, seed=0, curva=True)
    assert [punto["epoca"] for punto in curvas] == [0, 5, 10]
    assert all(np.isfinite(punto["rec"]) for punto in curvas)


# --- Inicio modal (design 4) ---------------------------------------------------
def _bloque(r: float, theta: float) -> np.ndarray:
    cos, sin = np.cos(theta), np.sin(theta)
    return np.array([[r * cos, -r * sin], [r * sin, r * cos]])


def test_iniciar_modal_ap_igual_pm():
    from sinca.train import koopman

    A = np.zeros((3, 3))
    A[:2, :2] = _bloque(0.8, 0.5)
    A[2, 2] = 0.5
    inicio = koopman.iniciar_modal(A)
    assert np.allclose(A @ inicio["P"], inicio["P"] @ inicio["M"], atol=1e-8)
    assert inicio["n2"] == 1 and inicio["n1"] == 1
    assert np.allclose(inicio["M"][:2, :2], _bloque(0.8, 0.5))
    assert inicio["M"][2, 2] == pytest.approx(0.5)


def test_iniciar_modal_recorta_modulo_uno():
    from sinca.train import koopman

    inicio = koopman.iniciar_modal(_bloque(1.02, 0.7))
    assert inicio["r"][0] == pytest.approx(0.999)
    assert inicio["theta"][0] == pytest.approx(0.7)


def test_iniciar_modal_cuenta_reales_negativos():
    from sinca.train import koopman

    A = np.zeros((3, 3))
    A[:2, :2] = _bloque(0.8, 0.5)
    A[2, 2] = -0.2
    inicio = koopman.iniciar_modal(A)
    assert inicio["negativos"] == 1
    assert inicio["max_negativo"] == pytest.approx(0.2)
    assert inicio["r"][-1] == pytest.approx(1e-3)


def test_iniciar_modal_ordena_por_modulo():
    from sinca.train import koopman

    A = np.diag([0.3, 0.9, 0.6])
    inicio = koopman.iniciar_modal(A)
    assert np.all(np.diff(inicio["r"]) <= 0)
    assert inicio["r"] == pytest.approx([0.9, 0.6, 0.3])


def test_absorber_no_cambia_la_funcion():
    torch = pytest.importorskip("torch")
    from sinca.train import aedmd, koopman

    torch.manual_seed(0)
    h, m, d = 6, 2, 4
    net = koopman.build_net_koopman("mlp", h, m, d)
    x = torch.randn(5, 6 * h + 5 * m)
    P = np.eye(d) * 2 + np.random.default_rng(1).standard_normal((d, d))
    with torch.no_grad():
        z0 = net.encode(x).numpy().astype(float)
        out0 = net.decode(torch.tensor(z0, dtype=torch.float32)).numpy().astype(float)
    koopman.absorber(net, P)
    with torch.no_grad():
        z1 = net.encode(x).numpy().astype(float)
        out1 = net.decode(torch.tensor(z1, dtype=torch.float32)).numpy().astype(float)
    inv = np.linalg.inv(P)
    assert np.allclose(z1, z0 @ inv.T, atol=1e-4)
    assert np.allclose(out1, out0, atol=1e-4)

    # El rollout con M decodifica igual que el rollout con A_r.
    A_r = P @ np.diag([0.5, 0.8, 0.3, 0.6]) @ inv
    M = np.diag([0.5, 0.8, 0.3, 0.6])
    zs0 = aedmd.rollout_latente(z0, A_r, None, None, 3)
    zs1 = aedmd.rollout_latente(z1, M, None, None, 3)
    assert np.allclose(zs1, zs0 @ inv.T, atol=1e-4)


def test_iniciar_neutro_theta_parejo():
    from sinca.train import koopman

    d = 8
    inicio = koopman.iniciar_neutro(d)
    assert inicio["n2"] == 4 and inicio["n1"] == 0
    esperado = np.pi * (np.arange(4) + 0.5) / 4
    assert np.allclose(inicio["theta"], esperado)
    assert np.all(inicio["theta"] > 0) and np.all(inicio["theta"] < np.pi)
    assert np.allclose(inicio["r"], 0.9)
    assert np.allclose(1.0 / (1.0 + np.exp(-inicio["p"])), 0.9)


def test_iniciar_neutro_con_calendario_b_en_cero():
    pytest.importorskip("torch")
    from sinca.train import koopman

    din = koopman.DinamicaModal(8, con_calendario=True)
    assert np.allclose(din.B.detach().numpy(), 0.0)


def test_inicio_libre_usa_a_y_b_del_ridge():
    from sinca.train import koopman

    A = np.diag([0.5, 0.8])
    B = np.array([[0.1], [0.2]])
    inicio = koopman.iniciar_libre(A, B)
    assert np.allclose(inicio["A"], A) and np.allclose(inicio["B"], B)
    assert koopman.iniciar_libre(A)["B"] is None


class _NetFalso:
    """Red de juguete: latente = primeras 2 series; `decode` rellena con 0."""

    def encode(self, x):
        return x[:, :2]

    def decode(self, z):
        import torch

        return torch.cat([z, torch.zeros(len(z), 4)], dim=1)


def test_medir_w_lin_valores_a_mano():
    pytest.importorskip("torch")
    from sinca.train import koopman

    v = _ventana(con_meteo=False)
    config = _config(d=2, h=1, m=2)
    pares = dmdc.train_pairs(v, 1, m=2)
    # Con A = 0 el rollout da 0 y `L_lin` = 1; `L_rec` promedia las 6 series.
    esperado = float(np.mean(np.asarray(pares.x0)[:, 2:6] ** 2)) * 4.0 / 6.0
    w = koopman.medir_w_lin(
        _NetFalso(), np.zeros((2, 2)), None, pares, v, config
    )
    assert w == pytest.approx(esperado, rel=1e-5)


# --- Perdidas (design 5) ------------------------------------------------------
def test_perdida_rec_mse():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman

    rec = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    objetivo = torch.tensor([[1.0, 1.0], [3.0, 3.0]])
    assert koopman.perdida_rec(rec, objetivo).item() == pytest.approx(2.5)


def test_perdida_pred_por_paso_no_del_promedio():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman

    # Errores por paso 0 y 4: la media es 2; el error de los promedios seria 1.
    pred = torch.tensor([[[0.0] * 6, [2.0] * 6]])
    objetivo = torch.zeros(1, 2, 6)
    mascara = torch.tensor([1.0])
    assert koopman.perdida_pred(pred, objetivo, mascara).item() == pytest.approx(2.0)


def test_perdida_pred_ignora_filas_fuera_de_la_mascara():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman

    pred = torch.zeros(2, 1, 6)
    objetivo = torch.zeros(2, 1, 6)
    objetivo[1] = 5.0
    mascara = torch.tensor([1.0, 0.0])
    assert koopman.perdida_pred(pred, objetivo, mascara).item() == pytest.approx(0.0)


def test_perdida_lin_cero_con_dinamica_exacta():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman

    z = torch.randn(4, 3, 5, generator=torch.Generator().manual_seed(0))
    assert koopman.perdida_lin(z, z.clone(), torch.ones(4)).item() == pytest.approx(
        0.0, abs=1e-9
    )


def test_perdida_lin_gradiente_en_numerador_objetivo_y_denominador():
    torch = pytest.importorskip("torch")
    from sinca.train import koopman

    zhat = torch.randn(3, 2, 4, generator=torch.Generator().manual_seed(0))
    objetivo = torch.randn(3, 2, 4, generator=torch.Generator().manual_seed(1))
    mascara = torch.tensor([1.0, 0.0, 1.0])
    objetivo.requires_grad_(True)
    (grad,) = torch.autograd.grad(koopman.perdida_lin(zhat, objetivo, mascara), objetivo)
    assert grad.shape == objetivo.shape and grad.abs().sum() > 0

    # Gradiente analitico con los dos terminos (numerador y derivada del denominador).
    dif = objetivo.detach() - zhat
    m3 = mascara[:, None, None]
    num = (dif**2 * m3).sum()
    den = (objetivo.detach() ** 2 * m3).sum()
    esperado = 2 * dif * m3 / den - num * 2 * objetivo.detach() * m3 / den**2
    assert torch.allclose(grad, esperado, atol=1e-6)






# --- Entrenamiento fijo (design 5) --------------------------------------------
def _preparar_ajuste(v, config: dict, seed: int = 0, E0: int = 2, modal: bool = True):
    """Red precalentada, dinámica inicializada y pares del train."""
    torch = pytest.importorskip("torch")
    from sinca.train import aedmd, koopman

    con_calendario = v.c is not None
    pares = dmdc.train_pairs(v, config["h"], m=config["m"])
    net, _hist, _curvas = koopman.calentar_ae(pares, v, config, E0, seed=seed)
    with torch.no_grad():
        x0 = torch.tensor(np.asarray(pares.x0, dtype=float), dtype=torch.float32)
        x1 = torch.tensor(np.asarray(pares.x1, dtype=float), dtype=torch.float32)
        z0 = net.encode(x0).numpy().astype(float)
        z1 = net.encode(x1).numpy().astype(float)
    c_np = np.asarray(pares.c, dtype=float) if con_calendario else None
    A_r, B_r = aedmd.ridge_latente(z0, c_np, z1, 1e-4)
    if not modal:
        din = koopman.DinamicaLibre(
            config["d"],
            con_calendario=con_calendario,
            A_init=A_r,
            B_init=B_r if con_calendario else None,
        )
        return net, din, pares

    inicio = koopman.iniciar_modal(A_r)
    koopman.absorber(net, inicio["P"])
    B_init = None
    if con_calendario:
        B_init = np.linalg.inv(inicio["P"]) @ B_r
    din = koopman.DinamicaModal(
        config["d"],
        n2=inicio["n2"],
        n1=inicio["n1"],
        con_calendario=con_calendario,
        B_init=B_init,
    )
    with torch.no_grad():
        din.p.copy_(torch.tensor(inicio["p"]))
        din.theta.copy_(torch.tensor(inicio["theta"]))
    return net, din, pares


def test_fit_koopman_modal_baja_y_es_determinista():
    pytest.importorskip("torch")
    from sinca.train import koopman

    v = _ventana()
    config = _config(d=4, h=6, m=2)
    resultados = []
    for _ in range(2):
        net, din, pares = _preparar_ajuste(v, config)
        resultados.append(koopman.fit_koopman(net, din, pares, v, config, 10, seed=3))
    a, b = resultados

    assert len(a["historial"]) == 10
    assert a["historial"][-1]["rec"] < a["historial"][0]["rec"]
    assert a["historial"][-1]["pred"] < a["historial"][0]["pred"]
    assert a["historial"][-1]["lin"] < a["historial"][0]["lin"]
    assert [punto["epoca"] for punto in a["curva"]] == [5, 10]
    assert a["lambda_max"] < 1.0
    assert len(a["modos_inicio"]["theta"]) == din.n2

    for h1, h2 in zip(a["historial"], b["historial"]):
        assert h1["rec"] == pytest.approx(h2["rec"], abs=1e-6)
        assert h1["pred"] == pytest.approx(h2["pred"], abs=1e-6)
        assert h1["lin"] == pytest.approx(h2["lin"], abs=1e-6)


def test_fit_koopman_libre_corre():
    pytest.importorskip("torch")
    from sinca.train import koopman

    v = _ventana()
    config = _config(d=4, h=6, m=2)
    net, din, pares = _preparar_ajuste(v, config, modal=False)
    resultado = koopman.fit_koopman(net, din, pares, v, config, 3, seed=0)
    assert len(resultado["historial"]) == 3
    assert np.isfinite(resultado["historial"][-1]["lin"])
    assert np.isfinite(resultado["lambda_max"])
    assert len(resultado["modos_final"]["r"]) == config["d"]


def test_fit_koopman_calendario_mueve_b():
    pytest.importorskip("torch")
    from sinca.train import koopman

    v = _ventana(con_calendario=True)
    config = _config(d=4, h=6, m=2)
    net, din, pares = _preparar_ajuste(v, config)
    B0 = din.B.detach().clone()
    resultado = koopman.fit_koopman(net, din, pares, v, config, 3, seed=0)
    assert len(resultado["historial"]) == 3
    assert np.isfinite(resultado["historial"][-1]["pred"])
    assert not np.allclose(din.B.detach().numpy(), B0.numpy())


def test_fit_koopman_sin_valid_no_trae_curva():
    pytest.importorskip("torch")
    from sinca.train import koopman

    v = _ventana(train_fin=199)
    config = _config(d=4, h=6, m=2)
    net, din, pares = _preparar_ajuste(v, config)
    resultado = koopman.fit_koopman(net, din, pares, v, config, 5, seed=0)
    assert resultado["curva"] == []


# --- Una ventana: variantes y diagnosticos (design 6) -------------------------
def _params(d: int = 4, **extra) -> dict:
    base = {
        "dinamica": "modal",
        "inicio": "precalentado",
        "epocas": 2,
        "epocas_pre": 2,
        "semillas": 2,
        "seed": 0,
        "w_lin": {str(d): 1.0},
    }
    base.update(extra)
    return base


class _NetLineal:
    """Red de juguete: latente = primera serie; el decoder rellena con 0."""

    def encode(self, x):
        return x[:, :1]

    def decode(self, z):
        import torch

        return torch.cat([z, torch.zeros(len(z), 5)], dim=1)


def _ventana_lineal(n: int = 120, train_fin: int = 30, a: float = 0.98):
    """Ventana sin normalizar cuyo primer canal es `a**t`: dinámica exacta."""
    index = pd.date_range(pd.Timestamp("2025-09-14 00:00", tz=TZ), periods=n, freq="h")
    col = 10.0 * a ** np.arange(n)
    z = np.column_stack([col, np.zeros((n, 5))])
    raw = z.copy()
    return zona_frame.Ventana(
        nombre="lineal",
        index=index,
        z=z,
        raw=raw,
        observado=np.ones((n, 6), dtype=bool),
        target=raw,
        media=np.zeros(6),
        desv=np.ones(6),
        umbrales=UMBRAL6,
        tramos={"train": (0, train_fin), "valid": (train_fin + 1, n - 1)},
    )


def test_linealidad_cero_con_dinamica_exacta():
    pytest.importorskip("torch")
    from sinca.train import koopman

    v = _ventana_lineal()
    lin, _err = koopman.diagnosticos(
        v, _NetLineal(), np.array([[0.98]]), None, {"h": 1, "m": 2}, tramo="valid"
    )
    assert lin
    for fila in lin:
        assert fila["num"] == pytest.approx(0.0, abs=1e-9)
        assert fila["n"] > 0


def test_diagnosticos_cortan_la_zona_el_15_y_16_de_septiembre():
    pytest.importorskip("torch")
    from sinca.train import koopman

    v = _ventana_lineal()
    lin, _err = koopman.diagnosticos(
        v, _NetLineal(), np.array([[0.98]]), None, {"h": 1, "m": 2}, tramo="valid"
    )
    zonas = {fila["zona"] for fila in lin}
    assert zonas == {"gec", "fuera"}
    primeras = [fila for fila in lin if fila["k"] == 1]
    conteo = {fila["zona"]: fila["n"] for fila in primeras}
    # Valid = posiciones 31..118: 17 h del 15 y el resto del 16 en adelante.
    assert conteo == {"gec": 17, "fuera": 71}


def test_ajustar_ventana_tres_variantes_y_ensamble():
    pytest.importorskip("torch")
    from sinca.train import koopman

    v = _ventana()
    config = _config(d=4, h=6, m=2)
    resultado = koopman.ajustar_ventana(v, config, _params(4), tramo="valid")
    assert set(resultado["predicciones"]) == {"aprendida", "ridge", "pre"}
    for nombre in resultado["predicciones"]:
        assert resultado["predicciones"][nombre]["train"].shape == (141, 6)
        assert resultado["predicciones"][nombre]["valid"].shape == (59, 6)
    assert resultado["semillas"] == [0, 1]
    assert {fila["variante"] for fila in resultado["linealidad"]} == {
        "aprendida",
        "ridge",
    }
    assert {fila["momento"] for fila in resultado["modos"]} == {"inicio", "final"}
    assert np.isfinite(resultado["lambda_max"])
    assert len(resultado["precalentado"]) == 2


def test_ridge_variante_igual_al_ridge_final():
    pytest.importorskip("torch")
    from sinca.train import aedmd, koopman

    v = _ventana()
    config = _config(d=4, h=6, m=2)
    r = koopman._ajustar_semilla(v, config, _params(4, semillas=1), "valid", 0)
    pares = dmdc.train_pairs(v, 6, m=2)
    z0, z1 = koopman._latentes_pares(r["net"], pares)
    A, B = aedmd.ridge_latente(z0, None, z1, 1e-4)
    esperado = aedmd.predict_range_ae(v, r["net"], A, B, 6, 2, 141, 199)
    assert np.allclose(r["predicciones"]["ridge"]["valid"], esperado, atol=1e-6)


def test_pre_variante_igual_a_ae_beta0_mas_ridge():
    pytest.importorskip("torch")
    from sinca.train import aedmd, koopman

    v = _ventana()
    config = _config(d=4, h=6, m=2)
    r = koopman._ajustar_semilla(v, config, _params(4, semillas=1), "valid", 0)
    pares = dmdc.train_pairs(v, 6, m=2)
    z0, z1 = koopman._latentes_pares(r["pre_net"], pares)
    A, B = aedmd.ridge_latente(z0, None, z1, 1e-4)
    esperado = aedmd.predict_range_ae(v, r["pre_net"], A, B, 6, 2, 141, 199)
    assert np.allclose(r["predicciones"]["pre"]["valid"], esperado, atol=1e-6)


def test_ajustar_ventana_sin_valid_devuelve_train_y_valid_nan():
    pytest.importorskip("torch")
    import dataclasses

    from sinca.train import koopman

    v = dataclasses.replace(_ventana(), tramos={"train": (0, 140)})
    config = _config(d=4, h=6, m=2)
    resultado = koopman.ajustar_ventana(
        v, config, _params(4, semillas=1, epocas=5), tramo="valid"
    )
    assert resultado["predicciones"]["aprendida"]["train"].shape == (141, 6)
    assert np.isfinite(resultado["predicciones"]["aprendida"]["train"]).any()
    valid = resultado["predicciones"]["aprendida"]["valid"]
    assert valid.size == 0 or np.isnan(valid).all()
    assert resultado["linealidad"] == [] and resultado["modos"]


def test_ajustar_ventana_sin_fuga():
    pytest.importorskip("torch")
    import dataclasses

    from sinca.train import koopman

    v = _ventana()
    config = _config(d=4, h=6, m=2)
    params = _params(4, semillas=1)
    r1 = koopman.ajustar_ventana(v, config, params, tramo="valid")

    z = np.array(v.z, dtype=float)
    raw = np.array(v.raw, dtype=float)
    target = np.array(v.target, dtype=float)
    z[155:] *= 3.0
    raw[155:] += 50.0
    target[155:] += 50.0
    w = dataclasses.replace(v, z=z, raw=raw, target=target)
    r2 = koopman.ajustar_ventana(w, config, params, tramo="valid")
    for nombre in ("aprendida", "ridge", "pre"):
        assert np.allclose(
            r1["predicciones"][nombre]["valid"][:10],
            r2["predicciones"][nombre]["valid"][:10],
            atol=1e-6,
        )


# --- Busqueda, reajuste y control (design 7) ----------------------------------
def _ventana_falsa(nombre: str, tramos: dict, n: int = 20):
    from types import SimpleNamespace

    index = pd.date_range(pd.Timestamp("2025-01-01", tz=TZ), periods=n, freq="h")
    return SimpleNamespace(
        nombre=nombre,
        tramos=tramos,
        target=np.ones((n, 6)),
        umbrales=UMBRAL6,
        index=index,
    )


def _stub_ajustar(valor_fn, nan_fn=None):
    """Reemplazo de `_ajustar_semilla`: predicciones constantes por ventana y d."""

    def falso(ventana, config, params, tramo, seed):
        tramos = ["train"] if tramo == "train" else ["train", tramo]
        predicciones = {}
        for variante in ("aprendida", "ridge", "pre"):
            predicciones[variante] = {}
            for t in tramos:
                ini, fin = ventana.tramos[t]
                valores = np.full((fin - ini + 1, 6), float(valor_fn(ventana, config)))
                if nan_fn is not None and t == tramo:
                    valores = nan_fn(valores, config)
                predicciones[variante][t] = valores
        return {
            "semilla": int(seed),
            "predicciones": predicciones,
            "linealidad": [],
            "error": [],
            "modos": [],
            "curva": [],
            "lambda_max": 0.99,
            "rmse_rec": 1.0,
            "precalentado": {
                "semilla": int(seed),
                "cond": 1.0,
                "negativos": 0,
                "max_negativo": 0.0,
            },
        }

    return falso


def _params_search(semillas: int = 2) -> dict:
    return {
        "encoder": "mlp",
        "h": 6,
        "m": 2,
        "semillas": semillas,
        "seed": 0,
        "tolerancia": 0.02,
    }


def _puntaje_por_valor(monkeypatch):
    from types import SimpleNamespace

    from sinca.train import koopman

    monkeypatch.setattr(
        koopman, "metrics", SimpleNamespace(rmse_pond=lambda y, p, u: float(np.nanmean(p)))
    )


def test_search_elige_dentro_del_2_por_ciento_y_el_borde_entra(monkeypatch):
    from sinca.train import koopman

    _puntaje_por_valor(monkeypatch)
    monkeypatch.setattr(
        dmdc,
        "_icap_counts",
        lambda v, p, t, filas=None: (5, 0, 0, 0, 5)
        if np.nanmean(p) > 20.2
        else (1, 0, 4, 0, 5),
    )
    ventana = _ventana_falsa("w", {"train": (0, 9), "valid": (10, 19)})

    valores = {64: 20.0, 128: 20.39}
    monkeypatch.setattr(
        koopman, "_ajustar_semilla", _stub_ajustar(lambda v, c: valores[c["d"]])
    )
    elegida, rows, _sel, _art = koopman.search_koopman(
        [ventana], [{"d": 64}, {"d": 128}], _params_search()
    )
    assert elegida == {"d": 128}
    assert rows[1]["en_tolerancia"] is True

    valores = {64: 20.0, 128: 20.5}
    elegida, rows, _sel, _art = koopman.search_koopman(
        [ventana], [{"d": 64}, {"d": 128}], _params_search()
    )
    assert elegida == {"d": 64}
    assert rows[1]["en_tolerancia"] is False


def test_search_empate_de_f1_gana_el_menor_puntaje(monkeypatch):
    from sinca.train import koopman

    _puntaje_por_valor(monkeypatch)
    monkeypatch.setattr(dmdc, "_icap_counts", lambda v, p, t, filas=None: (3, 0, 0, 0, 3))
    ventana = _ventana_falsa("w", {"train": (0, 9), "valid": (10, 19)})
    valores = {64: 20.0, 128: 20.1}
    monkeypatch.setattr(
        koopman, "_ajustar_semilla", _stub_ajustar(lambda v, c: valores[c["d"]])
    )
    elegida, rows, _sel, _art = koopman.search_koopman(
        [ventana], [{"d": 64}, {"d": 128}], _params_search()
    )
    assert [row["f1"] for row in rows] == [rows[0]["f1"], rows[1]["f1"]]
    assert rows[0]["f1"] == rows[1]["f1"]
    assert elegida == {"d": 64}


def test_search_sin_f1_gana_el_menor_puntaje(monkeypatch):
    from sinca.train import koopman

    _puntaje_por_valor(monkeypatch)
    monkeypatch.setattr(dmdc, "_icap_counts", lambda v, p, t, filas=None: (0, 0, 0, 0, 0))
    ventana = _ventana_falsa("w", {"train": (0, 9), "valid": (10, 19)})
    valores = {64: 20.0, 128: 20.2}
    monkeypatch.setattr(
        koopman, "_ajustar_semilla", _stub_ajustar(lambda v, c: valores[c["d"]])
    )
    elegida, rows, _sel, _art = koopman.search_koopman(
        [ventana], [{"d": 64}, {"d": 128}], _params_search()
    )
    assert [row["f1"] for row in rows] == [None, None]
    assert elegida == {"d": 64}


def test_search_puntua_las_mismas_filas_en_las_dos_configs(monkeypatch):
    from sinca.train import koopman

    _puntaje_por_valor(monkeypatch)
    monkeypatch.setattr(dmdc, "_icap_counts", lambda v, p, t, filas=None: (2, 0, 0, 0, 2))

    def con_nan(valores, config):
        if config["d"] == 64:
            valores[0, :] = np.nan
        else:
            valores[1, :] = np.nan
        return valores

    ventana = _ventana_falsa("w", {"train": (0, 9), "valid": (10, 19)})
    monkeypatch.setattr(
        koopman, "_ajustar_semilla", _stub_ajustar(lambda v, c: 20.0, nan_fn=con_nan)
    )
    _elegida, rows, _sel, _art = koopman.search_koopman(
        [ventana], [{"d": 64}, {"d": 128}], _params_search()
    )
    # La fila 0 (sin d 64) y la 1 (sin d 128) quedan fuera para las dos configs.
    assert rows[0]["celdas"] == rows[1]["celdas"] == 6
    assert rows[0]["puntaje"] == pytest.approx(rows[1]["puntaje"])


def test_conteo_de_entrenamientos_con_reutilizacion(monkeypatch):
    from sinca.train import koopman

    llamadas: list[tuple[str, int, int]] = []
    stub = _stub_ajustar(lambda v, c: 10.0)

    def falso(ventana, config, params, tramo, seed):
        llamadas.append((ventana.nombre, config["d"], seed))
        return stub(ventana, config, params, tramo, seed)

    monkeypatch.setattr(koopman, "_ajustar_semilla", falso)
    _puntaje_por_valor(monkeypatch)
    monkeypatch.setattr(dmdc, "_icap_counts", lambda *a, **k: (1, 0, 0, 1, 1))

    ventanas = [
        _ventana_falsa(f"v{i}", {"train": (0, 9), "valid": (10, 19)})
        for i in range(36)
    ]
    test = _ventana_falsa("test", {"train": (0, 9), "test": (10, 19)})
    params = _params_search(semillas=3)

    elegida, _rows, _sel, artefactos = koopman.search_koopman(
        ventanas[:12], [{"d": 64}, {"d": 128}], params
    )
    assert len(llamadas) == 72  # 12 ventanas x 2 d x 3 semillas

    llamadas.clear()
    repaso = koopman.repass_koopman(
        ventanas + [test], {"d": elegida["d"]}, params, artefactos
    )
    assert len(llamadas) == 75  # 24 valid x 3 + test x 3; las 12 se reutilizan
    assert set(repaso["arrays"]) == {"aprendida", "ridge", "pre"}
    assert repaso["arrays"]["aprendida"][("v0", "valid")].shape == (10, 6)
    assert repaso["arrays"]["aprendida"][("test", "test")].shape == (10, 6)

    pred_test = repaso["arrays"]["aprendida"][("test", "test")]
    llamadas.clear()
    koopman.control_test_koopman(test, elegida, elegida, pred_test, params)
    assert llamadas == []  # misma d: no reentrena

    otra = {"d": 64 if elegida["d"] == 128 else 128}
    koopman.control_test_koopman(test, elegida, otra, pred_test, params)
    assert len(llamadas) == 3  # otra d: 3 semillas en test
# --- Prueba corta: chequeos y cota (design 11, D57) ---------------------------
def _punto(epoca, valor, clave="rmse_pond"):
    return {"epoca": epoca, clave: valor}


def _caso_prueba(
    curva, lambda_max=0.99, max_negativo=0.0, negativos=0, cond=1.0, r=0.999
):
    return {
        "curva": curva,
        "lambda_max": lambda_max,
        "max_negativo": max_negativo,
        "negativos": negativos,
        "cond": cond,
        "modos_inicio": {"r": [r], "theta": [0.0]},
        "modos_final": {"r": [r], "theta": [0.0]},
    }


def _doc_prueba(modal, libre, neutro=None, E=20, epocas=60, encoder="mlp"):
    return {
        "encoder": encoder,
        "epocas": epocas,
        "E0": 10,
        "E": E,
        "casos": {"modal": modal, "libre": libre, "neutro": neutro or {}},
    }


def _chequeo(doc, nombre):
    from sinca.train import koopman

    return next(c for c in koopman.chequear_prueba(doc) if c["nombre"] == nombre)


def test_chequear_prueba_libre_en_el_borde():
    curva = [_punto(20, 10.0)]
    assert _chequeo(_doc_prueba({"v": _caso_prueba(curva)}, {"v": _caso_prueba(curva, lambda_max=1.05)}), "libre")["parada"] is False
    assert _chequeo(_doc_prueba({"v": _caso_prueba(curva)}, {"v": _caso_prueba(curva, lambda_max=1.06)}), "libre")["parada"] is True
    assert _chequeo(_doc_prueba({"v": _caso_prueba(curva)}, {"v": _caso_prueba(curva, lambda_max=float("nan"))}), "libre")["parada"] is True
    # Sin caso libre (documento parcial) no marca parada.
    assert _chequeo(_doc_prueba({"v": _caso_prueba(curva)}, {}), "libre")["parada"] is False


def test_chequear_prueba_curva_sin_aplanar():
    curva = [_punto(20, 10.0)]
    doc = _doc_prueba({"v": _caso_prueba(curva)}, {"v": _caso_prueba(curva)})
    assert _chequeo(doc, "curva")["parada"] is False
    doc["E"] = None
    assert _chequeo(doc, "curva")["parada"] is True


def test_chequear_prueba_modal_contra_libre_en_la_epoca_e():
    # Solo cuenta la ventana libre finita: la primera diverge (|lambda| 1,3).
    libre = {
        "a": _caso_prueba([_punto(20, 99.0)], lambda_max=1.3),
        "b": _caso_prueba([_punto(20, 10.0)], lambda_max=1.0),
    }
    modal = {
        "a": _caso_prueba([_punto(20, 50.0)]),
        "b": _caso_prueba([_punto(20, 10.6)]),
    }
    assert _chequeo(_doc_prueba(modal, libre), "modal_vs_libre")["parada"] is True
    modal["b"] = _caso_prueba([_punto(20, 10.5)])
    assert _chequeo(_doc_prueba(modal, libre), "modal_vs_libre")["parada"] is False
    modal["b"] = _caso_prueba([_punto(20, 10.4)])
    assert _chequeo(_doc_prueba(modal, libre), "modal_vs_libre")["parada"] is False


def test_chequear_prueba_modal_contra_libre_sin_ventanas_validas():
    libre = {
        "a": _caso_prueba([_punto(20, 10.0)], lambda_max=1.3),
        "b": _caso_prueba([_punto(20, 10.0)], lambda_max=float("nan")),
    }
    modal = {
        "a": _caso_prueba([_punto(20, 30.0)]),
        "b": _caso_prueba([_punto(20, 30.0)]),
    }
    chequeo = _chequeo(_doc_prueba(modal, libre), "modal_vs_libre")
    assert chequeo["valor"] is None
    assert chequeo["parada"] is False


def test_chequear_prueba_real_negativo_en_el_borde():
    curva = [_punto(20, 10.0)]
    doc = _doc_prueba({"v": _caso_prueba(curva, max_negativo=0.3)}, {"v": _caso_prueba(curva)})
    assert _chequeo(doc, "real_negativo")["parada"] is False
    doc = _doc_prueba({"v": _caso_prueba(curva, max_negativo=0.31)}, {"v": _caso_prueba(curva)})
    assert _chequeo(doc, "real_negativo")["parada"] is True


def test_chequear_prueba_usar_neutro_por_encoder():
    modal = {"a": _caso_prueba([_punto(20, 10.0)]), "b": _caso_prueba([_punto(20, 10.0)])}
    libre = {"a": _caso_prueba([_punto(20, 9.0)]), "b": _caso_prueba([_punto(20, 9.0)])}
    neutro_mlp = {
        "a": _caso_prueba([_punto(20, 10.05)]),
        "b": _caso_prueba([_punto(20, 9.95)]),
    }
    neutro_gru = {
        "a": _caso_prueba([_punto(20, 10.3)]),
        "b": _caso_prueba([_punto(20, 10.0)]),
    }
    chequeo = _chequeo(_doc_prueba(modal, libre, neutro_mlp, encoder="mlp"), "usar_neutro")
    assert chequeo["valor"] is True
    assert chequeo["parada"] is False
    chequeo = _chequeo(_doc_prueba(modal, libre, neutro_gru, encoder="gru"), "usar_neutro")
    assert chequeo["valor"] is False
    assert chequeo["parada"] is False


def test_cota_horas_con_tiempos_conocidos():
    from sinca.train import koopman

    tiempos = {"pre": 2.0, "ent": 3.0, "post": 10.0}
    esperado = (150 * (2.0 * 10 + 3.0 * 20) + 111 * 10.0) / 3600
    assert koopman.cota_horas(tiempos, 10, 20) == pytest.approx(esperado)
@pytest.mark.parametrize("encoder", ["mlp", "gru"])
def test_model_prueba_sintetico(encoder):
    pytest.importorskip("torch")
    import json

    from sinca.train import koopman

    ventanas = [
        _ventana(n=200, train_fin=140, con_calendario=True, nombre="w1"),
        _ventana(n=200, train_fin=140, con_calendario=True, nombre="w2"),
    ]
    params = {"encoder": encoder, "h": 6, "m": 2, "seed": 0}
    parciales: list[dict] = []

    doc = koopman._model_prueba(
        ventanas,
        params,
        escritor=parciales.append,
        epocas=5,
        d=16,
        dims_lin=(8, 16),
        minimo=2,
    )

    assert doc["encoder"] == encoder
    assert "E0" in doc and "E" in doc
    assert set(doc["w_lin"]) == {"8", "16"}
    assert set(doc["casos"]) == {"modal", "libre", "neutro", "calendario"}
    assert set(doc["casos"]["libre"]) == {"w1", "w2"}
    assert set(doc["casos"]["neutro"]) == {"w1", "w2"}
    assert set(doc["casos"]["calendario"]) == {"w1"}
    for clave in ("pre", "ent", "post"):
        assert np.isfinite(doc["tiempos"][clave])
        assert doc["tiempos"][clave] >= 0
    assert doc["chequeos"]
    assert any(chequeo["nombre"] == "usar_neutro" for chequeo in doc["chequeos"])
    assert np.isfinite(doc["cota_horas"])

    # El documento se reescribe tras cada caso y siempre es JSON legible.
    assert len(parciales) >= 4
    for parcial in parciales:
        assert parcial["encoder"] == encoder
        json.dumps(parcial)
