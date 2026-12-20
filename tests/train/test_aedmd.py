"""Tests del AE con dinamica latente (`sinca.train.aedmd`, design 2 a 5, D47)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.train import aedmd, config, dmdc, logt, metrics, partition, zona_frame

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


# --- Modo fijo: lr y bajada unica (design 6, D49) ------------------------------
def test_fit_ae_sin_bajada_igual_a_antes():
    """Con los defectos (semilla 7, beta 1, 3 epocas) el resultado no cambia."""
    pytest.importorskip("torch")
    v = _ventana()
    a, _b, hist = _ajuste(v, seed=7)
    assert np.allclose(
        a,
        [
            [1.02132331, 0.18807347, 0.08934385, 0.27882379],
            [-0.15936421, 0.48419363, 0.16177988, -0.68787799],
            [0.10251156, -0.07541752, 0.25603707, -0.07133041],
            [0.01873210, 0.22051593, -0.10329062, 0.84406252],
        ],
        atol=1e-6,
    )
    assert [e["rec"] for e in hist] == pytest.approx(
        [1.00615418, 1.00619328, 0.98470008], abs=1e-6
    )
    assert [e["pred"] for e in hist] == pytest.approx(
        [1.00957525, 1.01840329, 0.95458454], abs=1e-6
    )


def _adam_que_registra(torch, monkeypatch):
    """Reemplaza `torch.optim.Adam` por uno que anota el lr de cada paso."""
    registros: list[float] = []

    class Recorder(torch.optim.Adam):
        def step(self, *args, **kwargs):
            registros.append(self.param_groups[0]["lr"])
            return super().step(*args, **kwargs)

    monkeypatch.setattr(torch.optim, "Adam", Recorder)
    return registros


def test_fit_ae_baja_el_lr_una_vez_desde_la_epoca_siguiente(monkeypatch):
    torch = pytest.importorskip("torch")
    v = _ventana()
    registros = _adam_que_registra(torch, monkeypatch)
    aedmd.fit_ae(_pares(v), v, CONFIG, 0.0, 4, 1, 6, lr_baja_en=1)
    # Un lote por epoca (129 pares): 1e-3 en la 1, 5e-4 desde la 2.
    assert registros == pytest.approx([1e-3, 5e-4, 5e-4, 5e-4])


def test_fit_ae_lr_es_parametro(monkeypatch):
    torch = pytest.importorskip("torch")
    v = _ventana()
    registros = _adam_que_registra(torch, monkeypatch)
    aedmd.fit_ae(_pares(v), v, CONFIG, 0.0, 3, 1, 6, lr=5e-4)
    assert aedmd.LR == 1e-3
    assert registros == pytest.approx([5e-4, 5e-4, 5e-4])


def test_fit_ae_cortes_no_cambia_el_entrenamiento():
    """Regresion (design 2): el gancho de corte no altera pesos ni historial."""
    torch = pytest.importorskip("torch")
    v = _ventana()
    pares = _pares(v)
    net_a, A_a, B_a, hist_a = aedmd.fit_ae(pares, v, CONFIG, 0.0, 3, 5, 6)
    vistos = []

    def anotar(epoca, red):
        vistos.append((epoca, red))

    net_b, A_b, B_b, hist_b = aedmd.fit_ae(
        pares, v, CONFIG, 0.0, 3, 5, 6, cortes=[2], en_corte=anotar
    )
    assert [e for e, _ in vistos] == [2]
    for nombre, valor in net_a.state_dict().items():
        assert torch.allclose(net_b.state_dict()[nombre], valor, atol=1e-6)
    assert np.allclose(A_a, A_b, atol=1e-6)
    assert np.allclose(B_a, B_b, atol=1e-6)
    assert [e["rec"] for e in hist_a] == pytest.approx(
        [e["rec"] for e in hist_b], abs=1e-6
    )
    assert [e["pred"] for e in hist_a] == pytest.approx(
        [e["pred"] for e in hist_b], abs=1e-6
    )


def test_fit_ae_corte_guarda_la_red_de_esa_epoca():
    """El gancho recibe la red copiada tras la epoca pedida (no la final)."""
    torch = pytest.importorskip("torch")
    v = _ventana()
    pares = _pares(v)
    guardadas = {}

    def guardar(epoca, red):
        guardadas[int(epoca)] = red

    net_final, _, _, _ = aedmd.fit_ae(
        pares, v, CONFIG, 0.0, 3, 4, 6, cortes=[2], en_corte=guardar
    )
    net_2, _, _, _ = aedmd.fit_ae(pares, v, CONFIG, 0.0, 2, 4, 6)
    assert set(guardadas) == {2}
    for nombre, valor in net_2.state_dict().items():
        assert torch.allclose(guardadas[2].state_dict()[nombre], valor, atol=1e-6)
    assert any(
        not torch.allclose(guardadas[2].state_dict()[nombre], valor)
        for nombre, valor in net_final.state_dict().items()
    )


# --- Prediccion, reconstruccion y ensamble (4.1 y 4.2) ----------------------------
import copy

H_T, M_T, D_T = 6, 4, 5


def _modelo(encoder: str = "mlp"):
    pytest.importorskip("torch")
    torch = __import__("torch")
    torch.manual_seed(0)
    return aedmd.build_net(encoder, H_T, M_T, D_T)


def _operadores(v):
    q = v.c.shape[1]
    A = np.eye(D_T) * 0.5
    B = np.full((D_T, q), 0.1)
    return A, B


@pytest.mark.parametrize("encoder", aedmd.ENCODERS)
def test_prediccion_sin_fuga(encoder):
    v = _ventana()
    modelo = _modelo(encoder)
    A, B = _operadores(v)
    p1 = aedmd.predict_range_ae(v, modelo, A, B, H_T, M_T, 20, 100)
    w = copy.copy(v)
    w.z = v.z.copy()
    w.z[61:] += 5.0  # cambia datos posteriores a t = 60
    p2 = aedmd.predict_range_ae(w, modelo, A, B, H_T, M_T, 20, 100)
    assert np.allclose(p1[40], p2[40], equal_nan=True)


def test_prediccion_nan_con_fila_interpolada():
    v = _ventana()
    modelo = _modelo()
    A, B = _operadores(v)
    p1 = aedmd.predict_range_ae(v, modelo, A, B, H_T, M_T, 20, 100)
    w = copy.copy(v)
    w.observado = v.observado.copy()
    w.observado[60, 0] = False  # fila t = 60 interpolada en MP
    p2 = aedmd.predict_range_ae(w, modelo, A, B, H_T, M_T, 20, 100)
    assert np.isnan(p2[40]).all()
    assert np.allclose(p1[41], p2[41], equal_nan=True)


def test_prediccion_mismas_posiciones_que_dmdc():
    v = _ventana()
    v.z = v.z.copy()
    v.z[70, 2] = np.nan  # estado no finito en t = 70
    modelo = _modelo()
    dim = H_T * 6 + M_T * 5
    A = np.eye(D_T) * 0.5
    V = np.eye(dim)[:, :D_T]
    p_ae = aedmd.predict_range_ae(v, modelo, A, None, H_T, M_T, 20, 100)
    p_dmdc = dmdc.predict_range(v, A, None, V, H_T, 20, 100, m=M_T)
    assert np.array_equal(np.isnan(p_ae), np.isnan(p_dmdc))


@pytest.mark.parametrize("con_calendario", [True, False])
def test_predict_filas_ae_contiguas_igual_a_predict_range_ae(con_calendario):
    """Relanzamiento: `predict_filas_ae` sobre filas contiguas = `predict_range_ae`."""
    pytest.importorskip("torch")
    v = _ventana()
    A, B = _operadores(v)
    if not con_calendario:
        v = copy.copy(v)
        v.c = None
        B = None
    modelo = _modelo()
    ini, fin = 20, 100
    esperado = aedmd.predict_range_ae(v, modelo, A, B, H_T, M_T, ini, fin)
    pos = np.arange(ini, fin + 1)
    obtenido = aedmd.predict_filas_ae(v, modelo, A, B, H_T, M_T, pos)
    assert np.allclose(obtenido, esperado, atol=1e-6, equal_nan=True)


def test_reconstruccion_caso_conocido():
    class Identidad:
        def __init__(self, suma: float = 0.0):
            self.suma = suma

        def encode(self, x):
            return x[:, :6]

        def decode(self, z):
            return z + self.suma

    v = _ventana()
    rec, rmse = aedmd._reconstruccion(v, Identidad(), H_T, M_T, 20, 100)
    lo = aedmd._lo(v, H_T, M_T, 20)
    assert np.allclose(rec[lo - 20 :], v.raw[lo:101], atol=1e-6)
    assert rmse == pytest.approx(0.0, abs=1e-6)
    _, rmse1 = aedmd._reconstruccion(v, Identidad(1.0), H_T, M_T, 20, 100)
    assert rmse1 == pytest.approx(1.0, abs=1e-6)


def test_reconstruccion_valid_vacio_sin_error():
    """Relanzamiento (design 6): valid sin estados deja NaN y no falla."""
    pytest.importorskip("torch")
    v = _ventana()
    ini, fin = v.tramos["valid"]
    v.observado = v.observado.copy()
    v.observado[ini : fin + 1] = False
    rec, rmse = aedmd._reconstruccion(v, _modelo(), H_T, M_T, ini, fin)
    assert rec.shape == (fin - ini + 1, 6)
    assert np.isnan(rec).all()
    assert np.isnan(rmse)


def test_operadores_de_red_igual_al_ridge_en_red_sintetica():
    """Relanzamiento (design 6): la A de la red sintetica es la del ridge."""
    torch = pytest.importorskip("torch")
    v = _ventana()
    torch.manual_seed(0)
    net = aedmd.build_net("mlp", H_T, M_T, D_T)
    pares = dmdc.train_pairs(v, H_T, m=M_T)
    A, B = aedmd._operadores_de_red(net, pares, 1e-3)
    z0 = aedmd._codifica(net, pares.x0)
    z1 = aedmd._codifica(net, pares.x1)
    A_esp, B_esp = aedmd.ridge_latente(
        z0, np.asarray(pares.c, dtype=float), z1, 1e-3
    )
    assert np.allclose(A, A_esp)
    assert np.allclose(B, B_esp)


def test_diagnosticos_hp_ae_a_mano():
    """Relanzamiento (design 6): `num_lin`, `den_lin` y `quieto` a mano."""
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    v = _ventana()
    torch.manual_seed(0)
    modelo = aedmd.build_net("mlp", H_T, M_T, D_T)
    A = np.zeros((D_T, D_T))
    ini, fin = v.tramos["valid"]
    lo = aedmd._lo(v, H_T, M_T, ini)
    states = dmdc.states_in(v, H_T, lo, fin, M_T)
    z = aedmd._codifica(modelo, states)
    filas, _err = koopman_hp._diagnosticos_hp(
        v, modelo, A, None, {"h": H_T, "m": M_T}, "valid", 0, None, 1,
        "aprendida",
    )
    assert filas
    n = fin - lo + 1
    k = 1
    num = den = quieto = 0.0
    for i in range(n - k):
        num += float(((0.0 - z[i + k]) ** 2).sum())
        den += float((z[i + k] ** 2).sum())
        quieto += float(((z[i] - z[i + k]) ** 2).sum())
    filas_k = [f for f in filas if f["k"] == k]
    assert sum(f["num_lin"] for f in filas_k) == pytest.approx(num)
    assert sum(f["den_lin"] for f in filas_k) == pytest.approx(den)
    assert sum(f["quieto"] for f in filas_k) == pytest.approx(quieto)
    assert {f["ventana"] for f in filas} == {"sintetica"}
    assert {f["combo"] for f in filas} == {None}
    assert {f["variante"] for f in filas} == {"aprendida"}


def test_ajustar_semillas_ensamble_y_lambda():
    v = _ventana()
    config = {"encoder": "mlp", "h": H_T, "m": M_T, "d": D_T, "ridge": 1e-3}
    params = {"beta": 0.0, "epocas": 1, "semillas": 3, "seed": 0, "pasos_entrenamiento": 6}
    res = aedmd.ajustar_semillas(v, config, params)
    pares = dmdc.train_pairs(v, H_T, m=M_T)
    preds, lambdas = [], []
    for k in range(3):
        net, A, B, _ = aedmd.fit_ae(pares, v, config, 0.0, 1, k, 6)
        preds.append(aedmd.predict_range_ae(v, net, A, B, H_T, M_T, 141, 199))
        lambdas.append(float(np.max(np.abs(np.linalg.eigvals(A)))))
    assert np.allclose(res["pred"], np.mean(preds, axis=0), atol=1e-6, equal_nan=True)
    assert res["lambda_max"] == pytest.approx(np.mean(lambdas), rel=1e-6)
    assert len(res["historiales"]) == 3
    assert len(res["historiales"][0]) == 1


# --- Busqueda, seleccion y control (5.1 a 5.3) --------------------------------
PARAMS = {
    "encoder": "mlp",
    "h": H_T,
    "m": M_T,
    "beta": 0.0,
    "epocas": 1,
    "semillas": 1,
    "seed": 0,
    "pasos_entrenamiento": 6,
}


def _ventana_f1(n: int = 200, train_fin: int = 140) -> zona_frame.Ventana:
    """Ventana con target alto en todas las horas: cada dia tiene episodio."""
    ventana = _ventana(n=n, train_fin=train_fin)
    ventana.target = np.full_like(ventana.target, 300.0)
    return ventana


def _fake_ajustar(monkeypatch, pred_fn, llamadas: list | None = None):
    """Reemplaza `ajustar_semillas` por una prediccion de `pred_fn` (sin torch)."""

    def ajustar(ventana, config, params, tramo="valid"):
        if llamadas is not None:
            llamadas.append((config["d"], config["ridge"], tramo))
        ini, fin = ventana.tramos[tramo]
        pred = pred_fn(ventana, config, ini, fin)
        return {
            "pred": pred,
            "rec": pred,
            "historiales": [],
            "rmse_rec": 0.5,
            "lambda_max": 0.9,
        }

    monkeypatch.setattr(aedmd, "ajustar_semillas", ajustar)


def test_doce_configs_sin_duplicadas():
    assert len(aedmd.CONFIGS) == 12
    assert len({(c["d"], c["ridge"]) for c in aedmd.CONFIGS}) == 12


def test_ventanas_de_busqueda_cada_tres_meses():
    nombres = aedmd.ventanas_busqueda(3)
    assert len(nombres) == 12
    assert nombres[0] == "2023-02"  # 2023-01 reemplazada (sin datos en valid)
    assert "2023-01" not in nombres
    assert nombres[-1] == "2025-10"
    esperadas = {f"{a}-{mes:02d}" for a in (2023, 2024, 2025) for mes in (4, 7, 10)}
    assert esperadas <= set(nombres)


def test_search_trae_los_campos_y_mismos_dias(monkeypatch):
    ventana = _ventana_f1()
    configs = [{"d": 16, "ridge": 1e-2}, {"d": 32, "ridge": 1e-3}]

    def pred(v, config, ini, fin):
        base = v.target[ini : fin + 1].copy()
        return base if config["d"] == 16 else base * 1.5 + 3.0

    _fake_ajustar(monkeypatch, pred)
    _, rows, seleccion = aedmd.search_ae([ventana], configs, PARAMS)

    for campo in ("puntaje", "celdas", "f1", "tp", "fp", "fn", "dias", "rmse_rec",
                  "lambda_max", "en_tolerancia", "elegida"):
        assert campo in rows[0]
    assert rows[0]["rmse_rec"] == pytest.approx(0.5)
    assert rows[0]["lambda_max"] == pytest.approx(0.9)
    assert rows[0]["dias"] > 0
    assert {row["dias"] for row in rows} == {rows[0]["dias"]}
    assert seleccion["ventanas"] == [ventana.nombre]
    assert seleccion["criterio"] == "f1_en_tolerancia"


def test_search_elige_la_config_con_f1_y_puntaje_perfectos(monkeypatch):
    ventana = _ventana_f1()
    configs = [{"d": 32, "ridge": 1e-3}, {"d": 16, "ridge": 1e-2}]

    def pred(v, config, ini, fin):
        base = v.target[ini : fin + 1].copy()
        return base if config["d"] == 16 else base * 1.5 + 3.0

    _fake_ajustar(monkeypatch, pred)
    elegida, rows, _ = aedmd.search_ae([ventana], configs, PARAMS)

    assert elegida == {"d": 16, "ridge": 1e-2}
    assert rows[0]["elegida"] is False and rows[1]["elegida"] is True


def _fila(puntaje, f1):
    return {"config": {}, "puntaje": puntaje, "f1": f1, "en_tolerancia": False,
            "elegida": False}


@pytest.mark.parametrize(
    ("rows", "esperada"),
    [
        ([_fila(18.3, 0.70), _fila(18.0, 0.65)], 0),  # gana F1 dentro del 2 %
        ([_fila(18.30, 0.80), _fila(18.10, 0.80)], 1),  # empate: menor puntaje
        ([_fila(18.30, None), _fila(18.00, None)], 1),  # sin F1: menor puntaje
        ([_fila(18.0, 0.60), _fila(1.02 * 18.0, 0.90)], 1),  # borde exacto 1,02
    ],
)
def test_seleccion_d46(rows, esperada):
    assert dmdc.choose_elegida(rows) == esperada


def test_control_mejor_igual_a_elegida_no_reajusta(monkeypatch):
    ventana = _ventana_f1()
    ventana.tramos = {"test": (141, 199)}
    llamadas: list = []
    _fake_ajustar(monkeypatch, lambda v, c, ini, fin: v.target[ini : fin + 1],
                  llamadas)
    elegida = {"d": 16, "ridge": 1e-2}
    ini, fin = ventana.tramos["test"]
    control = aedmd.control_test_ae(
        ventana, elegida, dict(elegida), ventana.target[ini : fin + 1], PARAMS
    )
    assert llamadas == []
    assert control["mejor_rmse"]["config"] == elegida
    assert control["mejor_rmse"]["rmse_pond"] == control["elegida"]["rmse_pond"]


def test_control_mejor_distinta_reajusta_una_vez(monkeypatch):
    ventana = _ventana_f1()
    ventana.tramos = {"test": (141, 199)}
    llamadas: list = []
    _fake_ajustar(monkeypatch, lambda v, c, ini, fin: v.target[ini : fin + 1],
                  llamadas)
    ini, fin = ventana.tramos["test"]
    control = aedmd.control_test_ae(
        ventana,
        {"d": 16, "ridge": 1e-2},
        {"d": 64, "ridge": 1e-4},
        ventana.target[ini : fin + 1],
        PARAMS,
    )
    assert llamadas == [(64, 1e-4, "test")]
    assert control["mejor_rmse"]["config"] == {"d": 64, "ridge": 1e-4}


def test_repass_predice_cada_tramo_sin_ref(monkeypatch):
    v = _ventana()
    v.tramos = {"train": (0, 140), "test": (141, 199), "ref": (150, 160)}
    monkeypatch.setattr(
        aedmd, "fit_ae", lambda *a, **k: (None, np.eye(2), None, [{"rec": 0, "pred": None}])
    )
    monkeypatch.setattr(
        aedmd, "predict_range_ae", lambda v, net, A, B, h, m, ini, fin: np.ones((fin - ini + 1, 6))
    )
    monkeypatch.setattr(aedmd, "_reconstruccion", lambda *a, **k: (np.zeros((60, 6)), 0.0))
    arrays, rec, alternativa, log_doc = aedmd.repass_ae(
        [v], dict(CONFIG, h=H_T, m=M_T), PARAMS
    )
    assert alternativa is None and log_doc is None
    assert set(arrays) == {(v.nombre, "train"), (v.nombre, "test")}
    assert arrays[(v.nombre, "test")].shape == (59, 6)
    assert set(rec) == {v.nombre}
    assert len(rec[v.nombre]["historiales"]) == 1


# --- Early stopping por ventana (design 3, D49) --------------------------------
RIDGES3 = (1e-3, 1e-4, 1e-5)


def _v_es(n: int = 80, train_fin: int = 50) -> zona_frame.Ventana:
    return _ventana(n=n, train_fin=train_fin)


def _cfg_es() -> dict:
    return {"encoder": "mlp", "h": 6, "m": 4, "d": 4, "ridge": 1e-4}


def _parada(**extra) -> dict:
    return {
        "epocas_min": 15,
        "epocas_max": 60,
        "mejora_min": 0.005,
        "paciencia_lr": 3,
        "paciencia_parada": 5,
        "lr": 1e-3,
        **extra,
    }


def _eval_guion(monkeypatch, valores: list[list[float]]):
    """Reemplaza la evaluacion por valid con una secuencia (una fila por epoca)."""
    secuencia = iter(valores)

    def fake(ventana, net, A, B, h, m, ridges, ini, fin):
        fila = next(secuencia)
        return {float(r): float(v) for r, v in zip(ridges, fila)}

    monkeypatch.setattr(aedmd, "_rmse_valid", fake)


def _fit_es(v, seed=0, beta=0.0, ridges=(1e-4,), parada=None):
    return aedmd.fit_ae_es(
        _pares(v, 6, 4), v, _cfg_es(), ridges, beta, seed, 6, parada or _parada()
    )


@pytest.mark.parametrize(("segundo", "esperada"), [(19.90, 2), (19.91, 1)])
def test_parada_borde_del_medio_por_ciento(monkeypatch, segundo, esperada):
    pytest.importorskip("torch")
    v = _v_es()
    _eval_guion(monkeypatch, [[20.0], [segundo]])
    res = _fit_es(v, parada=_parada(epocas_max=2))
    assert res["mejor_epoca"] == esperada
    assert res["epocas"] == 2


def test_parada_minimo_quince_y_mejor_epoca_uno(monkeypatch):
    pytest.importorskip("torch")
    v = _v_es()
    _eval_guion(monkeypatch, [[20.0]] + [[20.0]] * 20)
    res = _fit_es(v)
    assert res["epocas"] == 15
    assert res["mejor_epoca"] == 1
    assert res["baja_lr"] == [4]


def test_parada_baja_el_lr_a_las_tres_y_para_a_las_cinco(monkeypatch):
    pytest.importorskip("torch")
    v = _v_es()
    mejor = 100.0 * 0.99**15
    valores = [[100.0 * 0.99**k] for k in range(16)] + [[mejor]] * 10
    _eval_guion(monkeypatch, valores)
    res = _fit_es(v)
    assert res["mejor_epoca"] == 16
    assert res["epocas"] == 21
    assert res["baja_lr"] == [19]
    lrs = [c["lr"] for c in res["curvas"]]
    assert lrs[18] == pytest.approx(1e-3)
    assert lrs[19] == pytest.approx(5e-4)


def test_parada_maximo_sesenta_epocas(monkeypatch):
    pytest.importorskip("torch")
    v = _v_es()
    _eval_guion(monkeypatch, [[100.0 * 0.99**k] for k in range(60)])
    res = _fit_es(v)
    assert res["epocas"] == 60
    assert res["mejor_epoca"] == 60
    assert res["baja_lr"] == []


def test_parada_vigila_el_menor_de_los_tres_ridges(monkeypatch):
    pytest.importorskip("torch")
    v = _v_es()
    _eval_guion(monkeypatch, [[20.0, 19.0, 21.0], [22.0, 18.8, 23.0]])
    res = _fit_es(v, ridges=RIDGES3, parada=_parada(epocas_max=2))
    assert res["curvas"][0]["rmse_pond"] == {
        1e-3: 20.0,
        1e-4: 19.0,
        1e-5: 21.0,
    }
    # El min de la 2 (18,8) mejora el de la 1 (19,0) aunque el 1e-3 empeore.
    assert res["mejor_epoca"] == 2


def test_parada_restaura_los_pesos_de_la_mejor_epoca(monkeypatch):
    pytest.importorskip("torch")
    v = _v_es()
    _eval_guion(monkeypatch, [[20.0], [19.0]] + [[19.0]] * 20)
    res = _fit_es(v, seed=7)
    net2, _a, _b, _h = aedmd.fit_ae(_pares(v, 6, 4), v, _cfg_es(), 0.0, 2, 7, 6)
    for clave, valor in net2.state_dict().items():
        assert np.allclose(
            res["net"].state_dict()[clave].numpy(), valor.numpy(), atol=1e-6
        )


def test_parada_determinista_por_semilla(monkeypatch):
    pytest.importorskip("torch")
    v = _v_es()
    guion = [[20.0], [19.0]] + [[19.0]] * 20
    _eval_guion(monkeypatch, guion)
    r1 = _fit_es(v, seed=3)
    _eval_guion(monkeypatch, guion)
    r2 = _fit_es(v, seed=3)
    assert r1["mejor_epoca"] == r2["mejor_epoca"] == 2
    assert [c["rec"] for c in r1["curvas"]] == pytest.approx(
        [c["rec"] for c in r2["curvas"]], abs=1e-6
    )
    for clave, valor in r1["net"].state_dict().items():
        assert np.allclose(valor.numpy(), r2["net"].state_dict()[clave].numpy(), atol=1e-6)


@pytest.mark.parametrize("beta", [0.0, 0.5])
def test_parada_con_beta_sobre_datos_chicos(beta):
    pytest.importorskip("torch")
    v = _v_es()
    res = _fit_es(v, beta=beta, ridges=RIDGES3, parada=_parada(epocas_max=3))
    assert res["epocas"] == 3
    assert all(c["rmse_pond"] for c in res["curvas"])
    if beta == 0:
        assert all(c["pred"] is None for c in res["curvas"])
    else:
        assert all(c["pred"] is not None for c in res["curvas"])


def test_parada_sin_valid_levanta_value_error():
    pytest.importorskip("torch")
    v = _v_es()
    v.tramos = {"train": (0, 50), "valid": (0, 4)}
    with pytest.raises(ValueError, match="valid"):
        _fit_es(v)


# --- Espacio GEC y busqueda (design 2 y 4, D49) -------------------------------
def test_nueve_configs_gec_en_orden():
    assert len(aedmd.CONFIGS_GEC) == 9
    assert [(c["d"], c["ridge"]) for c in aedmd.CONFIGS_GEC] == [
        (d, r) for d in aedmd.D_GEC for r in aedmd.RIDGES_GEC
    ]
    assert len({(c["d"], c["ridge"]) for c in aedmd.CONFIGS_GEC}) == 9


def test_ventanas_gec_son_las_dieciocho_de_abril_a_septiembre():
    nombres = aedmd.ventanas_gec()
    assert len(nombres) == 18
    assert nombres[0] == "2023-04"
    assert nombres[-1] == "2025-09"
    assert all(int(n.split("-")[1]) in aedmd.MESES_GEC for n in nombres)


class _NetFalso:
    def __init__(self, valor):
        self.valor = float(valor)

    def state_dict(self):
        torch = pytest.importorskip("torch")
        return {"w": torch.tensor([self.valor])}


def _fake_gec(monkeypatch, codigo, conteos=None, llamadas=None, nan_filas=None):
    """Reemplaza `fit_ae_es`, prediccion, reconstruccion, `rmse_pond` e ICAP.

    `codigo(ventana, config, seed)` es el valor que devuelve la red y la
    prediccion; `conteos[valor]` = `(tp, fp, fn, tn)`; `nan_filas[d]` marca
    filas NaN de la prediccion de esa `d`.
    """
    nan_filas = nan_filas or {}

    def fit(
        pares,
        ventana,
        config,
        ridges,
        beta,
        seed,
        pasos,
        parada=None,
        cal=None,
        ridge_cal=None,
    ):
        if llamadas is not None:
            llamadas.append((ventana.nombre, int(config["d"]), seed))
        valor = float(codigo(ventana, config, seed))
        resultado = {
            "net": _NetFalso(valor),
            "mejor_epoca": seed + 1,
            "epocas": seed + 1,
            "baja_lr": [],
            "curvas": [],
            "A": {float(r): np.diag([valor, float(config["d"])]) for r in ridges},
            "B": {float(r): None for r in ridges},
        }
        if cal is not None and str(cal.get("modo", "final")) == "epoca":
            resultado["calibracion"] = {
                "a": [-0.5] * 6,
                "b": [1.25] * 6,
                "c": [0.125] * 6,
                "n": [10] * 6,
                "epoca": seed + 1,
            }
        return resultado

    def predict(ventana, modelo, A, B, h, m, ini, fin):
        arr = np.full((fin - ini + 1, 6), float(modelo.valor))
        d = int(round(float(A[1, 1])))
        for fila in nan_filas.get(d, []):
            arr[fila, :] = np.nan
        return arr

    monkeypatch.setattr(aedmd, "fit_ae_es", fit)
    monkeypatch.setattr(aedmd, "predict_range_ae", predict)
    monkeypatch.setattr(aedmd, "_reconstruccion", lambda *a, **k: (np.zeros((1, 6)), 0.5))
    monkeypatch.setattr(
        aedmd.metrics, "rmse_pond", lambda yt, yp, u: float(np.nanmean(yp))
    )
    if conteos is not None:

        def counts(ventana, pred, tramo, filas=None):
            valor = int(round(float(np.nanmean(pred))))
            if callable(conteos):
                tp, fp, fn, tn = conteos(valor, filas)
            else:
                tp, fp, fn, tn = conteos[valor]
            dias = int(filas.sum()) if filas is not None else tp + fp + fn + tn
            return tp, fp, fn, tn, dias

        monkeypatch.setattr(dmdc, "_icap_counts", counts)


def _configs_dos():
    return [{"d": 16, "ridge": 1e-4}, {"d": 32, "ridge": 1e-4}]


@pytest.mark.parametrize(
    ("p16", "p32", "f1_16", "f1_32", "elegida"),
    [
        (20.0, 21.0, (1, 1, 0, 0), (5, 0, 0, 0), {"d": 32, "ridge": 1e-4}),  # borde 1,05
        (20.0, 21.01, (1, 1, 0, 0), (5, 0, 0, 0), {"d": 16, "ridge": 1e-4}),  # fuera
        (20.0, 21.0, (5, 0, 0, 0), (5, 0, 0, 0), {"d": 16, "ridge": 1e-4}),  # empate
        (20.0, 21.0, (0, 0, 0, 0), (0, 0, 0, 0), {"d": 16, "ridge": 1e-4}),  # sin F1
    ],
)
def test_busqueda_gec_elige_f1_al_cinco_por_ciento(
    monkeypatch, p16, p32, f1_16, f1_32, elegida
):
    v = _ventana()
    valores = {16: p16, 32: p32}
    _fake_gec(
        monkeypatch,
        lambda ventana, config, seed: valores[config["d"]],
        conteos={
            int(round(p16)): f1_16,
            int(round(p32)): f1_32,
            21: f1_32,
        },
    )
    monkeypatch.setattr(aedmd, "RIDGES_GEC", (1e-4,))
    elegida_real, rows, seleccion, _ = aedmd.search_ae_gec(
        [v], _configs_dos(), {**PARAMS, "semillas": 1, "tolerancia": 0.05}
    )
    assert elegida_real == elegida
    assert seleccion["tolerancia"] == 0.05
    assert seleccion["ventanas"] == [v.nombre]


def test_busqueda_gec_todas_puntuan_los_mismos_dias(monkeypatch):
    v = _ventana()
    _fake_gec(
        monkeypatch,
        lambda ventana, config, seed: 20.0,
        conteos=lambda valor, filas: (int(filas.sum()), 0, 0, 0),
        nan_filas={16: [0], 32: [1]},
    )
    monkeypatch.setattr(aedmd, "RIDGES_GEC", (1e-4,))
    _, rows, _, _ = aedmd.search_ae_gec(
        [v], _configs_dos(), {**PARAMS, "semillas": 1}
    )
    dias = {row["dias"] for row in rows}
    assert len(dias) == 1
    assert dias.pop() == (199 - 141 + 1) - 2


def test_busqueda_gec_ensamble_promedia_las_semillas(monkeypatch):
    v = _ventana()
    _fake_gec(
        monkeypatch,
        lambda ventana, config, seed: seed + 1,
        conteos={1: (5, 0, 0, 0), 2: (5, 0, 0, 0), 3: (5, 0, 0, 0)},
    )
    monkeypatch.setattr(aedmd, "RIDGES_GEC", (1e-4,))
    _, rows, _, _ = aedmd.search_ae_gec(
        [v], [{"d": 16, "ridge": 1e-4}], {**PARAMS, "semillas": 3}
    )
    assert rows[0]["puntaje"] == pytest.approx(2.0)
    assert rows[0]["mejor_epoca_mediana"] == 2


def test_busqueda_gec_config_fija_solo_entrena_su_d(monkeypatch):
    v = _ventana()
    ridges = (1e-3, 1e-4, 1e-5)
    monkeypatch.setattr(aedmd, "RIDGES_GEC", ridges)
    fija = {"d": 128, "ridge": 1e-4}
    llamadas: list = []
    _fake_gec(
        monkeypatch,
        lambda ventana, config, seed: 20.0,
        conteos={20: (5, 0, 0, 0)},
        llamadas=llamadas,
    )
    elegida, rows, _, artefactos = aedmd.search_ae_gec(
        [v], [fija], {**PARAMS, "semillas": 1}
    )

    assert llamadas == [(v.nombre, 128, 0)]
    assert elegida == fija
    assert rows[0]["elegida"] is True
    assert set(artefactos["redes"]) == {(v.nombre, 128, 0)}
    red = artefactos["redes"][(v.nombre, 128, 0)]
    assert red["net"].valor == pytest.approx(20.0)

    llamadas_full: list = []
    _fake_gec(
        monkeypatch,
        lambda ventana, config, seed: 20.0,
        conteos={20: (5, 0, 0, 0)},
        llamadas=llamadas_full,
    )
    _, _, _, artefactos_full = aedmd.search_ae_gec(
        [v], aedmd.CONFIGS_GEC, {**PARAMS, "semillas": 1}
    )
    assert {d for (_, d, _) in artefactos_full["redes"]} == {64, 128, 256}
    red_full = artefactos_full["redes"][(v.nombre, 128, 0)]
    assert red["net"].valor == red_full["net"].valor
    assert red["mejor_epoca"] == red_full["mejor_epoca"]


def test_model_gec_config_fija_usa_solo_esa_config(monkeypatch):
    import types

    vistos: dict = {}

    def fake_ventana(frame, nombre, transformacion="ninguna"):
        ventana = _ventana(n=200, train_fin=100)
        ventana.nombre = nombre
        if nombre == "test":
            ventana.tramos = {"train": (0, 100), "test": (101, 199)}
        else:
            ventana.tramos = {"train": (0, 100), "valid": (101, 199)}
        return ventana

    def fake_search(ventanas, configs, params):
        vistos["configs"] = [dict(c) for c in configs]
        fija = dict(configs[0])
        rows = [{"config": dict(fija), "puntaje": 1.0, "elegida": True}]
        return fija, rows, {"ventanas": [v.nombre for v in ventanas]}, {
            "redes": {},
            "curvas": {},
        }

    def fake_repass(ventanas, config, params, busqueda):
        arrays = {}
        for ventana in ventanas:
            for tramo in [t for t in ventana.tramos if t != "ref"]:
                ini, fin = ventana.tramos[tramo]
                arrays[(ventana.nombre, tramo)] = np.zeros((fin - ini + 1, 6))
        test = ventanas[-1]
        ini, fin = test.tramos["test"]
        return {
            "arrays": arrays,
            "reconstruccion": {
                test.nombre: {
                    "rec": np.zeros((fin - ini + 1, 6)),
                    "historiales": [[{"rec": 0.0, "pred": None}]],
                }
            },
            "curvas": {},
            "epocas_test": 1,
            "epoca_baja_lr": None,
            "mejores_epocas": [],
            "test_fits": [],
        }

    def fake_control(ventana_test, elegida, mejor, test_pred, params, busqueda, test_fits):
        vistos["control"] = (dict(elegida), dict(mejor))
        return {}

    monkeypatch.setattr(partition, "windows", lambda: ["2023-04"])
    monkeypatch.setattr(partition, "TEST_WINDOW", "test")
    monkeypatch.setattr(zona_frame, "ventana_data", fake_ventana)
    monkeypatch.setattr(aedmd, "ventanas_gec", lambda: ["2023-04"])
    monkeypatch.setattr(aedmd, "search_ae_gec", fake_search)
    monkeypatch.setattr(aedmd, "repass_ae_gec", fake_repass)
    monkeypatch.setattr(aedmd, "control_test_gec", fake_control)

    fija = {"d": 64, "ridge": 1e-3}
    params = {
        "entradas": ["meteo"],
        "encoder": "mlp",
        "h": H_T,
        "m": M_T,
        "beta": 0.0,
        "semillas": 1,
        "seed": 0,
        "pasos_entrenamiento": 6,
        "busqueda": "gec",
        "tolerancia": 0.05,
        "config_fija": fija,
    }
    frame = types.SimpleNamespace(
        slugs=config.ALL_SERIES,
        meteo_series=tuple(f"met{j}" for j in range(5)),
        calendario=None,
    )

    _predicciones, diagnostic = aedmd.model(frame, params)

    assert vistos["configs"] == [fija]
    assert diagnostic["elegida"] == fija
    assert vistos["control"] == (fija, fija)


def test_busqueda_gec_tres_ridges_comparten_red(monkeypatch):
    v = _ventana()
    llamadas: list = []
    _fake_gec(
        monkeypatch,
        lambda ventana, config, seed: 20.0,
        conteos={20: (5, 0, 0, 0)},
        llamadas=llamadas,
    )
    ridges = (1e-3, 1e-4, 1e-5)
    monkeypatch.setattr(aedmd, "RIDGES_GEC", ridges)
    configs = [{"d": 16, "ridge": r} for r in ridges]
    _, rows, _, artefactos = aedmd.search_ae_gec(
        [v], configs, {**PARAMS, "semillas": 1}
    )
    assert llamadas == [(v.nombre, 16, 0)]
    assert len(artefactos["redes"]) == 1
    red = next(iter(artefactos["redes"].values()))
    assert set(red["A"]) == set(ridges)
    assert {row["config"]["d"] for row in rows} == {16}


def test_busqueda_gec_trae_los_campos_de_configs(monkeypatch):
    v = _ventana()
    _fake_gec(monkeypatch, lambda ventana, config, seed: 20.0, conteos={20: (1, 0, 0, 0)})
    monkeypatch.setattr(aedmd, "RIDGES_GEC", (1e-4,))
    _, rows, _, artefactos = aedmd.search_ae_gec(
        [v], [{"d": 16, "ridge": 1e-4}], {**PARAMS, "semillas": 1}
    )
    assert set(rows[0]) == {
        "config",
        "puntaje",
        "celdas",
        "f1",
        "tp",
        "fp",
        "fn",
        "dias",
        "rmse_rec",
        "lambda_max",
        "mejor_epoca_mediana",
        "en_tolerancia",
        "elegida",
    }
    assert rows[0]["rmse_rec"] == pytest.approx(0.5)
    assert rows[0]["lambda_max"] == pytest.approx(20.0)
    assert set(artefactos) == {"redes", "curvas"}
    assert (v.nombre, 16, 0) in artefactos["curvas"]


# --- Reajuste GEC, epoca mediana y control (design 5 a 7, D49) ----------------
class _RedFalsa:
    """Red de la busqueda: solo lo que lee el reajuste y el control."""

    def __init__(self, valor, mejor_epoca=1, epocas=1, baja_lr=()):
        self.valor = float(valor)
        self.mejor_epoca = int(mejor_epoca)
        self.epocas = int(epocas)
        self.baja_lr = list(baja_lr)


def _ventana_nombre(nombre: str) -> zona_frame.Ventana:
    v = _ventana()
    v.nombre = nombre
    return v


def _ventana_test() -> zona_frame.Ventana:
    v = _ventana_nombre(partition.TEST_WINDOW)
    v.tramos = {"train": (0, 140), "test": (141, 199), "ref": (150, 160)}
    return v


def _operadores_falsos(ridges):
    return {float(r): (np.eye(2), None) for r in ridges}


def _red(valor, mejor_epoca=1, epocas=1, baja_lr=(), ridges=None):
    """Entrada de `busqueda["redes"]`: red, operadores y epocas de la busqueda."""
    ridges = aedmd.RIDGES_GEC if ridges is None else ridges
    return {
        "net": _RedFalsa(valor),
        "A": _operadores_falsos(ridges),
        "B": {float(r): None for r in ridges},
        "mejor_epoca": int(mejor_epoca),
        "epocas": int(epocas),
        "baja_lr": list(baja_lr),
    }


def _fake_repass(monkeypatch, es_fn=None, valor_red=7.0):
    """Reemplaza el entrenamiento y la prediccion; anota a quien entreno."""
    llamadas_es: list = []
    llamadas_fija: list = []

    def fit_es(pares, ventana, config, ridges, beta, seed, pasos, parada=None):
        llamadas_es.append((ventana.nombre, int(seed)))
        if es_fn is not None:
            return es_fn(ventana, seed)
        return {
            "net": _RedFalsa(valor_red),
            "mejor_epoca": int(seed) + 1,
            "epocas": int(seed) + 1,
            "baja_lr": [],
            "A": _operadores_falsos(ridges),
            "B": {float(r): None for r in ridges},
        }

    def fit_fija(
        pares, ventana, config, beta, epocas, seed, pasos, lr_baja_en=None, lr=1e-3
    ):
        llamadas_fija.append(
            {
                "ventana": ventana.nombre,
                "epocas": int(epocas),
                "seed": int(seed),
                "lr_baja_en": lr_baja_en,
                "lr": float(lr),
            }
        )
        return (
            _RedFalsa(1.0),
            np.eye(2),
            None,
            [{"rec": 0.0, "pred": None} for _ in range(int(epocas))],
        )

    def predict(ventana, modelo, A, B, h, m, ini, fin):
        return np.full((fin - ini + 1, 6), float(getattr(modelo, "valor", 0.0)))

    monkeypatch.setattr(aedmd, "fit_ae_es", fit_es)
    monkeypatch.setattr(aedmd, "fit_ae", fit_fija)
    monkeypatch.setattr(aedmd, "predict_range_ae", predict)
    monkeypatch.setattr(aedmd, "_reconstruccion", lambda *a, **k: (np.zeros((10, 6)), 0.0))
    return llamadas_es, llamadas_fija


PARAMS_REPASO = {"beta": 0.0, "semillas": 1, "seed": 0, "pasos_entrenamiento": 6}
CFG_REPASO = {"encoder": "mlp", "h": 12, "m": 4, "d": 16, "ridge": 1e-4}


def test_repass_gec_reutiliza_los_pesos_de_la_busqueda(monkeypatch):
    gec = _ventana_nombre("2023-04")
    otra = _ventana_nombre("2023-02")
    test = _ventana_test()
    monkeypatch.setattr(aedmd, "ventanas_gec", lambda: ["2023-04"])
    llamadas_es, llamadas_fija = _fake_repass(monkeypatch)
    busqueda = {
        "redes": {("2023-04", 16, 0): _red(7.0, 3, 8)},
        "curvas": {},
    }

    repaso = aedmd.repass_ae_gec(
        [gec, otra, test], CFG_REPASO, PARAMS_REPASO, busqueda
    )

    assert ("2023-04", 0) not in llamadas_es
    assert llamadas_es == [("2023-02", 0)]
    assert [c["ventana"] for c in llamadas_fija] == [partition.TEST_WINDOW]
    assert np.allclose(repaso["arrays"][("2023-04", "valid")], 7.0)
    curva = [c for c in repaso["curvas"]["reajuste"] if c["ventana"] == "2023-04"]
    assert curva[0]["origen"] == "busqueda"
    assert curva[0]["mejor_epoca"] == 3


def _ventana_larga(nombre: str, test: bool = False) -> zona_frame.Ventana:
    n = 12 * 168
    train_fin = 10 * 168 - 1
    v = _ventana(n=n, train_fin=train_fin)
    v.nombre = nombre
    if test:
        v.tramos = {
            "train": (0, train_fin),
            "test": (train_fin + 1, n - 1),
            "ref": (train_fin + 10, train_fin + 20),
        }
    return v


def test_search_gec_calibracion_sin_fuga(monkeypatch):
    from sinca.train import calibracion

    v = _ventana_larga("2023-04")
    capturados = []

    def fit(pares, ventana, config, ridges, beta, seed, pasos, parada=None):
        capturados.append(pares)
        return {
            "net": _NetFalso(20.0),
            "mejor_epoca": 1,
            "epocas": 1,
            "baja_lr": [],
            "curvas": [],
            "A": {float(r): np.diag([20.0, 2.0]) for r in ridges},
            "B": {float(r): None for r in ridges},
        }

    def predict(ventana, modelo, A, B, h, m, ini, fin):
        return np.full((fin - ini + 1, 6), float(modelo.valor))

    monkeypatch.setattr(aedmd, "fit_ae_es", fit)
    monkeypatch.setattr(aedmd, "predict_range_ae", predict)
    monkeypatch.setattr(
        aedmd, "_reconstruccion", lambda *a, **k: (np.zeros((1, 6)), 0.5)
    )
    monkeypatch.setattr(aedmd, "RIDGES_GEC", (1e-4,))
    cal = {"modo": "final", "alpha": 0.02, "control": False}
    params = {**PARAMS, "semillas": 1, "calibracion": cal}
    aedmd.search_ae_gec([v], [{"d": 16, "ridge": 1e-4}], params)

    assert len(capturados) == 1
    pares = capturados[0]
    bloques = calibracion.bloques(v, H_T)
    esperada = bloques.mascara_pares(pares.pos)
    assert esperada.all()
    assert len(pares) > 0
    assert len(pares) < len(dmdc.train_pairs(v, H_T, m=M_T))
    base = np.asarray(pares.pos, dtype=int) - 1
    for b_ini, b_fin in bloques.rangos:
        cruza = (base + 24 >= b_ini) & (base - H_T + 1 <= b_fin)
        assert not cruza.any()


def test_repass_gec_calibracion_guarda_ab_y_alternativa(monkeypatch):
    import json

    gec = _ventana_larga("2023-04")
    otra = _ventana_larga("2023-02")
    test = _ventana_larga(partition.TEST_WINDOW, test=True)
    monkeypatch.setattr(aedmd, "ventanas_gec", lambda: ["2023-04"])
    _fake_repass(monkeypatch)

    def predict(ventana, modelo, A, B, h, m, ini, fin):
        serie = np.arange(ini, fin + 1, dtype=float) / 100.0
        return np.tile(serie[:, None], (1, 6)) + float(
            getattr(modelo, "valor", 0.0)
        )

    monkeypatch.setattr(aedmd, "predict_range_ae", predict)
    cal = {"modo": "final", "alpha": 0.02, "control": False}
    params = {
        **PARAMS_REPASO,
        "semillas": 1,
        "seed": 0,
        "calibracion": cal,
    }
    busqueda = {
        "redes": {("2023-04", 16, 0): _red(7.0, 3, 8)},
        "curvas": {},
    }

    repaso = aedmd.repass_ae_gec(
        [gec, otra, test], CFG_REPASO, params, busqueda
    )

    doc = repaso["calibracion"]
    # Guardado y recargado tal como lo lee `calibracion.json`.
    doc = json.loads(json.dumps(doc))
    assert doc["modo"] == "final"
    assert doc["alpha"] == pytest.approx(0.02)
    claves = {(f["ventana"], f["semilla"], f["serie"]) for f in doc["filas"]}
    assert claves == {
        (v.nombre, 0, slug)
        for v in (gec, otra, test)
        for slug in config.ALL_SERIES
    }
    for fila in doc["filas"]:
        assert np.isfinite(fila["a"]) and np.isfinite(fila["b"])
        assert fila["n"] > 0
    assert set(doc["bloques"]) == {gec.nombre, otra.nombre, test.nombre}
    assert doc["bloques"][gec.nombre]["pares_perdidos_pct"] > 0

    bloques_pred = repaso["bloques_predicciones"]
    assert list(bloques_pred.columns) == [
        "ventana",
        "semilla",
        "serie",
        "timestamp",
        "y_true",
        "y_pred",
    ]
    assert set(bloques_pred["ventana"]) == {gec.nombre, otra.nombre, test.nombre}
    assert set(bloques_pred["semilla"]) == {0}
    assert set(bloques_pred["serie"]) == set(config.ALL_SERIES)
    conteos = bloques_pred.groupby(["ventana", "serie"]).size().to_dict()
    for fila in doc["filas"]:
        assert conteos[(fila["ventana"], fila["serie"])] == fila["n"]

    red = busqueda["redes"][("2023-04", 16, 0)]
    assert {"a", "b", "n"} <= set(red["calibracion"])
    fila = next(
        f
        for f in doc["filas"]
        if f["ventana"] == gec.nombre and f["serie"] == config.ALL_SERIES[0]
    )
    assert red["calibracion"]["a"][0] == pytest.approx(fila["a"])
    assert red["calibracion"]["b"][0] == pytest.approx(fila["b"])

    assert set(repaso["alternativa"]) == set(repaso["arrays"])
    difiere = False
    for fila in doc["filas"]:
        if abs(fila["b"] - 1.0) <= 1e-9:
            continue
        tramo = (
            "test" if fila["ventana"] == partition.TEST_WINDOW else "valid"
        )
        s = config.ALL_SERIES.index(fila["serie"])
        clave = (fila["ventana"], tramo)
        if not np.allclose(
            repaso["arrays"][clave][:, s],
            repaso["alternativa"][clave][:, s],
            equal_nan=True,
        ):
            difiere = True
            break
    assert difiere


CAL_EPOCA = {"modo": "epoca", "alpha": 0.02, "control": False}
CAL_EPOCA_CTL = {"modo": "epoca", "alpha": 0.02, "control": True}


def _ajuste_cal_epoca(valores=None):
    valores = valores or {}
    return {
        "a": list(valores.get("a", [-1.0] * 6)),
        "b": list(valores.get("b", [1.5] * 6)),
        "c": list(valores.get("c", [0.2] * 6)),
        "n": list(valores.get("n", [10] * 6)),
    }


def test_fit_ae_epoca_actualiza_por_epoca_y_gradiente_solo_red(monkeypatch):
    torch = pytest.importorskip("torch")
    v = _ventana_larga("2023-04")
    cal = CAL_EPOCA
    pares = aedmd._pares_sin_bloques(v, 6, 4, cal)
    llamadas = []

    def calibrar_epoca(*args, **kwargs):
        llamadas.append(bool(kwargs.get("control", False)))
        return _ajuste_cal_epoca()

    monkeypatch.setattr(aedmd, "_calibrar_epoca", calibrar_epoca)
    vista = {}
    build_original = aedmd.build_net

    def build(encoder, h, m, d):
        red = build_original(encoder, h, m, d)
        vista["red"] = red
        return red

    monkeypatch.setattr(aedmd, "build_net", build)
    params_vistos = []
    AdamOriginal = torch.optim.Adam

    class AdamEspia(AdamOriginal):
        def __init__(self, params, *a, **k):
            lista = list(params)
            params_vistos.extend(lista)
            super().__init__(lista, *a, **k)

    monkeypatch.setattr(torch.optim, "Adam", AdamEspia)
    net, _A, _B, hist = aedmd.fit_ae(
        pares, v, _cfg_es(), 0.0, 5, 0, 6, cal=cal
    )

    assert len(llamadas) == 5
    assert all(valor is False for valor in llamadas)
    ids_red = {id(p) for p in vista["red"].parameters()}
    assert {id(p) for p in params_vistos} == ids_red
    assert {id(p) for p in net.parameters()} == ids_red
    for fila in hist[:3]:
        assert fila["a"] == [0.0] * 6
        assert fila["b"] == [1.0] * 6
        assert fila["c"] == [0.0] * 6
    assert hist[3]["a"] == pytest.approx([-0.3] * 6)
    assert hist[3]["b"] == pytest.approx([1.0 + 0.3 * 0.5] * 6)
    assert hist[3]["c"] == pytest.approx([0.3 * 0.2] * 6)
    assert hist[-1]["a"] == pytest.approx([-0.51] * 6)
    assert hist[-1]["b"] == pytest.approx([1.0 + 0.7 * 0.15 + 0.3 * 0.5] * 6)
    assert hist[-1]["c"] == pytest.approx([0.7 * 0.06 + 0.3 * 0.2] * 6)
    assert all(np.isfinite(f["cal"]) and f["cal"] >= 0 for f in hist)


def test_fit_ae_epoca_control_identidad_y_misma_perdida_epoca_1(monkeypatch):
    pytest.importorskip("torch")
    v = _ventana_larga("2023-04")
    pares = aedmd._pares_sin_bloques(v, 6, 4, CAL_EPOCA)
    monkeypatch.setattr(
        aedmd, "_calibrar_epoca", lambda *a, **k: _ajuste_cal_epoca()
    )
    _, _, _, hist_ep = aedmd.fit_ae(
        pares, v, _cfg_es(), 0.0, 4, 3, 6, cal=CAL_EPOCA
    )
    _, _, _, hist_ctl = aedmd.fit_ae(
        pares, v, _cfg_es(), 0.0, 4, 3, 6, cal=CAL_EPOCA_CTL
    )
    assert hist_ep[0]["a"] == [0.0] * 6
    assert hist_ep[0]["b"] == [1.0] * 6
    assert hist_ep[0]["c"] == [0.0] * 6
    assert hist_ep[0]["cal"] == pytest.approx(hist_ctl[0]["cal"])
    assert hist_ep[0]["rec"] == pytest.approx(hist_ctl[0]["rec"])
    for fila in hist_ctl:
        assert fila["a"] == [0.0] * 6
        assert fila["b"] == [1.0] * 6
        assert fila["c"] == [0.0] * 6
    assert any(abs(x) > 0 for x in hist_ep[-1]["a"])


def test_fit_ae_es_epoca_elige_minimo_calibrado_y_guarda_cal(monkeypatch):
    pytest.importorskip("torch")
    v = _ventana_larga("2023-04")
    pares = aedmd._pares_sin_bloques(v, 6, 4, CAL_EPOCA)
    monkeypatch.setattr(
        aedmd, "_calibrar_epoca", lambda *a, **k: _ajuste_cal_epoca()
    )
    secuencia = iter([[30.0], [10.0], [20.0]])

    def fake_rmse(ventana, net, A, B, h, m, ridges, ini, fin, **kwargs):
        fila = next(secuencia)
        assert kwargs.get("xt") is not None
        assert kwargs.get("gec_mask") is not None
        return {float(r): float(val) for r, val in zip(ridges, fila)}

    monkeypatch.setattr(aedmd, "_rmse_valid", fake_rmse)
    parada = _parada(epocas_min=1, epocas_max=3)
    res = aedmd.fit_ae_es(
        pares,
        v,
        _cfg_es(),
        (1e-4,),
        0.0,
        0,
        6,
        parada,
        cal=CAL_EPOCA,
        ridge_cal=1e-4,
    )
    assert res["mejor_epoca"] == 2
    assert res["epocas"] == 3
    assert res["calibracion"]["epoca"] == 2
    assert {"a", "b", "c", "n", "epoca"} <= set(res["calibracion"])
    assert all(np.isfinite(f["cal"]) for f in res["curvas"])


def test_fit_ae_es_control_selecciona_sin_calibrar(monkeypatch):
    pytest.importorskip("torch")
    v = _ventana_larga("2023-04")
    pares = aedmd._pares_sin_bloques(v, 6, 4, CAL_EPOCA)
    monkeypatch.setattr(
        aedmd, "_calibrar_epoca", lambda *a, **k: _ajuste_cal_epoca()
    )
    vistos = []

    def fake_rmse(ventana, net, A, B, h, m, ridges, ini, fin, **kwargs):
        vistos.append(kwargs.get("datos_cal"))
        return {float(ridges[0]): 10.0}

    monkeypatch.setattr(aedmd, "_rmse_valid", fake_rmse)
    parada = _parada(epocas_min=1, epocas_max=3)
    res = aedmd.fit_ae_es(
        pares,
        v,
        _cfg_es(),
        (1e-4,),
        0.0,
        0,
        6,
        parada,
        cal=CAL_EPOCA_CTL,
        ridge_cal=1e-4,
    )
    assert all(datos is None for datos in vistos)
    assert res["calibracion"]["a"] == [0.0] * 6
    assert res["calibracion"]["b"] == [1.0] * 6
    assert res["calibracion"]["c"] == [0.0] * 6


def test_calibrar_epoca_ajusta_con_prediccion_de_bloques(monkeypatch):
    from sinca.train import calibracion, gec as gec_mod

    v = _ventana_larga("2023-04")
    bloques = calibracion.bloques(v, 6)
    rangos = []

    def predict(ventana, modelo, A, B, h, m, ini, fin):
        rangos.append((ini, fin))
        return np.full((fin - ini + 1, 6), float(ini))

    monkeypatch.setattr(aedmd, "predict_range_ae", predict)
    vistos = []

    def ajustar(y, yhat, x_t, umbral, mask_gec, alpha=calibracion.ALPHA):
        vistos.append(
            (
                np.asarray(y).shape,
                np.asarray(yhat).copy(),
                np.asarray(mask_gec).copy(),
            )
        )
        return -1.0, 1.5, 0.25

    monkeypatch.setattr(calibracion, "ajustar_v241", ajustar)
    xt = calibracion.media_movil_24h(v.raw)
    g = gec_mod.zone_mask(v.index)
    datos = aedmd._calibrar_epoca(
        v, object(), None, None, 6, 4, bloques, 0.02, xt, g
    )

    assert rangos == list(bloques.rangos)
    total = int(bloques.calibracion.sum())
    esperado = np.concatenate(
        [
            np.full(int(bloques.calibracion[ini : fin + 1].sum()), float(ini))
            for ini, fin in bloques.rangos
        ]
    )
    assert len(vistos) == 6
    assert all(forma == (total,) for forma, _, _ in vistos)
    assert all(fila == pytest.approx(esperado) for _, fila, _ in vistos)
    assert datos["a"] == [-1.0] * 6
    assert datos["b"] == [1.5] * 6
    assert datos["c"] == [0.25] * 6
    assert all(n == total for n in datos["n"])


def test_busqueda_gec_calibracion_epoca_expone_trio_y_meta(monkeypatch):
    v = _ventana()
    _fake_gec(
        monkeypatch,
        lambda ventana, config, seed: 20.0,
        conteos={20: (1, 0, 0, 0)},
    )
    monkeypatch.setattr(aedmd, "RIDGES_GEC", (1e-4,))
    params = {
        **PARAMS,
        "semillas": 1,
        "calibracion": CAL_EPOCA,
    }
    _, rows, _, artefactos = aedmd.search_ae_gec(
        [v], [{"d": 16, "ridge": 1e-4}], params
    )

    fila = rows[0]
    assert {"a", "b", "c", "n", "epoca"} <= set(fila)
    assert fila["a"] == [-0.5] * 6
    assert fila["b"] == [1.25] * 6
    assert fila["c"] == [0.125] * 6
    assert fila["n"] == [10] * 6
    assert fila["epoca"] == 1
    meta = artefactos["redes"][(v.nombre, 16, 0)]["calibracion"]
    assert {"a", "b", "c", "n", "epoca"} <= set(meta)
    assert meta["a"] == fila["a"]
    assert meta["epoca"] == 1


def test_repass_gec_mediana_de_las_cien_y_cinco(monkeypatch):
    gec = [f"g{index}" for index in range(18)]
    otras = [f"o{index}" for index in range(17)]
    ventanas = [_ventana_nombre(nombre) for nombre in [*gec, *otras]]
    test = _ventana_test()
    ventanas.append(test)
    monkeypatch.setattr(aedmd, "ventanas_gec", lambda: gec)

    def es_fn(ventana, seed):
        return {
            "net": _RedFalsa(1.0 + seed),
            "mejor_epoca": int(seed) + 2,
            "epocas": 5,
            "baja_lr": [],
            "A": _operadores_falsos(aedmd.RIDGES_GEC),
            "B": {float(r): None for r in aedmd.RIDGES_GEC},
        }

    _llamadas_es, llamadas_fija = _fake_repass(monkeypatch, es_fn)
    redes = {
        (nombre, 16, seed): _red(1.0, 10 + seed)
        for nombre in gec
        for seed in range(3)
    }
    repaso = aedmd.repass_ae_gec(
        ventanas,
        CFG_REPASO,
        {**PARAMS_REPASO, "semillas": 3},
        {"redes": redes, "curvas": {}},
    )

    assert repaso["mejores_epocas"]["n"] == 105
    assert repaso["mejores_epocas"]["min"] == 2
    assert repaso["mejores_epocas"]["max"] == 12
    assert repaso["epocas_test"] == 10
    assert llamadas_fija[0]["epocas"] == 10


def test_mediana_de_epocas_redondea_medio_hacia_arriba():
    assert aedmd._mediana_epocas([2, 3]) == 3
    assert aedmd._mediana_epocas([2, 2, 3]) == 2
    assert aedmd._mediana_epocas([7, 8, 9, 10]) == 9


def test_repass_gec_sin_valid_usa_el_modo_fijo(monkeypatch):
    gec = _ventana_nombre("2023-04")
    sin_valid = _ventana_nombre("2023-01")
    test = _ventana_test()
    monkeypatch.setattr(aedmd, "ventanas_gec", lambda: ["2023-04"])

    def es_fn(ventana, seed):
        if ventana.nombre == "2023-01":
            raise ValueError("sin filas evaluables en valid")
        return {
            "net": _RedFalsa(2.0),
            "mejor_epoca": 8,
            "epocas": 12,
            "baja_lr": [5],
            "A": _operadores_falsos(aedmd.RIDGES_GEC),
            "B": {float(r): None for r in aedmd.RIDGES_GEC},
        }

    _llamadas_es, llamadas_fija = _fake_repass(monkeypatch, es_fn)
    busqueda = {
        "redes": {("2023-04", 16, 0): _red(2.0, 8, 12, [5])},
        "curvas": {},
    }

    repaso = aedmd.repass_ae_gec(
        [gec, sin_valid, test], CFG_REPASO, PARAMS_REPASO, busqueda
    )

    assert repaso["mejores_epocas"]["n"] == 1
    assert repaso["epocas_test"] == 8
    assert repaso["epoca_baja_lr"] == 5
    assert [c["ventana"] for c in llamadas_fija] == ["2023-01", partition.TEST_WINDOW]
    assert all(c["lr_baja_en"] == 5 and c["lr"] == 1e-3 for c in llamadas_fija)
    assert repaso["curvas"]["test"] == {"epocas": 8, "baja_lr_en": 5}


def test_repass_gec_sin_bajada_si_el_lr_baja_despues_de_e(monkeypatch):
    gec = _ventana_nombre("2023-04")
    test = _ventana_test()
    monkeypatch.setattr(aedmd, "ventanas_gec", lambda: ["2023-04"])
    _llamadas_es, llamadas_fija = _fake_repass(monkeypatch)
    busqueda = {
        "redes": {("2023-04", 16, 0): _red(2.0, 8, 12, [12])},
        "curvas": {},
    }

    repaso = aedmd.repass_ae_gec(
        [gec, test], CFG_REPASO, PARAMS_REPASO, busqueda
    )

    assert repaso["epocas_test"] == 8
    assert repaso["epoca_baja_lr"] == 12
    assert repaso["curvas"]["test"]["baja_lr_en"] is None
    assert llamadas_fija[0]["lr_baja_en"] is None


def test_control_gec_misma_d_repite_la_red_y_cambia_solo_a(monkeypatch):
    v = _ventana()
    v.nombre = partition.TEST_WINDOW
    v.tramos = {"train": (0, 140), "test": (141, 199)}

    def no_entrenar(*args, **kwargs):
        raise AssertionError("no debe entrenar de nuevo")

    monkeypatch.setattr(aedmd, "fit_ae", no_entrenar)
    monkeypatch.setattr(aedmd, "_codifica", lambda net, x: np.zeros((len(x), 2)))
    monkeypatch.setattr(
        aedmd,
        "_operadores_ridge",
        lambda z0, c, z1, ridges: {
            float(r): (np.array([[float(r) * 1000.0, 0.0], [0.0, 1.0]]), None)
            for r in ridges
        },
    )
    monkeypatch.setattr(
        aedmd,
        "predict_range_ae",
        lambda ventana, modelo, A, B, h, m, ini, fin: np.full(
            (fin - ini + 1, 6), float(A[0, 0])
        ),
    )
    monkeypatch.setattr(
        dmdc,
        "_tramo_metrics",
        lambda ventana, pred, tramo: {
            "rmse_pond": float(np.nanmean(pred)),
            "f1": None,
            "dias": len(pred),
        },
    )
    ini, fin = v.tramos["test"]
    control = aedmd.control_test_gec(
        v,
        {"d": 16, "ridge": 1e-4},
        {"d": 16, "ridge": 1e-3},
        np.full((fin - ini + 1, 6), 0.5),
        {"encoder": "mlp", "h": 12, "m": 4, **PARAMS_REPASO},
        {"redes": {}},
        [{"net": object()}, {"net": object()}],
    )

    assert control["mejor_rmse"]["config"] == {"d": 16, "ridge": 1e-3}
    assert control["mejor_rmse"]["rmse_pond"] == pytest.approx(1.0)
    assert control["elegida"]["rmse_pond"] == pytest.approx(0.5)


def test_control_gec_otra_d_entrena_con_su_mediana(monkeypatch):
    v = _ventana()
    v.nombre = partition.TEST_WINDOW
    v.tramos = {"train": (0, 140), "test": (141, 199)}
    llamadas: list = []

    def fit(pares, ventana, config, beta, epocas, seed, pasos, lr_baja_en=None, lr=1e-3):
        llamadas.append(
            {
                "d": int(config["d"]),
                "epocas": int(epocas),
                "lr_baja_en": lr_baja_en,
                "lr": float(lr),
                "seed": int(seed),
            }
        )
        return _RedFalsa(seed + 1), np.eye(2), None, []

    monkeypatch.setattr(aedmd, "fit_ae", fit)
    monkeypatch.setattr(
        aedmd,
        "predict_range_ae",
        lambda ventana, modelo, A, B, h, m, ini, fin: np.full(
            (fin - ini + 1, 6), float(modelo.valor)
        ),
    )
    monkeypatch.setattr(
        dmdc,
        "_tramo_metrics",
        lambda ventana, pred, tramo: {
            "rmse_pond": float(np.nanmean(pred)),
            "f1": None,
            "dias": len(pred),
        },
    )
    redes = {}
    for nombre, mejor, baja in (
        ("g1", 4, [3]),
        ("g2", 6, [5]),
        ("g3", 8, [7]),
        ("g4", 10, []),
    ):
        for seed in (0, 1):
            redes[(nombre, 32, seed)] = _red(9.0, mejor, mejor + 1, baja)
    ini, fin = v.tramos["test"]
    control = aedmd.control_test_gec(
        v,
        {"d": 16, "ridge": 1e-4},
        {"d": 32, "ridge": 1e-4},
        np.full((fin - ini + 1, 6), 0.5),
        {"encoder": "mlp", "h": 12, "m": 4, **PARAMS_REPASO, "semillas": 2},
        {"redes": redes},
        [],
    )

    assert [c["epocas"] for c in llamadas] == [7, 7]
    assert [c["lr_baja_en"] for c in llamadas] == [5, 5]
    assert all(c["lr"] == 1e-3 for c in llamadas)
    assert control["mejor_rmse"]["rmse_pond"] == pytest.approx(1.5)
    assert control["elegida"]["rmse_pond"] == pytest.approx(0.5)


# --- AE en modo log (design 6, D51) ------------------------------------------
def _ventana_log(
    n: int = 200, train_fin: int = 140, nombre: str = "sintetica"
) -> zona_frame.Ventana:
    """Ventana sintetica con `log1p` en las 6 series de MP y su tope."""
    ventana = _ventana(n=n, train_fin=train_fin)
    ventana.nombre = nombre
    valores = np.log1p(ventana.raw)
    ventana.media = valores[: train_fin + 1].mean(axis=0)
    desv = valores[: train_fin + 1].std(axis=0)
    ventana.desv = np.where(desv > 0, desv, 1.0)
    ventana.z = (valores - ventana.media) / ventana.desv
    ventana.tope = np.log1p(2.0 * ventana.raw[: train_fin + 1].max(axis=0))
    ventana.transformacion = "log1p"
    return ventana


def test_predict_pasos_ae_promedio_en_z_es_predict_range_ae():
    v = _ventana()
    modelo = _modelo()
    A, B = _operadores(v)
    ini, fin = 20, 100

    x = aedmd.predict_pasos_ae(v, modelo, A, B, H_T, M_T, ini, fin)
    pred = aedmd.predict_range_ae(v, modelo, A, B, H_T, M_T, ini, fin)

    assert x.shape == (fin - ini + 1, aedmd.HORIZONTE, 6)
    z_pasos = ((x - v.media) / v.desv).mean(axis=1)
    np.testing.assert_allclose(z_pasos, (pred - v.media) / v.desv, atol=1e-6)


def test_predict_pasos_ae_mismas_filas_nan():
    v = _ventana()
    v.observado = v.observado.copy()
    v.observado[60, 0] = False  # fila t = 60 interpolada en MP
    modelo = _modelo()
    A, B = _operadores(v)

    x = aedmd.predict_pasos_ae(v, modelo, A, B, H_T, M_T, 20, 100)
    pred = aedmd.predict_range_ae(v, modelo, A, B, H_T, M_T, 20, 100)

    np.testing.assert_array_equal(
        np.isnan(x).all(axis=(1, 2)), np.isnan(pred).all(axis=1)
    )


def test_predict_range_ae_log_es_finalizar_sin_correccion():
    v = _ventana_log()
    modelo = _modelo()
    A, B = _operadores(v)
    ini, fin = 30, 150

    pred = aedmd.predict_range_ae(v, modelo, A, B, H_T, M_T, ini, fin)
    x = aedmd.predict_pasos_ae(v, modelo, A, B, H_T, M_T, ini, fin)

    np.testing.assert_allclose(
        pred, logt.finalizar(x, v.tope), equal_nan=True
    )


def test_ensamble_ae_es_media_en_log_por_paso(monkeypatch):
    pytest.importorskip("torch")
    v = _ventana_log()
    v.tope = np.full(6, 100.0)

    class Net:
        def __init__(self, valor: float) -> None:
            self.valor = valor

    def fit(pares, ventana, config, beta, epocas, seed, pasos):
        return Net(float(seed)), np.eye(2), None, []

    def pasos(ventana, modelo, A, B, h, m, ini, fin):
        return np.full((fin - ini + 1, aedmd.HORIZONTE, 6), modelo.valor)

    monkeypatch.setattr(aedmd, "fit_ae", fit)
    monkeypatch.setattr(aedmd, "predict_pasos_ae", pasos)
    monkeypatch.setattr(
        aedmd, "_reconstruccion", lambda *a, **k: (np.zeros((59, 6)), 0.0)
    )
    config = {"encoder": "mlp", "h": H_T, "m": M_T, "d": 2, "ridge": 1e-3}
    params = {
        "beta": 0.0,
        "epocas": 1,
        "semillas": 3,
        "seed": 0,
        "pasos_entrenamiento": 6,
    }

    res = aedmd.ajustar_semillas(v, config, params)

    ini, fin = v.tramos["valid"]
    media = np.full((fin - ini + 1, aedmd.HORIZONTE, 6), 1.0)
    np.testing.assert_allclose(
        res["pred"], logt.finalizar(media, v.tope), atol=1e-6
    )
    # La media de los expm1 por semilla seria otra cosa.
    sin_log = np.mean([np.expm1(0.0), np.expm1(1.0), np.expm1(2.0)])
    assert res["pred"][0, 0] == pytest.approx(np.expm1(1.0))
    assert res["pred"][0, 0] != pytest.approx(sin_log)


def test_search_ae_en_log_puntua_la_salida_sin_correccion(monkeypatch):
    pytest.importorskip("torch")
    v = _ventana_log(n=200, train_fin=100)
    net = _modelo()
    A = np.eye(D_T) * 0.5

    def fit(*a, **k):
        return net, A, None, []

    monkeypatch.setattr(aedmd, "fit_ae", fit)
    monkeypatch.setattr(
        aedmd, "_reconstruccion", lambda *a, **k: (np.zeros((1, 6)), 0.0)
    )
    params = {
        "encoder": "mlp",
        "h": H_T,
        "m": M_T,
        "beta": 0.0,
        "epocas": 1,
        "semillas": 1,
        "seed": 0,
        "pasos_entrenamiento": 6,
    }
    config = {"d": 2, "ridge": 1e-3}

    _, rows, _ = aedmd.search_ae([v], [config], params)

    ini, fin = v.tramos["valid"]
    pred = aedmd.predict_range_ae(v, net, A, None, H_T, M_T, ini, fin)
    filas = np.isfinite(pred).all(axis=1)
    target = v.target[ini : fin + 1][filas]
    valores = [
        metrics.rmse_pond(target[:, s], pred[filas][:, s], v.umbrales[s])
        for s in range(6)
    ]
    assert rows[0]["puntaje"] == pytest.approx(float(np.mean(valores)))

    x = aedmd.predict_pasos_ae(v, net, A, None, H_T, M_T, ini, fin)
    corregida = logt.finalizar(x, v.tope, np.full((24, 6), 0.5))
    valores_c = [
        metrics.rmse_pond(target[:, s], corregida[filas][:, s], v.umbrales[s])
        for s in range(6)
    ]
    assert rows[0]["puntaje"] != pytest.approx(float(np.mean(valores_c)))


def test_reconstruccion_en_log_es_expm1_y_rmse_en_z_log():
    class Identidad:
        def __init__(self, suma: float = 0.0):
            self.suma = suma

        def encode(self, x):
            return x[:, :6]

        def decode(self, z):
            return z + self.suma

    v = _ventana_log()
    rec, rmse = aedmd._reconstruccion(v, Identidad(), H_T, M_T, 20, 100)
    lo = aedmd._lo(v, H_T, M_T, 20)
    np.testing.assert_allclose(rec[lo - 20 :], v.raw[lo:101], atol=1e-6)
    assert rmse == pytest.approx(0.0, abs=1e-6)

    _, rmse1 = aedmd._reconstruccion(v, Identidad(1.0), H_T, M_T, 20, 100)
    assert rmse1 == pytest.approx(1.0, abs=1e-6)


def _cfg_log_ae() -> dict:
    return {"encoder": "mlp", "h": H_T, "m": M_T, "d": 2, "ridge": 1e-3}


def _params_log_ae() -> dict:
    return {
        "beta": 0.0,
        "epocas": 1,
        "semillas": 1,
        "seed": 0,
        "pasos_entrenamiento": 6,
    }


def test_repass_ae_log_devuelve_dos_salidas_y_el_documento():
    pytest.importorskip("torch")
    v = _ventana_log()

    principal, _rec, alternativa, log_doc = aedmd.repass_ae(
        [v], _cfg_log_ae(), _params_log_ae()
    )

    assert set(principal) == set(alternativa) == {
        (v.nombre, "train"),
        (v.nombre, "valid"),
    }
    for clave, valores in principal.items():
        assert alternativa[clave].shape == valores.shape
        assert np.isfinite(alternativa[clave])[np.isfinite(valores)].all()
    assert not np.allclose(
        principal[(v.nombre, "valid")],
        alternativa[(v.nombre, "valid")],
        equal_nan=True,
    )
    assert log_doc["transformacion"] == "log1p"
    assert set(log_doc["sigma2"][v.nombre]) == set(config.ALL_SERIES)
    assert len(log_doc["sigma2"][v.nombre][config.ALL_SERIES[0]]) == 24
    assert set(log_doc["recortes"][v.nombre]) == {"train", "valid"}
    assert set(log_doc["tope"][v.nombre]) == set(config.ALL_SERIES)
    assert log_doc["sin_corregir"] == []


def test_sigma2_ae_de_una_ventana_no_depende_de_su_valid():
    pytest.importorskip("torch")
    a = _ventana_log()
    b = _ventana_log()
    b.raw[141:] += 100.0
    b.z[141:] -= 3.0

    _, _, _, log_a = aedmd.repass_ae([a], _cfg_log_ae(), _params_log_ae())
    _, _, _, log_b = aedmd.repass_ae([b], _cfg_log_ae(), _params_log_ae())

    assert log_a["sigma2"] == log_b["sigma2"]
    assert log_a["n"] == log_b["n"]


def test_repass_ae_log_cubre_las_37_ventanas(monkeypatch):
    torch = pytest.importorskip("torch")
    torch.manual_seed(0)
    net = aedmd.build_net("mlp", H_T, M_T, 2)

    def fit(*a, **k):
        return net, np.eye(2) * 0.5, None, []

    monkeypatch.setattr(aedmd, "fit_ae", fit)
    ventanas = [
        _ventana_log(n=200, nombre=f"w{i:02d}") for i in range(37)
    ]

    principal, _, _alternativa, log_doc = aedmd.repass_ae(
        ventanas, _cfg_log_ae(), _params_log_ae()
    )

    assert len(principal) == 37 * 2
    assert set(log_doc["sigma2"]) == {ventana.nombre for ventana in ventanas}
    assert set(log_doc["tope"]) == {ventana.nombre for ventana in ventanas}


def _modelo_ae_con_ventanas(monkeypatch, transformacion: str):
    """Aisla `_model_fijo` de los datos: ventanas sinteticas y busqueda falsa."""
    import types

    llamadas: list[str] = []

    def fake_ventana(frame, nombre, transformacion="ninguna"):
        llamadas.append(transformacion)
        if transformacion == "log1p":
            ventana = _ventana_log(n=200, train_fin=100, nombre=nombre)
        else:
            ventana = _ventana(n=200, train_fin=100)
            ventana.nombre = nombre
        ventana.meteo = ventana.meteo.copy()
        if nombre == "test":
            ventana.tramos = {"train": (0, 100), "test": (101, 199)}
        else:
            ventana.tramos = {"train": (0, 100), "valid": (101, 199)}
        return ventana

    def fake_search(ventanas, configs, params, tolerancia=0.02):
        elegida = {"d": 2, "ridge": 1e-3}
        rows = [
            {
                "config": dict(elegida),
                "puntaje": 1.0,
                "celdas": 6,
                "f1": 0.5,
                "tp": 1,
                "fp": 0,
                "fn": 0,
                "dias": 1,
                "rmse_rec": 0.0,
                "lambda_max": 1.0,
                "en_tolerancia": True,
                "elegida": True,
            }
        ]
        seleccion = {
            "criterio": "f1_en_tolerancia",
            "tolerancia": tolerancia,
            "mejor_rmse": dict(elegida),
            "n_en_tolerancia": 1,
            "dias": 1,
        }
        return elegida, rows, seleccion

    monkeypatch.setattr(partition, "windows", lambda: ["v1", "v2"])
    monkeypatch.setattr(partition, "TEST_WINDOW", "test")
    monkeypatch.setattr(zona_frame, "ventana_data", fake_ventana)
    monkeypatch.setattr(aedmd, "search_ae", fake_search)

    params = {
        "entradas": ["meteo"],
        "encoder": "mlp",
        "h": H_T,
        "m": M_T,
        "beta": 0.0,
        "epocas": 1,
        "semillas": 1,
        "seed": 0,
        "paso_ventanas": 3,
        "pasos_entrenamiento": 6,
    }
    if transformacion == "log1p":
        params["transformacion"] = "log1p"
    frame = types.SimpleNamespace(
        slugs=config.ALL_SERIES,
        meteo_series=tuple(f"met{j}" for j in range(5)),
        calendario=None,
    )
    return aedmd.model(frame, params), llamadas


def test_model_ae_log_guarda_alternativa_y_log(monkeypatch):
    pytest.importorskip("torch")
    (predicciones, diagnostic), llamadas = _modelo_ae_con_ventanas(
        monkeypatch, "log1p"
    )

    assert set(llamadas) == {"log1p"}
    assert set(diagnostic["alternativa"]) == set(predicciones)
    for slug in config.ALL_SERIES:
        assert set(diagnostic["alternativa"][slug]) == set(predicciones[slug])
        for clave, serie in diagnostic["alternativa"][slug].items():
            assert serie.index.equals(predicciones[slug][clave].index)
    assert set(diagnostic["log"]["sigma2"]) == {"v1", "v2", "test"}
    for ventana in ("v1", "v2", "test"):
        assert len(diagnostic["log"]["sigma2"][ventana][config.ALL_SERIES[0]]) == 24
        assert set(diagnostic["log"]["recortes"][ventana]) == (
            {"train", "test"} if ventana == "test" else {"train", "valid"}
        )


def test_model_ae_sin_transformacion_no_trae_alternativa_ni_log(monkeypatch):
    pytest.importorskip("torch")
    (_predicciones, diagnostic), llamadas = _modelo_ae_con_ventanas(
        monkeypatch, "ninguna"
    )

    assert set(llamadas) == {"ninguna"}
    assert "alternativa" not in diagnostic
    assert "log" not in diagnostic

