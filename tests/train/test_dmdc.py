"""Tests del DMDc (`sinca.train.dmdc`, design 4 y 5, D38)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.train import aggregate, config, dmdc, dmd, metrics, partition, zona_frame

TZ = "America/Santiago"
UMBRAL6 = np.array([50.0, 150.0, 50.0, 150.0, 50.0, 150.0])


def _ventana(
    n: int = 200,
    meteo: int = 5,
    control: bool = True,
    train_fin: int = 140,
    nombre: str = "sintetica",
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
        meteo=meteo_z,
        meteo_observado=None if meteo_z is None else np.ones(meteo_z.shape, dtype=bool),
        c=c,
    )


# --- Estados y pares (2.1) ----------------------------------------------------
def test_dimension_del_estado_aumentado():
    assert dmdc.state_dim(_ventana(meteo=5), 72) == 6 * 72 + 5 * 24
    assert dmdc.state_dim(_ventana(meteo=0), 72) == 6 * 72


def test_dimension_con_48_retardos_de_meteo():
    assert dmdc.state_dim(_ventana(meteo=5), 144, 48) == 6 * 144 + 5 * 48
    assert dmdc.state_dim(_ventana(meteo=5), 144, 48) == 1104


def test_m_24_es_identico_al_comportamiento_anterior():
    ventana = _ventana()
    h = 6
    ini = 30
    fin = 150

    estados_previos = dmdc.states_in(ventana, h, ini, fin)
    estados_24 = dmdc.states_in(ventana, h, ini, fin, m=24)
    assert np.array_equal(estados_previos, estados_24)
    assert estados_24.shape[1] == 6 * h + 5 * 24

    pares_previos = dmdc.train_pairs(ventana, h)
    pares_24 = dmdc.train_pairs(ventana, h, m=24)
    assert np.array_equal(pares_previos.pos, pares_24.pos)
    assert np.array_equal(pares_previos.x0, pares_24.x0)
    assert np.array_equal(pares_previos.x1, pares_24.x1)

    A, B, V = _sistema_rollout(dmdc.state_dim(ventana, h), seed=3)
    previa = dmdc.predict_range(ventana, A, B, V, h, ini, fin)
    con_24 = dmdc.predict_range(ventana, A, B, V, h, ini, fin, m=24)
    assert np.allclose(previa, con_24, equal_nan=True)


def test_fila_sin_meteo_finita_en_las_m_horas_no_entra():
    ventana = _ventana()
    ventana.meteo = ventana.meteo.copy()
    ventana.meteo[60:65, 0] = np.nan

    pares = dmdc.train_pairs(ventana, h=6, m=48)

    # El hueco 60..64 ensucia el estado de 48 h en los pares 60..112.
    assert 59 in set(pares.pos.tolist())
    assert 113 in set(pares.pos.tolist())
    assert not np.isin(np.arange(60, 113), pares.pos).any()


def test_bloque_de_mp_es_el_de_dmd():
    ventana = _ventana()
    h = 12

    estados = dmdc.states_in(ventana, h, dmdc.METEO_DELAYS - 1, 150)
    mp = dmd.states_in(
        ventana.z, h, dmdc.METEO_DELAYS - 1, 150
    )

    assert np.array_equal(estados[:, : h * 6], mp)
    assert estados.shape[1] == h * 6 + 5 * 24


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


# --- Busqueda y seleccion (3.1) ----------------------------------------------
def _configs_chicos() -> list[dict]:
    """27 configuraciones con `h`, `r` y control chicos para el test."""
    return [
        {"h": h, "r": r, "control": control}
        for h in (3, 4, 5)
        for r in (2, 3, 4)
        for control in dmdc.CONTROLS
    ]


def test_las_27_configuraciones_en_orden_fijo():
    configs = dmdc.configs()

    assert len(configs) == 27
    assert configs[0] == {"h": 48, "r": 64, "control": "ridge-1e-2"}
    assert configs[-1] == {"h": 96, "r": 256, "control": "ridge-1e-4"}
    assert dmdc.CONFIGS == configs


def test_las_72_configuraciones_ampliadas_y_sus_duplicadas():
    configs = dmdc.configs("ampliado")

    assert len(configs) == 72
    unicas = [config for config in configs if config["duplicada_de"] is None]
    duplicadas = [config for config in configs if config["duplicada_de"] is not None]
    assert len(unicas) == 66
    assert len(duplicadas) == 6
    # Las duplicadas son de `h` = 24, con `m` = 24 y 48, y son las de r completo.
    assert all(config["h"] == 24 for config in duplicadas)
    assert {config["m"] for config in duplicadas} == {24, 48}
    assert all(config["r"] == "completo" for config in duplicadas)
    for config in duplicadas:
        original = configs[config["duplicada_de"]]
        assert (original["h"], original["m"], original["control"]) == (
            config["h"],
            config["m"],
            config["control"],
        )
        assert original["r"] == 384


def test_configs_base_son_las_27_de_011_sin_m():
    configs = dmdc.configs("base")

    assert configs == dmdc.configs()
    assert len(configs) == 27
    assert configs[0] == {"h": 48, "r": 64, "control": "ridge-1e-2"}
    assert all("m" not in config for config in configs)


def test_la_elegida_tiene_el_menor_puntaje_y_es_una_sola():
    configs = _configs_chicos()
    elegida, rows = dmdc.select_config([_ventana()], configs=configs)

    assert [row["config"] for row in rows] == configs
    assert len(rows) == 27
    assert sum(row["elegida"] for row in rows) == 1
    elegida_row = next(row for row in rows if row["elegida"])
    assert elegida_row["config"] == elegida
    assert elegida_row["puntaje"] == min(row["puntaje"] for row in rows)
    assert all(row["celdas"] == 6 for row in rows)


def _frame_largo_entradas(monkeypatch) -> zona_frame.ZonaFrame:
    """Frame de las 6 series y 5 de meteo hasta la ultima hora de datos."""
    monkeypatch.setattr(dmdc, "METEO_DELAYS", 3)
    index = pd.date_range("2024-01-01", "2026-11-22 23:00", freq="h", tz=TZ)
    horas = np.arange(len(index), dtype=float)
    values = {
        slug: pd.Series(20.0 + 5.0 * np.sin(2 * np.pi * horas / 24.0 + i), index=index)
        for i, slug in enumerate(config.ALL_SERIES)
    }
    meteo = {
        f"m{j}": pd.Series(5.0 + np.cos(2 * np.pi * horas / 24.0 + j), index=index)
        for j in range(5)
    }
    return zona_frame.build(values, dict(values), meteo=meteo)


def test_el_modelo_del_test_no_usa_pares_despues_del_corte(monkeypatch):
    ventana = zona_frame.ventana_data(
        _frame_largo_entradas(monkeypatch), partition.TEST_WINDOW
    )
    corte = ventana.tramos["train"][1]

    for h in dmdc.DELAYS:
        pares = dmdc.train_pairs(ventana, h)
        assert len(pares) > 0
        assert pares.pos.max() == corte


# --- Busqueda ampliada: F1 por config (2.2) ----------------------------------
def _ventana_f1(n: int = 200, train_fin: int = 140) -> zona_frame.Ventana:
    """Ventana con target alto en todas las horas: cada dia tiene episodio."""
    ventana = _ventana(n=n, train_fin=train_fin)
    ventana.target = np.full_like(ventana.target, 300.0)
    return ventana


def _mock_ampliado(monkeypatch, pred_fn):
    """Aisla `search_ampliado` de la SVD real y cuenta factorizaciones."""
    import types

    llamadas = {"fit": []}

    def fit(ventana, h, pesos=False, m=None):
        llamadas["fit"].append((h, m))
        return types.SimpleNamespace(dim=6 * h + 5 * (m or 24), rank=10**6)

    def operadores(factor, config):
        return (None, None, None)

    def pred(ventana, A, B, V, h, ini, fin, m=None):
        return pred_fn(ventana, ini, fin)

    monkeypatch.setattr(dmdc, "fit_ventana", fit)
    monkeypatch.setattr(dmdc, "_operadores", operadores)
    monkeypatch.setattr(dmdc, "predict_range", pred)
    return llamadas


def _configs_ampliados_chicos() -> list[dict]:
    return [
        {"h": 3, "m": 2, "r": 2, "control": "ridge-1e-4", "duplicada_de": None},
        {"h": 3, "m": 2, "r": "completo", "control": "ridge-1e-4", "duplicada_de": 0},
        {"h": 4, "m": 2, "r": 2, "control": "ridge-1e-4", "duplicada_de": None},
    ]


def test_f1_de_una_prediccion_perfecta_es_uno(monkeypatch):
    ventana = _ventana_f1()
    _mock_ampliado(monkeypatch, lambda v, ini, fin: v.target[ini : fin + 1].copy())
    configs = [
        {"h": 3, "m": 2, "r": 2, "control": "ridge-1e-4", "duplicada_de": None}
    ]

    _, rows, _ = dmdc.search_ampliado([ventana], configs)

    assert rows[0]["f1"] == pytest.approx(1.0)
    assert rows[0]["tp"] > 0 and rows[0]["fp"] == 0 and rows[0]["fn"] == 0
    assert rows[0]["dias"] == rows[0]["tp"] and rows[0]["elegida"]


def test_los_dias_son_los_mismos_para_todas_las_configs(monkeypatch):
    ventana = _ventana_f1()
    _mock_ampliado(monkeypatch, lambda v, ini, fin: v.target[ini : fin + 1].copy())

    _, rows, _ = dmdc.search_ampliado([ventana], _configs_ampliados_chicos())

    assert rows[0]["dias"] > 0
    assert {row["dias"] for row in rows} == {rows[0]["dias"]}


def test_las_duplicadas_repiten_puntaje_y_f1(monkeypatch):
    ventana = _ventana_f1()
    llamadas = _mock_ampliado(
        monkeypatch, lambda v, ini, fin: v.target[ini : fin + 1].copy()
    )

    _, rows, _ = dmdc.search_ampliado([ventana], _configs_ampliados_chicos())

    assert rows[1]["duplicada_de"] == 0
    assert rows[1]["puntaje"] == rows[0]["puntaje"]
    assert rows[1]["f1"] == rows[0]["f1"]
    assert rows[1]["tp"] == rows[0]["tp"]
    assert rows[1]["r_efectivo"] == rows[0]["r_efectivo"]
    # Una sola factorizacion por `(h, m)`.
    assert sorted(llamadas["fit"]) == [(3, 2), (4, 2)]


def test_base_no_calcula_f1_ni_r_efectivo():
    _, rows = dmdc.select_config([_ventana()], configs=_configs_chicos())

    for row in rows:
        assert "f1" not in row
        assert "r_efectivo" not in row
        assert "en_tolerancia" not in row


def test_configs_ampliados_traen_los_campos(monkeypatch):
    ventana = _ventana_f1()
    _mock_ampliado(monkeypatch, lambda v, ini, fin: v.target[ini : fin + 1].copy())

    _, rows, seleccion = dmdc.search_ampliado(
        [ventana], _configs_ampliados_chicos()
    )

    for campo in ("f1", "tp", "fp", "fn", "dias", "en_tolerancia", "r_efectivo", "duplicada_de"):
        assert campo in rows[0]
    assert rows[0]["duplicada_de"] is None
    assert rows[1]["duplicada_de"] == 0
    assert set(seleccion) == {
        "criterio",
        "tolerancia",
        "mejor_rmse",
        "n_en_tolerancia",
        "dias",
    }
    assert seleccion["criterio"] == "f1_en_tolerancia"
    assert seleccion["tolerancia"] == 0.02


# --- Seleccion por F1 (2.3) --------------------------------------------------
def _fila(puntaje, f1):
    return {
        "config": {"puntaje": puntaje},
        "puntaje": puntaje,
        "f1": f1,
        "en_tolerancia": False,
        "elegida": False,
    }


def test_elige_el_mayor_f1_dentro_de_la_tolerancia():
    rows = [_fila(18.0, 0.70), _fila(18.3, 0.75), _fila(18.5, 0.90)]

    assert dmdc.choose_elegida(rows) == 1
    assert [row["en_tolerancia"] for row in rows] == [True, True, False]


def test_empate_de_f1_gana_el_menor_puntaje():
    rows = [_fila(18.30, 0.80), _fila(18.10, 0.80), _fila(18.00, 0.60)]

    assert dmdc.choose_elegida(rows) == 1


def test_sin_f1_gana_el_menor_puntaje():
    rows = [_fila(18.30, None), _fila(18.00, None), _fila(18.20, None)]

    assert dmdc.choose_elegida(rows) == 1


def test_el_borde_exacto_de_la_tolerancia_entra():
    tope = 1.02 * 18.0
    rows = [_fila(18.0, 0.60), _fila(tope, 0.90)]

    assert dmdc.choose_elegida(rows) == 1
    assert rows[1]["en_tolerancia"] is True


# --- Control de test (2.4) ---------------------------------------------------
def _ventana_test(n: int = 200, train_fin: int = 100) -> zona_frame.Ventana:
    ventana = _ventana(n=n, train_fin=train_fin)
    ventana.tramos = {"train": (0, train_fin), "test": (train_fin + 1, n - 1)}
    return ventana


def _pred_test(ventana: zona_frame.Ventana, factor: float = 1.1) -> np.ndarray:
    ini, fin = ventana.tramos["test"]
    return ventana.target[ini : fin + 1] * factor


def test_control_test_con_mejor_igual_repite_el_valor(monkeypatch):
    ventana = _ventana_test()
    elegida = {"h": 4, "m": 2, "r": 2, "control": "ridge-1e-4", "duplicada_de": None}
    llamadas = {"fit": 0}

    def fit(*args, **kwargs):
        llamadas["fit"] += 1
        return None

    monkeypatch.setattr(dmdc, "fit_ventana", fit)

    resultado = dmdc.control_test(
        ventana, elegida, dict(elegida), _pred_test(ventana)
    )

    assert resultado["mejor_rmse"] == resultado["elegida"]
    assert llamadas["fit"] == 0


def test_control_test_con_mejor_distinta_ajusta_una_vez_mas(monkeypatch):
    ventana = _ventana_test()
    elegida = {"h": 4, "m": 2, "r": 2, "control": "ridge-1e-4", "duplicada_de": None}
    mejor = {"h": 3, "m": 2, "r": 2, "control": "ridge-1e-4", "duplicada_de": None}
    llamadas = {"fit": 0}
    sentinel = object()

    def fit(*args, **kwargs):
        llamadas["fit"] += 1
        return sentinel

    monkeypatch.setattr(dmdc, "fit_ventana", fit)
    monkeypatch.setattr(dmdc, "_operadores", lambda factor, config: (None, None, None))

    ini, fin = ventana.tramos["test"]

    def pred(ventana, A, B, V, h, ini_, fin_, m=None):
        return np.zeros((fin - ini + 1, 6))

    monkeypatch.setattr(dmdc, "predict_range", pred)

    resultado = dmdc.control_test(ventana, elegida, mejor, _pred_test(ventana))

    assert llamadas["fit"] == 1
    assert resultado["mejor_rmse"]["config"] == mejor
    assert resultado["elegida"]["config"] == elegida


def test_control_test_de_la_elegida_coincide_con_las_metricas():
    ventana = _ventana_test()
    elegida = {"h": 4, "m": 2, "r": 2, "control": "ridge-1e-4", "duplicada_de": None}
    pred = _pred_test(ventana)

    resultado = dmdc.control_test(ventana, elegida, dict(elegida), pred)
    ini, fin = ventana.tramos["test"]
    target = ventana.target[ini : fin + 1]
    esperados = [
        metrics.rmse_pond(target[:, s], pred[:, s], ventana.umbrales[s])
        for s in range(target.shape[1])
    ]
    assert resultado["elegida"]["rmse_pond"] == pytest.approx(np.mean(esperados))

    per_serie = {}
    for i, slug in enumerate(config.ALL_SERIES):
        frame = pd.DataFrame(
            {
                "ventana": ventana.nombre,
                "tramo": "test",
                "timestamp": ventana.index[ini : fin + 1],
                "y_true": target[:, i],
                "y_pred": pred[:, i],
            }
        )
        per_serie[slug] = (frame, config.SERIES[slug][1])
    tp, fp, fn, tn = aggregate.episode_counts(aggregate.zone_frame(per_serie))
    f1 = None if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)
    assert resultado["elegida"]["f1"] == f1
    assert resultado["elegida"]["dias"] == tp + fp + fn + tn


# --- DMDc en modo log (design 5, D51) ----------------------------------------
def _ventana_log(
    n: int = 200,
    meteo: int = 5,
    train_fin: int = 140,
    nombre: str = "sintetica-log",
) -> zona_frame.Ventana:
    """Ventana sintetica con `log1p` en las 6 series de MP y su tope."""
    ventana = _ventana(
        n=n, meteo=meteo, control=False, train_fin=train_fin, nombre=nombre
    )
    valores = np.log1p(ventana.raw)
    ventana.media = valores[: train_fin + 1].mean(axis=0)
    desv = valores[: train_fin + 1].std(axis=0)
    ventana.desv = np.where(desv > 0, desv, 1.0)
    ventana.z = (valores - ventana.media) / ventana.desv
    ventana.tope = np.log1p(2.0 * ventana.raw[: train_fin + 1].max(axis=0))
    ventana.transformacion = "log1p"
    return ventana


def test_predict_pasos_promedio_en_z_es_predict():
    ventana = _ventana(meteo=0)
    A, _, V = _sistema_rollout(6)
    t = 40
    estados = ventana.z[t : t + 1]

    x = dmdc.predict_pasos(
        estados,
        ventana.observado[t : t + 1],
        None,
        A,
        None,
        V,
        ventana.media,
        ventana.desv,
    )
    pred = dmdc.predict(
        estados,
        ventana.observado[t : t + 1],
        None,
        A,
        None,
        V,
        ventana.media,
        ventana.desv,
    )

    assert x.shape == (1, dmdc.STEPS, 6)
    z_pasos = ((x[0] - ventana.media) / ventana.desv).mean(axis=0)
    z_pred = (pred[0] - ventana.media) / ventana.desv
    np.testing.assert_allclose(z_pasos, z_pred, atol=1e-6)


def test_predict_pasos_mismas_filas_nan_que_predict():
    ventana = _ventana()
    ventana.meteo = ventana.meteo.copy()
    ventana.meteo[25:30, 0] = np.nan
    A, _, V = _sistema_rollout(dmdc.state_dim(ventana, 6))
    ini, fin = 24, 80

    pred = dmdc.predict_range(ventana, A, None, V, 6, ini, fin)
    x = dmdc.predict_pasos(
        dmdc.states_in(ventana, 6, ini, fin),
        ventana.observado[ini : fin + 1],
        None,
        A,
        None,
        V,
        ventana.media,
        ventana.desv,
    )

    np.testing.assert_array_equal(
        np.isnan(x).all(axis=(1, 2)), np.isnan(pred).all(axis=1)
    )


def test_predict_pasos_rechaza_el_control():
    A, B, V = _sistema_rollout(6)
    with pytest.raises(ValueError, match="control"):
        dmdc.predict_pasos(
            np.zeros((1, 6)),
            np.ones((1, 6), dtype=bool),
            np.zeros((24, 1)),
            A,
            B,
            V,
            np.zeros(6),
            np.ones(6),
        )


def test_predict_range_log_es_la_salida_sin_correccion():
    from sinca.train import logt

    ventana = _ventana_log(meteo=0)
    A, _, V = _sistema_rollout(dmdc.state_dim(ventana, 6))
    h, ini, fin = 6, 30, 150

    pred = dmdc.predict_range(ventana, A, None, V, h, ini, fin)
    x = dmdc.predict_pasos(
        dmdc.states_in(ventana, h, ini, fin),
        ventana.observado[ini : fin + 1],
        None,
        A,
        None,
        V,
        ventana.media,
        ventana.desv,
    )

    np.testing.assert_allclose(pred, logt.finalizar(x, ventana.tope), equal_nan=True)


def _config_log_base(**cambio) -> dict:
    config = {"h": 3, "m": 2, "r": 2, "control": "ridge-1e-4", "duplicada_de": None}
    config.update(cambio)
    return config


def test_search_ampliado_en_log_usa_la_salida_sin_correccion():
    from sinca.train import logt

    ventana = _ventana_log()
    cfg = _config_log_base(m=5)

    _, rows, _ = dmdc.search_ampliado([ventana], [dict(cfg)])

    factor = dmdc.fit_ventana(ventana, cfg["h"], m=cfg["m"])
    A, B, V = dmdc._operadores(factor, cfg)
    ini, fin = ventana.tramos["valid"]
    pred = dmdc.predict_range(ventana, A, B, V, cfg["h"], ini, fin, m=cfg["m"])
    filas = np.isfinite(pred).all(axis=1)
    correccion = np.full((dmdc.STEPS, 6), 0.5)
    x = dmdc.predict_pasos(
        dmdc.states_in(ventana, cfg["h"], ini, fin, cfg["m"]),
        ventana.observado[ini : fin + 1],
        None,
        A,
        B,
        V,
        ventana.media,
        ventana.desv,
    )
    corregida = logt.finalizar(x, ventana.tope, correccion)
    assert not np.allclose(pred[filas], corregida[filas], equal_nan=True)

    target = ventana.target[ini : fin + 1][filas]
    valores = [
        metrics.rmse_pond(target[:, s], pred[filas][:, s], ventana.umbrales[s])
        for s in range(6)
    ]
    assert rows[0]["puntaje"] == pytest.approx(float(np.mean(valores)))
    assert rows[0]["elegida"] is True


def test_configs_ampliados_en_log_traen_los_mismos_campos():
    ventana_log = _ventana_log()
    _, rows_log, _ = dmdc.search_ampliado([ventana_log], [_config_log_base(m=5)])
    _, rows_base, _ = dmdc.search_ampliado([_ventana()], [_config_log_base(m=5)])

    assert set(rows_log[0]) == set(rows_base[0])


def _fake_frame():
    import types

    return types.SimpleNamespace(
        slugs=config.ALL_SERIES, meteo_series=(), calendario=None
    )


def _modelo_con_ventanas(monkeypatch, transformacion: str, extra: dict | None = None):
    """Aisla `model` de los datos: ventanas sinteticas y busqueda falsa."""
    llamadas: list[str] = []

    def fake_ventana(frame, nombre, transformacion="ninguna"):
        llamadas.append(transformacion)
        ventana = (
            _ventana_log(n=200, meteo=0, train_fin=100, nombre=nombre)
            if transformacion == "log1p"
            else _ventana(n=200, meteo=0, control=False, train_fin=100, nombre=nombre)
        )
        if nombre == "test":
            ventana.tramos = {"train": (0, 100), "test": (101, 199)}
        else:
            ventana.tramos = {"train": (0, 100), "valid": (101, 199)}
        return ventana

    def fake_search(ventanas, configs, pesos=False, tolerancia=0.02):
        elegida = _config_log_base()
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
                "r_efectivo": 2,
                "duplicada_de": None,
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
    monkeypatch.setattr(dmdc, "search_ampliado", fake_search)

    params = {"entradas": ["meteo"], "pesos": False, "n_boot": 0}
    if transformacion == "log1p":
        params.update({"transformacion": "log1p", "espacio": "ampliado"})
    if extra:
        params.update(extra)
    return dmdc.model(_fake_frame(), params), llamadas


def test_model_log_guarda_alternativa_log_y_la_replica_0(monkeypatch):
    (predicciones, diagnostic), llamadas = _modelo_con_ventanas(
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
    assert set(diagnostic["modos"]["replica"]) == {0}
    assert diagnostic["n_boot"] == 0


def test_model_sin_transformacion_no_trae_alternativa_ni_log(monkeypatch):
    (predicciones, diagnostic), llamadas = _modelo_con_ventanas(
        monkeypatch, "ninguna"
    )

    assert set(llamadas) == {"ninguna"}
    assert "alternativa" not in diagnostic
    assert "log" not in diagnostic


def test_model_calibracion_final_entrega_alternativa_y_documento(monkeypatch):
    cal = {"modo": "final", "alpha": 0.02, "control": False}
    (predicciones, diagnostic), _ = _modelo_con_ventanas(
        monkeypatch, "ninguna", extra={"calibracion": cal}
    )

    assert "log" not in diagnostic
    doc = diagnostic["archivos"]["calibracion"]
    assert doc["modo"] == "final"
    assert doc["alpha"] == 0.02
    assert doc["control"] is False
    claves = {(fila["ventana"], fila["serie"]) for fila in doc["filas"]}
    assert claves == {
        (ventana, slug)
        for ventana in ("v1", "v2", "test")
        for slug in config.ALL_SERIES
    }
    for fila in doc["filas"]:
        assert np.isfinite(fila["a"])
        assert np.isfinite(fila["b"])
        assert fila["n"] > 0

    distinta = False
    for fila in doc["filas"]:
        if abs(fila["b"] - 1.0) <= 1e-6:
            continue
        slug, ventana = fila["serie"], fila["ventana"]
        for clave, calibrada in predicciones[slug].items():
            if clave[0] != ventana:
                continue
            sin = diagnostic["alternativa"][slug][clave]
            ok = calibrada.notna() & sin.notna()
            if ok.any() and not np.allclose(
                calibrada[ok], sin[ok], equal_nan=True
            ):
                distinta = True
                break
    assert distinta
    # La calibrada es `max(0, a + b*yhat)` de la alternativa, por serie.
    for fila in doc["filas"]:
        slug, ventana = fila["serie"], fila["ventana"]
        for clave, sin in diagnostic["alternativa"][slug].items():
            if clave[0] != ventana:
                continue
            esperada = np.maximum(0.0, fila["a"] + fila["b"] * sin.to_numpy())
            assert np.allclose(
                predicciones[slug][clave].to_numpy(), esperada, equal_nan=True
            )


def test_model_sin_calibracion_no_escribe_calibracion(monkeypatch):
    (_, diagnostic), _ = _modelo_con_ventanas(monkeypatch, "ninguna")

    assert "archivos" not in diagnostic
    assert "alternativa" not in diagnostic


def test_repass_log_devuelve_dos_salidas_y_el_documento():
    ventana = _ventana_log()
    cfg = _config_log_base(m=5)

    principal, alternativa, log_doc = dmdc.repass(
        [ventana], cfg, slugs=config.ALL_SERIES
    )

    assert set(principal) == set(alternativa) == {
        (ventana.nombre, "train"),
        (ventana.nombre, "valid"),
    }
    for clave, valores in principal.items():
        assert alternativa[clave].shape == valores.shape
        assert np.isfinite(alternativa[clave])[np.isfinite(valores)].all()
    assert not np.allclose(
        principal[(ventana.nombre, "valid")],
        alternativa[(ventana.nombre, "valid")],
        equal_nan=True,
    )
    assert log_doc["transformacion"] == "log1p"
    assert set(log_doc["sigma2"][ventana.nombre]) == set(config.ALL_SERIES)
    assert len(log_doc["sigma2"][ventana.nombre][config.ALL_SERIES[0]]) == 24
    assert set(log_doc["recortes"][ventana.nombre]) == {"train", "valid"}
    assert log_doc["sin_corregir"] == []


def test_sigma2_de_una_ventana_no_depende_de_su_valid():
    import copy

    a = _ventana_log()
    b = copy.deepcopy(a)
    b.raw[141:] += 100.0
    b.z[141:] -= 3.0

    cfg = _config_log_base(m=5)
    _, _, log_a = dmdc.repass([a], cfg, slugs=config.ALL_SERIES)
    _, _, log_b = dmdc.repass([b], cfg, slugs=config.ALL_SERIES)

    assert log_a["sigma2"] == log_b["sigma2"]
    assert log_a["n"] == log_b["n"]


def test_repass_log_cubre_las_37_ventanas():
    ventanas = [
        _ventana_log(n=200, meteo=5, train_fin=140, nombre=f"w{i:02d}")
        for i in range(37)
    ]

    principal, alternativa, log_doc = dmdc.repass(
        ventanas, _config_log_base(m=5), slugs=config.ALL_SERIES
    )

    assert len(principal) == 37 * 2
    assert set(log_doc["sigma2"]) == {ventana.nombre for ventana in ventanas}
    assert set(log_doc["tope"]) == {ventana.nombre for ventana in ventanas}


def test_bootstrap_con_n_boot_cero_no_trae_replicas():
    ventana = _ventana_boot()
    cfg = {"h": 6, "r": 2, "control": "ridge-1e-4"}

    filas = dmdc.bootstrap_modes(
        [ventana], cfg, False, 0, 0, list(config.ALL_SERIES)
    )

    assert len(filas) == 0

def _ventana_boot(nombre: str = "2023-01") -> zona_frame.Ventana:
    return _ventana(n=600, train_fin=500, nombre=nombre)


def test_bootstrap_solo_en_los_tres_ajustes(monkeypatch):
    ventanas = [
        _ventana_boot("2023-01"),
        _ventana_boot("2025-01"),
        _ventana_boot("2023-02"),
        _ventana_boot("test"),
    ]
    cfg = {"h": 6, "r": 3, "control": "ridge-1e-4"}
    delays: list[int] = []
    operadores: list[tuple] = []
    train_pairs = dmdc.train_pairs
    operator = dmdc.operator

    def espia_pares(ventana, h, pesos=False, m=None):
        delays.append(h)
        return train_pairs(ventana, h, pesos=pesos, m=m)

    def espia_operador(factor, r, control):
        operadores.append((r, control))
        return operator(factor, r, control)

    monkeypatch.setattr(dmdc, "train_pairs", espia_pares)
    monkeypatch.setattr(dmdc, "operator", espia_operador)

    filas = dmdc.bootstrap_modes(
        ventanas, cfg, False, n_boot=2, boot_seed=0, slugs=list(config.ALL_SERIES)
    )

    assert set(filas["ventana"]) == {"2023-01", "2025-01", "test"}
    assert sorted(set(filas["replica"])) == [1, 2]
    assert set(filas["semilla"]) == {0}
    assert set(delays) == {cfg["h"]}
    assert set(operadores) == {(cfg["r"], cfg["control"])}


def test_bootstrap_rank_completo():
    ventana = _ventana_boot()
    cfg = {"h": 6, "r": "completo", "control": "ridge-1e-4"}
    filas = dmdc.bootstrap_modes(
        [ventana], cfg, False, 2, 7, list(config.ALL_SERIES)
    )
    dim = dmdc.state_dim(ventana, 6)
    ref = dmdc.bootstrap_modes(
        [ventana], dict(cfg, r=dim), False, 2, 7, list(config.ALL_SERIES)
    )

    assert len(filas)
    assert np.allclose(
        filas[["lambda_re", "lambda_im"]].to_numpy(),
        ref[["lambda_re", "lambda_im"]].to_numpy(),
    )


def test_bootstrap_misma_semilla_mismos_autovalores():
    ventana = _ventana_boot()
    cfg = {"h": 6, "r": 2, "control": "ridge-1e-4"}

    a = dmdc.bootstrap_modes([ventana], cfg, False, 2, 7, list(config.ALL_SERIES))
    b = dmdc.bootstrap_modes([ventana], cfg, False, 2, 7, list(config.ALL_SERIES))

    assert np.allclose(
        a[["lambda_re", "lambda_im"]].to_numpy(),
        b[["lambda_re", "lambda_im"]].to_numpy(),
    )
    assert a[["ventana", "replica", "k"]].equals(b[["ventana", "replica", "k"]])

