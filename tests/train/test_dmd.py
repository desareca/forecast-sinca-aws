"""Tests de la matematica del DMD (`sinca.train.dmd`, design 4, D28)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.train import config, dmd, partition, zona_frame

TZ = "America/Santiago"
UMBRAL6 = np.array([50.0, 150.0, 50.0, 150.0, 50.0, 150.0])
MEDIA6 = np.zeros(6)
DESV6 = np.ones(6)


# --- Utilidades ---------------------------------------------------------------
def _frame(hours: int = 120, gaps: dict[str, tuple[int, int]] | None = None):
    """Frame de 6 series con huecos `{slug: (inicio, largo)}`."""
    index = pd.date_range(pd.Timestamp("2025-01-01", tz=TZ), periods=hours, freq="h")
    horas = np.arange(hours, dtype=float)
    values = {
        f"s{i}": 10.0 + 3.0 * np.sin(2 * np.pi * horas / 24.0 + i)
        for i in range(6)
    }
    for slug, (ini, largo) in (gaps or {}).items():
        values[slug][ini : ini + largo] = np.nan
    return zona_frame.build(
        {slug: pd.Series(values[slug], index=index) for slug in values},
        {slug: pd.Series(np.zeros(hours), index=index) for slug in values},
    )


def _predict_frame(frame, h: int = 24, ini: int = 30, fin: int = 100) -> np.ndarray:
    """Prediccion con `K` identidad, para aislar la regla del estado inicial."""
    z = frame.values.to_numpy()
    states = dmd.states_in(z, h, ini, fin)
    observado = frame.observado.to_numpy()[ini : fin + 1]
    dim = h * z.shape[1]
    return dmd.predict(np.eye(dim), np.eye(dim), states, observado, MEDIA6, DESV6)


def _sistema(theta: float = np.pi / 12, rho: float = 0.995, n: int = 400):
    """Sistema lineal 2d exacto: `x_{t+1} = A x_t` con autovalores `rho e^{+-i theta}`."""
    t = np.arange(n, dtype=float)
    modo = (rho * np.exp(1j * theta)) ** t
    return np.column_stack([np.real(modo), np.imag(modo)])


# --- Estados y pares (2.1) ----------------------------------------------------
def test_peso_de_un_par_con_episodio():
    concentraciones = np.array([[80.0, 10.0, 20.0, 30.0, 40.0, 45.0]])
    w = dmd.episode_weights(concentraciones, UMBRAL6)

    assert w.tolist() == [31.0]


def test_peso_sin_episodios_es_uno():
    concentraciones = np.array([[10.0, 100.0, 10.0, 100.0, 10.0, 100.0]])
    assert dmd.episode_weights(concentraciones, UMBRAL6).tolist() == [1.0]


def test_ningun_par_usa_filas_fuera_del_tramo():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(200, 6))
    pares = dmd.pairs_in(z, z, h=24, ini=100, fin=150, umbral=UMBRAL6, pesos=True)

    assert len(pares) > 0
    assert pares.pos.min() == 100
    assert pares.pos.max() == 150
    assert np.all(np.isfinite(pares.x0)) and np.all(np.isfinite(pares.x1))


def test_par_con_la_fila_t_interpolada_se_usa():
    frame = _frame(gaps={"s0": (50, 3)})
    z = frame.values.to_numpy()
    pares = dmd.pairs_in(z, z, h=24, ini=30, fin=100, umbral=UMBRAL6)

    # La interpolacion de las filas 50..52 esta en el estado de t; el par existe.
    assert set(range(50, 53)) <= set(pares.pos.tolist())


def test_hueco_largo_deja_sin_pares():
    frame = _frame(gaps={"s0": (50, 5)})
    z = frame.values.to_numpy()
    pares = dmd.pairs_in(z, z, h=24, ini=30, fin=100, umbral=UMBRAL6)

    usados = set(pares.pos.tolist())
    # Cualquier par cuyo estado toque el hueco queda fuera.
    assert not usados & set(range(50, 50 + 24))


def test_estados_apilados_en_orden_t_y_retardos():
    z = np.arange(24.0).reshape(12, 2)
    estados = dmd.delay_states(z, 3)

    assert estados.shape == (10, 6)
    assert estados[0].tolist() == [4.0, 5.0, 2.0, 3.0, 0.0, 1.0]


# --- Ajuste (2.2) -------------------------------------------------------------
def test_sistema_sintetico_recupera_los_autovalores():
    x = _sistema()
    pares = dmd.pairs_in(x, x, h=3, ini=2, fin=len(x) - 1, umbral=np.array([50.0, 150.0]))
    factor = dmd.factorize(pares.x0, pares.x1)
    K = dmd.operator(factor, r=2)

    valores = np.linalg.eigvals(K)
    assert np.allclose(np.sort(np.abs(valores)), 0.995)
    assert np.allclose(np.sort(np.angle(valores)), [-np.pi / 12, np.pi / 12])


def test_recorte_lleva_el_modulo_a_uno_sin_cambiar_el_angulo():
    theta, rho = 0.7, 1.2
    # Rotacion escalada: autovalores rho e^{+-i theta}.
    K = rho * np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])

    out = dmd.recorte(K)
    valores = np.linalg.eigvals(out)
    assert np.allclose(np.abs(valores), 1.0)
    assert np.allclose(np.sort(np.angle(valores)), np.sort([-theta, theta]))


def test_r_mayor_que_el_estado_usa_el_tope():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(120, 2))
    umbral = np.array([50.0, 150.0])
    pares = dmd.pairs_in(z, z, h=2, ini=1, fin=119, umbral=umbral)
    factor = dmd.factorize(pares.x0, pares.x1)

    K = dmd.operator(factor, r=1000)
    assert K.shape == (factor.dim, factor.dim)
    assert np.allclose(K, dmd.operator(factor, factor.dim))


def test_pesos_uno_es_igual_al_ajuste_sin_pesos():
    rng = np.random.default_rng(2)
    x0 = rng.normal(size=(100, 4))
    x1 = rng.normal(size=(100, 4))
    sin = dmd.factorize(x0, x1)
    con = dmd.factorize(x0, x1, np.ones(100))

    assert np.allclose(sin.s, con.s)
    assert np.allclose(dmd.operator(sin, 3), dmd.operator(con, 3))


def test_pesos_cambian_el_operador():
    rng = np.random.default_rng(3)
    x0 = rng.normal(size=(100, 3))
    x1 = rng.normal(size=(100, 3))
    w = np.ones(100)
    w[:10] = 50.0

    sin = dmd.operator(dmd.factorize(x0, x1), 3)
    con = dmd.operator(dmd.factorize(x0, x1, w), 3)
    assert not np.allclose(sin, con)


def test_ridge_escala_con_sigma_uno_y_cambia_k():
    rng = np.random.default_rng(5)
    x0 = rng.normal(size=(120, 4))
    x1 = rng.normal(size=(120, 4))
    factor = dmd.factorize(x0, x1)

    k_exacto = dmd.operator(factor, 4, "exacto")
    k_ridge = dmd.operator(factor, 4, "ridge-1e-2")
    # D29: lambda = epsilon * sigma_1^2, no epsilon a secas.
    lam = 1e-2 * float(factor.s[0]) ** 2
    esperado = factor.M[:4, :4].T * (factor.s[:4] / (factor.s[:4] ** 2 + lam))

    assert np.allclose(k_ridge, esperado)
    assert not np.allclose(k_ridge, k_exacto)


# --- Rollout (2.3) ------------------------------------------------------------
def test_k_identidad_devuelve_el_valor_actual_de_cada_serie():
    rng = np.random.default_rng(4)
    estados = rng.normal(size=(10, 6))

    pred = dmd.predict(np.eye(6), np.eye(6), estados, None, MEDIA6, DESV6)
    assert np.allclose(pred, estados)


def test_equivale_a_iterar_paso_a_paso():
    rng = np.random.default_rng(5)
    K = rng.normal(size=(3, 3)) * 0.5
    estados = rng.normal(size=(5, 3))
    paso = estados.copy()
    total = np.zeros_like(estados)
    for _ in range(dmd.STEPS):
        paso = paso @ K.T
        total += paso
    esperado = total / dmd.STEPS

    pred = dmd.predict(K, np.eye(3), estados, None, np.zeros(3), np.ones(3))
    assert np.allclose(pred, esperado)


def test_estado_con_hueco_largo_sin_prediccion():
    frame = _frame(gaps={"s0": (40, 5)})
    pred = _predict_frame(frame)

    # Posiciones 30..100; el hueco 40..44 ensucia el estado hasta t = 44 + 23.
    assert np.isnan(pred[40 - 30 : 44 + 24 - 30]).all()
    assert np.isfinite(pred[68 - 30 :]).all()


def test_fila_t_interpolada_sin_prediccion():
    frame = _frame(gaps={"s0": (40, 3)})
    pred = _predict_frame(frame)

    # El estado es finito (interpolado), pero t = 40, 41, 42 no estan observadas.
    assert np.isnan(pred[40 - 30 : 43 - 30]).all()


def test_retardo_interpolado_con_prediccion():
    frame = _frame(gaps={"s0": (40, 3)})
    pred = _predict_frame(frame)

    # t = 43: fila observada en las 6 series y el retardo interpolado es valido.
    assert frame.observado.iloc[43].all()
    assert np.isfinite(pred[43 - 30]).all()


def test_prediccion_igual_al_valor_actual_con_k_identidad():
    frame = _frame()
    pred = _predict_frame(frame)
    z = frame.values.to_numpy()

    assert np.allclose(pred, z[30 : 101])


def test_control_desconocido_falla():
    rng = np.random.default_rng(6)
    z = rng.normal(size=(80, 2))
    pares = dmd.pairs_in(z, z, h=2, ini=1, fin=79, umbral=np.array([50.0, 150.0]))
    factor = dmd.factorize(pares.x0, pares.x1)

    with pytest.raises(ValueError, match="control"):
        dmd.operator(factor, 2, "inventado")


def test_el_rollout_reproduce_el_sistema_lineal_sintetico():
    """La base reducida es la de los estados: el rollout predice el sistema."""
    x = _sistema(n=400)
    n = len(x)
    ventana = zona_frame.Ventana(
        nombre="lineal",
        index=pd.date_range(pd.Timestamp("2025-01-01", tz=TZ), periods=n, freq="h"),
        z=x,
        raw=x,
        observado=np.ones((n, 2), dtype=bool),
        target=x,
        media=np.zeros(2),
        desv=np.ones(2),
        umbrales=np.array([50.0, 150.0]),
        tramos={"train": (0, 299), "valid": (300, n - 1)},
    )
    factor = dmd.fit_ventana(ventana, h=1)
    K = dmd.operator(factor, 2)
    U = dmd.basis(factor, 2)

    pred = dmd.predict_range(ventana, K, U, 1, 300, n - 25)
    esperado = np.array(
        [x[t + 1 : t + 25].mean(axis=0) for t in range(300, n - 24)]
    )
    assert np.allclose(pred, esperado, atol=1e-6)


# --- Busqueda y seleccion (3.1) -----------------------------------------------
def _ventana(n: int = 400, sin_target: int | None = None) -> zona_frame.Ventana:
    """Ventana sintetica: train posiciones 0..200 y valid 201..n-1."""
    index = pd.date_range(pd.Timestamp("2025-01-01", tz=TZ), periods=n, freq="h")
    horas = np.arange(n, dtype=float)
    raw = np.column_stack(
        [10.0 + 3.0 * np.sin(2 * np.pi * horas / 24.0 + i) + i for i in range(6)]
    )
    media = raw[:201].mean(axis=0)
    desv = raw[:201].std(axis=0)
    target = 0.9 * raw + 1.0
    if sin_target is not None:
        target[201:, sin_target] = np.nan
    return zona_frame.Ventana(
        nombre="sintetica",
        index=index,
        z=(raw - media) / desv,
        raw=raw,
        observado=np.ones((n, 6), dtype=bool),
        target=target,
        media=media,
        desv=desv,
        umbrales=UMBRAL6,
        tramos={"train": (0, 200), "valid": (201, n - 1)},
    )


def test_las_48_configuraciones_en_orden_fijo():
    configs = dmd.configs()

    assert len(configs) == 48
    assert configs[0] == {"h": 24, "r": 16, "control": "exacto"}
    assert configs[1] == {"h": 24, "r": 16, "control": "recorte"}
    assert configs[-1] == {"h": 72, "r": 128, "control": "ridge-1e-2"}


def test_la_elegida_tiene_el_menor_puntaje_y_es_una_sola():
    elegida, rows = dmd.select_config([_ventana()])

    assert [row["config"] for row in rows] == dmd.configs()
    assert sum(row["elegida"] for row in rows) == 1
    elegida_row = next(row for row in rows if row["elegida"])
    assert elegida_row["config"] == elegida
    assert elegida_row["puntaje"] == min(row["puntaje"] for row in rows)
    # Una configuracion para las 6 series: el puntaje junta sus 6 celdas.
    assert all(row["celdas"] == 6 for row in rows)


def _ventana_hueco() -> zona_frame.Ventana:
    """`_ventana()` con 48 h en NaN dentro de `valid` (posiciones 250..297)."""
    base = _ventana(n=400)
    raw = base.raw.copy()
    z = base.z.copy()
    raw[250:298] = np.nan
    z[250:298] = np.nan
    observado = base.observado.copy()
    observado[250:298] = False
    target = 0.9 * raw + 1.0
    return zona_frame.Ventana(
        nombre="hueco",
        index=base.index,
        z=z,
        raw=raw,
        observado=observado,
        target=target,
        media=base.media,
        desv=base.desv,
        umbrales=base.umbrales,
        tramos=base.tramos,
    )


def test_una_celda_sin_filas_no_entra_en_la_media():
    ventanas = [_ventana(), _ventana(sin_target=5)]

    elegida, rows = dmd.select_config(ventanas)

    assert all(row["celdas"] == 11 for row in rows)
    valores: list[float] = []
    for ventana in ventanas:
        factor = dmd.fit_ventana(ventana, elegida["h"])
        valores.extend(v for v in dmd.score_valid(ventana, factor, elegida) if not np.isnan(v))
    assert len(valores) == 11
    elegida_row = next(row for row in rows if row["elegida"])
    assert np.isclose(elegida_row["puntaje"], float(np.mean(valores)))


# --- Modelo del test (3.2) ----------------------------------------------------
def test_el_puntaje_usa_las_filas_comunes_de_la_ventana():
    ventana = _ventana_hueco()
    configs = [
        {"h": 24, "r": 16, "control": "exacto"},
        {"h": 72, "r": 16, "control": "exacto"},
    ]

    _, rows = dmd.select_config([ventana], configs=configs)
    factores = {h: dmd.fit_ventana(ventana, h) for h in (24, 72)}
    preds = dmd.valid_predictions(ventana, configs, factores)
    filas = dmd.common_rows(preds)
    propias = np.isfinite(preds[0]).all(axis=1)

    assert filas.any()
    assert filas.sum() < propias.sum()  # h=24 sola tendria mas filas
    assert all(row["celdas"] == 6 for row in rows)
    esperado = [
        valor
        for valor in dmd.score_valid(ventana, factores[24], configs[0], filas=filas)
        if not np.isnan(valor)
    ]
    assert np.isclose(rows[0]["puntaje"], float(np.mean(esperado)))
    propio = [v for v in dmd.score_valid(ventana, factores[24], configs[0]) if not np.isnan(v)]
    assert not np.isclose(rows[0]["puntaje"], float(np.mean(propio)))


def _frame_largo() -> zona_frame.ZonaFrame:
    """Frame de las 6 series del ajuste del test hasta el ultimo dia de datos."""
    index = pd.date_range("2024-01-01", "2026-11-22 23:00", freq="h", tz=TZ)
    horas = np.arange(len(index), dtype=float)
    values = {
        slug: pd.Series(20.0 + 5.0 * np.sin(2 * np.pi * horas / 24.0 + i), index=index)
        for i, slug in enumerate(config.ALL_SERIES)
    }
    return zona_frame.build(values, dict(values))


def test_el_modelo_del_test_no_usa_pares_despues_del_corte():
    ventana = zona_frame.ventana_data(_frame_largo(), partition.TEST_WINDOW)
    corte = ventana.tramos["train"][1]

    for h in dmd.DELAYS:
        pares = dmd.train_pairs(ventana, h)
        assert len(pares) > 0
        assert pares.pos.max() == corte
        assert ventana.index[corte] == partition.window_ranges(partition.TEST_WINDOW)["train"][1]


# --- Bootstrap (4.4) ----------------------------------------------------------
def _ventana_boot(nombre: str = "2023-01", n: int = 600) -> zona_frame.Ventana:
    """Ventana con 500 h de `train` y el resto de valid."""
    index = pd.date_range("2023-01-01", periods=n, freq="h", tz=TZ)
    horas = np.arange(n, dtype=float)
    raw = np.column_stack(
        [10.0 + 3.0 * np.sin(2 * np.pi * horas / 24.0 + i) + i for i in range(6)]
    )
    media = raw[:501].mean(axis=0)
    desv = raw[:501].std(axis=0)
    return zona_frame.Ventana(
        nombre=nombre,
        index=index,
        z=(raw - media) / desv,
        raw=raw,
        observado=np.ones((n, 6), dtype=bool),
        target=0.9 * raw + 1.0,
        media=media,
        desv=desv,
        umbrales=UMBRAL6,
        tramos={"train": (0, 500), "valid": (501, n - 1)},
    )


def test_solo_esos_tres_ajustes_tienen_replicas(monkeypatch):
    ventanas = [
        _ventana_boot("2023-01"),
        _ventana_boot("2025-01"),
        _ventana_boot("2023-02"),
        _ventana_boot(partition.TEST_WINDOW),
    ]
    cfg = {"h": 6, "r": 3, "control": "exacto"}
    delays: list[int] = []
    operadores: list[tuple] = []
    train_pairs = dmd.train_pairs
    operator = dmd.operator

    def espia_pares(ventana, h, pesos=False):
        delays.append(h)
        return train_pairs(ventana, h, pesos=pesos)

    def espia_operador(factor, r, control="exacto"):
        operadores.append((r, control))
        return operator(factor, r, control)

    monkeypatch.setattr(dmd, "train_pairs", espia_pares)
    monkeypatch.setattr(dmd, "operator", espia_operador)

    filas = dmd.bootstrap_modes(
        ventanas, cfg, False, n_boot=2, boot_seed=0, slugs=list(config.ALL_SERIES)
    )

    assert set(filas["ventana"]) == {"2023-01", "2025-01", partition.TEST_WINDOW}
    assert sorted(set(filas["replica"])) == [1, 2]
    assert set(filas["semilla"]) == {0}
    # Todas las replicas usan `h`, `r` y control de la configuracion elegida.
    assert set(delays) == {cfg["h"]}
    assert set(operadores) == {(cfg["r"], cfg["control"])}
    assert filas.groupby(["ventana", "replica"])["k"].max().eq(2).all()


def test_bootstrap_sin_replicas_no_escribe_filas():
    filas = dmd.bootstrap_modes(
        [_ventana_boot()], {"h": 6, "r": 2, "control": "exacto"},
        False, n_boot=0, boot_seed=0, slugs=list(config.ALL_SERIES),
    )

    assert filas.empty


def test_misma_semilla_mismos_autovalores():
    ventana = _ventana_boot()
    cfg = {"h": 6, "r": 2, "control": "recorte"}
    slugs = list(config.ALL_SERIES)

    a = dmd.bootstrap_modes([ventana], cfg, False, 2, 7, slugs)
    b = dmd.bootstrap_modes([ventana], cfg, False, 2, 7, slugs)

    assert np.allclose(
        a[["lambda_re", "lambda_im"]].to_numpy(),
        b[["lambda_re", "lambda_im"]].to_numpy(),
    )
    assert a[["ventana", "replica", "k"]].equals(b[["ventana", "replica", "k"]])
