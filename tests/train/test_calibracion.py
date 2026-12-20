"""Tests de la calibracion local y los bloques apartados (D65, design 1 y 2)."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from sinca.train import calibracion, config, dmdc
from sinca.train.zona_frame import Ventana

TZ = "America/Santiago"


# --- Formula de calibracion ---------------------------------------------------
def test_pesos_dispara_con_el_exceso() -> None:
    w = calibracion.pesos([0.0, 50.0, 100.0], 50.0, 0.02)
    assert w.tolist() == pytest.approx([1.0, 1.0, 2.0])
    w10 = calibracion.pesos([0.0, 160.0], 150.0, 0.02)
    assert w10.tolist() == pytest.approx([1.0, 1.2])


def test_ajustar_coincide_con_lstsq_ponderado() -> None:
    rng = np.random.default_rng(0)
    yhat = np.linspace(5.0, 120.0, 80)
    y = 3.0 + 0.8 * yhat + rng.normal(0.0, 2.0, size=yhat.size)
    umbral = 50.0
    a, b = calibracion.ajustar(y, yhat, umbral, 0.02)
    w = 1.0 + 0.02 * np.maximum(0.0, y - umbral)
    raiz = np.sqrt(w)
    x = np.column_stack([np.ones_like(yhat), yhat]) * raiz[:, None]
    sol = np.linalg.lstsq(x, y * raiz, rcond=None)[0]
    assert a == pytest.approx(sol[0], abs=1e-9)
    assert b == pytest.approx(sol[1], abs=1e-9)


def test_filas_no_finitas_se_ignoran() -> None:
    yhat = np.array([10.0, 20.0, 30.0, 40.0])
    y = np.array([12.0, 22.0, 32.0, 42.0])
    limpio = calibracion.ajustar(y, yhat, 50.0, 0.02)
    assert limpio == pytest.approx((2.0, 1.0))
    y_ruido = np.array([12.0, np.nan, 32.0, 42.0])
    yhat_ruido = np.array([10.0, 20.0, 30.0, np.inf])
    # Quedan las filas finitas (12, 10) y (32, 30), que dan a=2, b=1.
    sucio = calibracion.ajustar(y_ruido, yhat_ruido, 50.0, 0.02)
    assert sucio == pytest.approx((2.0, 1.0))


def test_caso_degenerado_devuelve_identidad() -> None:
    assert calibracion.ajustar([10.0, 20.0, 30.0], [5.0, 5.0, 5.0], 50.0) == (
        0.0,
        1.0,
    )
    assert calibracion.ajustar([], [], 50.0) == (0.0, 1.0)
    assert calibracion.ajustar([np.nan, np.inf], [1.0, 2.0], 50.0) == (0.0, 1.0)


def test_salida_no_negativa() -> None:
    salida = calibracion.aplicar(np.array([-100.0, 0.0, 2.0, np.nan]), 1.0, 1.0)
    assert salida[0] == 0.0
    assert salida[1] == pytest.approx(1.0)
    assert salida[2] == pytest.approx(3.0)
    assert np.isnan(salida[3])
    assert np.all(salida[np.isfinite(salida)] >= 0.0)


def test_actualizar_identidad_epocas_1_a_3() -> None:
    for epoca in (1, 2, 3):
        assert calibracion.actualizar((0.5, 1.4), (100.0, -5.0), epoca) == (
            0.0,
            1.0,
        )


def test_actualizar_mezcla_suave() -> None:
    a, b = calibracion.actualizar((0.0, 1.0), (4.0, 3.0), 4)
    assert a == pytest.approx(0.3 * 4.0)
    assert b == pytest.approx(1.0 + 0.3 * (3.0 - 1.0))


def test_actualizar_acota_b() -> None:
    _, b_alto = calibracion.actualizar((0.0, 2.0), (0.0, 5.0), 4)
    assert b_alto == pytest.approx(2.0)
    _, b_bajo = calibracion.actualizar((0.0, 0.5), (0.0, -3.0), 4)
    assert b_bajo == pytest.approx(0.5)
    for vigente in (0.5, 1.0, 2.0):
        for ajustado in (-10.0, 0.0, 3.0, 100.0):
            _, b = calibracion.actualizar((0.0, vigente), (0.0, ajustado), 9)
            assert 0.5 <= b <= 2.0


# --- V2+V4+V1 (Grupo 2) ------------------------------------------------------
def test_v241_identidad_y_sin_gec() -> None:
    y = np.array([10.0, 20.0, 30.0])
    x = np.array([60.0, 70.0, 80.0])  # exceso > 0, pero g = 0
    assert calibracion.ajustar_v241(
        y, y, x, 50.0, np.zeros(3, dtype=bool)
    ) == (0.0, 1.0, 0.0)
    assert calibracion.ajustar_v241(
        y, y, np.array([10.0, 20.0, 30.0]), 50.0, np.ones(3, dtype=bool)
    ) == pytest.approx((0.0, 1.0, 0.0))


def test_v241_restricciones_activas() -> None:
    yhat = np.linspace(10.0, 100.0, 40)
    x = np.full_like(yhat, 10.0)
    g = np.ones_like(yhat, dtype=bool)
    # a <= 0 activo: la recta libre tendria a = 10.
    a, b, c = calibracion.ajustar_v241(10.0 + 1.2 * yhat, yhat, x, 150.0, g)
    assert a == pytest.approx(0.0, abs=1e-9)
    assert b > 1.0
    assert c == pytest.approx(0.0, abs=1e-9)
    # b >= 1 activo: la recta libre tendria b = 0.5.
    a, b, c = calibracion.ajustar_v241(
        30.0 - 0.5 * yhat, yhat, x, 150.0, g
    )
    assert b == pytest.approx(1.0, abs=1e-9)
    assert a < 0.0
    assert c == pytest.approx(0.0, abs=1e-9)
    # c >= 0 activo con exceso de V4 (no colineal con yhat).
    z = np.linspace(0.0, 80.0, 40) ** 2 / 80.0
    xv = 150.0 + z
    a, b, c = calibracion.ajustar_v241(
        yhat + 5.0 * z, yhat, xv, 150.0, g
    )
    assert a == pytest.approx(0.0, abs=1e-6)
    assert b == pytest.approx(1.0, abs=1e-6)
    assert c == pytest.approx(5.0, abs=1e-6)
    # Sin exceso (x_t <= k), c = 0.
    a, b, c = calibracion.ajustar_v241(
        -2.0 + 1.2 * yhat, yhat, np.full_like(yhat, 10.0), 50.0, g
    )
    assert a == pytest.approx(-2.0, abs=1e-6)
    assert b == pytest.approx(1.2, abs=1e-6)
    assert c == pytest.approx(0.0, abs=1e-9)


def test_v241_filas_no_finitas_y_aplicar() -> None:
    yhat = np.array([10.0, 20.0, 30.0])
    y = np.array([12.0, np.nan, 32.0])
    x_t = np.array([100.0, np.inf, 60.0])
    g = np.ones(3, dtype=bool)
    a, b, c = calibracion.ajustar_v241(y, yhat, x_t, 50.0, g)
    # La fila 1 se ignora; la 2 tiene x_t no finita -> exceso 0.
    a2, b2, c2 = calibracion.ajustar_v241(
        np.array([12.0, 32.0]),
        np.array([10.0, 30.0]),
        np.array([100.0, 60.0]),
        50.0,
        np.ones(2, dtype=bool),
    )
    assert (a, b, c) == pytest.approx((a2, b2, c2))
    salida = calibracion.aplicar_v241(
        yhat,
        np.array([60.0, 100.0, 100.0]),
        50.0,
        np.array([True, False, True]),
        -2.0,
        1.2,
        0.5,
    )
    manual = np.array(
        [
            10.0 + (-2.0 + 0.2 * 10.0 + 0.5 * 10.0),
            20.0 + 0.0,
            30.0 + (-2.0 + 0.2 * 30.0 + 0.5 * 50.0),
        ]
    )
    assert salida == pytest.approx(manual)


def test_actualizar_v241_identidad_cotas_y_b() -> None:
    for epoca in (1, 2, 3):
        assert calibracion.actualizar_v241(
            (-1.0, 1.5, 2.0), (-5.0, 3.0, 4.0), epoca
        ) == (0.0, 1.0, 0.0)
    a, b, c = calibracion.actualizar_v241(
        (0.0, 1.0, 0.0), (-2.0, 3.0, 1.0), 4
    )
    assert a == pytest.approx(0.3 * -2.0)
    assert b == pytest.approx(1.0 + 0.3 * 2.0)
    assert c == pytest.approx(0.3 * 1.0)
    _, b_alto, _ = calibracion.actualizar_v241(
        (0.0, 2.0, 0.0), (0.0, 5.0, 0.0), 4
    )
    assert b_alto == pytest.approx(2.0)
    _, b_bajo, _ = calibracion.actualizar_v241(
        (0.0, 1.0, 0.0), (0.0, 0.5, 0.0), 4
    )
    assert b_bajo >= 1.0
    a_neg, _, c_neg = calibracion.actualizar_v241(
        (0.0, 1.0, 0.0), (1.0, 1.0, -1.0), 4
    )
    assert a_neg <= 0.0 and c_neg >= 0.0


# --- Bloques apartados --------------------------------------------------------
SEMANAS_TRAIN = 42
N = SEMANAS_TRAIN * calibracion.SEMANA
H = 144


def _ventana_sintetica() -> Ventana:
    index = pd.date_range("2021-01-01", periods=N, freq="h", tz=TZ)
    z = np.zeros((N, 6), dtype=float)
    raw = np.full((N, 6), 10.0, dtype=float)
    observado = np.ones((N, 6), dtype=bool)
    target = np.full((N, 6), 10.0, dtype=float)
    # Episodios: dos dias para la serie 0 (mismo dia en 1100/1101 y otro en 3600)
    # y uno para la serie 1 (umbral MP10 = 150).
    target[1100, 0] = 60.0
    target[1101, 0] = 80.0
    target[3600, 0] = 55.0
    target[1100, 1] = 160.0
    # Tres filas sin y finito dentro del primer bloque.
    target[1010:1013, 0] = np.nan
    umbrales = np.array([50.0, 150.0, 50.0, 150.0, 50.0, 150.0])
    return Ventana(
        nombre="sintetica",
        index=index,
        z=z,
        raw=raw,
        observado=observado,
        target=target,
        media=np.zeros(6),
        desv=np.ones(6),
        umbrales=umbrales,
        tramos={"train": (0, N - 1), "valid": (N - 1, N - 1)},
    )


def test_bloques_fraccion_y_rangos() -> None:
    ventana = _ventana_sintetica()
    b = calibracion.bloques(ventana, H)
    esperados = [
        (6 * 168, 8 * 168 - 1),
        (20 * 168, 22 * 168 - 1),
        (34 * 168, 36 * 168 - 1),
    ]
    assert b.rangos == esperados
    horas = sum(fin - ini + 1 for ini, fin in b.rangos)
    assert horas == 6 * 168
    assert horas / N == pytest.approx(0.14, abs=0.01)
    assert horas / N == pytest.approx(1 / 7)


def test_bloques_sin_fuga() -> None:
    ventana = _ventana_sintetica()
    b = calibracion.bloques(ventana, H)
    pares = dmdc.train_pairs(ventana, H)
    base = np.asarray(pares.pos, dtype=int) - 1
    mask = b.mascara_pares(pares.pos)
    assert mask.tolist() == b.entrenamiento[base].tolist()
    quedan = base[mask]
    assert len(quedan) > 0
    for b_ini, b_fin in b.rangos:
        cruza = (quedan + calibracion.HORIZONTE >= b_ini) & (
            quedan - H + 1 <= b_fin
        )
        assert not cruza.any()
    # Las filas de calibracion solo caen dentro de los bloques.
    dentro = np.zeros(N, dtype=bool)
    for b_ini, b_fin in b.rangos:
        dentro[b_ini : b_fin + 1] = True
    assert not (b.calibracion & ~dentro).any()
    assert np.flatnonzero(b.calibracion).min() >= H - 1


def test_bloques_registro_a_mano() -> None:
    ventana = _ventana_sintetica()
    b = calibracion.bloques(ventana, H)
    registro = b.registro
    # Pares base t en [h-1, N-2]: 6912. Cada bloque excluye 503 bases:
    # [b_ini-24, b_fin+h-1] = [b_ini-24, b_ini+478].
    assert registro["pares_train"] == N - 1 - (H - 1)
    assert registro["pares_perdidos"] == 3 * 503
    assert registro["pares_perdidos_pct"] == pytest.approx(
        100.0 * 3 * 503 / 6912
    )
    slugs = list(config.ALL_SERIES)
    assert registro["filas_calibracion"][slugs[0]] == 6 * 168 - 3
    assert registro["filas_calibracion"][slugs[1]] == 6 * 168
    assert registro["filas_calibracion"][slugs[2]] == 6 * 168
    assert registro["dias_episodio"][slugs[0]] == 2
    assert registro["dias_episodio"][slugs[1]] == 1
    assert registro["dias_episodio"][slugs[2]] == 0


def test_bloques_fechas_a_mano() -> None:
    ventana = _ventana_sintetica()
    registro = calibracion.bloques(ventana, H).registro
    fechas = [(r["inicio"], r["fin"]) for r in registro["bloques"]]
    # Bloques en horas 1008-1343, 3360-3695 y 5712-6047 desde el inicio del
    # train. Las fechas son horas absolutas en hora local: el cambio de hora
    # corre la hora de inicio de los bloques 2 y 3 (p. ej. 2021-05-20 23:00).
    esperados = [(1008, 1343), (3360, 3695), (5712, 6047)]
    assert len(fechas) == 3
    primer_ini, primer_fin = fechas[0]
    assert pd.Timestamp(primer_ini) == pd.Timestamp("2021-02-12 00:00", tz=TZ)
    assert pd.Timestamp(primer_fin) == pd.Timestamp("2021-02-25 23:00", tz=TZ)
    for (ini, fin), (pos_ini, pos_fin) in zip(fechas, esperados):
        assert pd.Timestamp(ini) == ventana.index[pos_ini]
        assert pd.Timestamp(fin) == ventana.index[pos_fin]


def test_doc_bloques_dos_construcciones_iguales() -> None:
    ventana = _ventana_sintetica()
    doc = calibracion.doc_bloques([ventana], H)
    otro = calibracion.doc_bloques([_ventana_sintetica()], H)
    assert doc == otro
    assert doc["h"] == H
    registro = doc["ventanas"]["sintetica"]
    assert registro["bloques"] == calibracion.bloques(ventana, H).registro["bloques"]
    assert registro["pares_perdidos"] == 3 * 503


def test_calibracion_no_importa_torch() -> None:
    codigo = (
        "import sys, sinca.train.calibracion, sinca.train.config; "
        "assert 'torch' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", codigo], check=True)
