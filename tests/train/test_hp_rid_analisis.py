"""Tests sinteticos de `hp_rid_analisis` (D64, design 13 y 14)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sinca.train import hp_rid_analisis as hr


def test_elegida_campana_usa_choose_elegida_dentro_de_tolerancia():
    filas = [
        {
            "w_lin_factor": 1,
            "param_r": "sigmoide",
            "corte": 5,
            "puntaje": 10.0,
            "f1": 0.80,
        },
        {
            "w_lin_factor": 5,
            "param_r": "sigmoide",
            "corte": 10,
            "puntaje": 10.1,
            "f1": 0.85,
        },
        {
            "w_lin_factor": 1,
            "param_r": "sigmoide",
            "corte": 30,
            "puntaje": 11.0,
            "f1": 0.99,
        },
    ]

    elegida = hr.elegida_campana(filas)

    assert elegida["combo"] == "x5_sigmoide"
    assert elegida["factor"] == pytest.approx(5.0)
    assert elegida["corte"] == 10
    assert elegida["indice"] == 1
    assert "en_tolerancia" not in filas[0]


def test_pre_referencia_promedia_semillas_0_1_2():
    base = np.ones((2, 6))
    preds = {0: base * 1.0, 1: base * 2.0, 2: base * 3.0, -1: base * 9.0}

    out = hr.pre_referencia(preds)

    assert np.allclose(out, base * 2.0)


def test_filas_comunes_y_metricas_en_comunes():
    target = np.array([[100.0] * 6, [10.0] * 6, [100.0] * 6])
    ventana = SimpleNamespace(
        nombre="v",
        index=pd.date_range(
            "2023-05-01 23:00", periods=3, freq="D", tz="America/Santiago"
        ),
        target=target,
        umbrales=np.full(6, 50.0),
        tramos={"valid": (0, 2)},
    )
    a = np.array([[130.0] * 6, [130.0] * 6, [np.nan] * 6])
    b = np.array([[130.0] * 6, [10.0] * 6, [130.0] * 6])

    comunes = hr.filas_comunes([a, b])
    assert comunes.tolist() == [True, True, False]

    metricas = hr.metricas_en_comunes(ventana, {"a": a, "b": b})
    assert metricas["a"]["dias"] == 2
    assert metricas["a"]["rmse_pond"] == pytest.approx(
        np.sqrt((51.0 * 30.0**2 + 1.0 * 120.0**2) / 52.0)
    )
    assert metricas["b"]["rmse_pond"] == pytest.approx(
        np.sqrt((51.0 * 30.0**2 + 1.0 * 0.0**2) / 52.0)
    )

    agregado = hr.agregar_por_campana({"a": [metricas["a"]]})
    assert agregado["a"]["dias"] == 2


def test_evaluar_regla_i_borde_f1_menos_003_entra():
    regla = hr.evaluar_regla(97.0, 0.77, 100.0, 0.80)
    assert regla["i"] is True
    assert regla["mejora"] is True


def test_evaluar_regla_i_exactamente_menos_2_por_ciento_no_cuenta():
    regla = hr.evaluar_regla(98.0, 0.80, 100.0, 0.80)
    assert regla["i"] is False
    assert regla["ii"] is False
    assert regla["mejora"] is False

    borde = hr.evaluar_regla(97.9999, 0.80, 100.0, 0.80)
    assert borde["i"] is True


def test_evaluar_regla_ii_bordes():
    regla = hr.evaluar_regla(102.0, 0.83, 100.0, 0.80)
    assert regla["i"] is False
    assert regla["ii"] is True
    assert regla["mejora"] is True

    fuera = hr.evaluar_regla(102.0001, 0.83, 100.0, 0.80)
    assert fuera["ii"] is False
    assert fuera["mejora"] is False

    f1_menos = hr.evaluar_regla(100.0, 0.8299, 100.0, 0.80)
    assert f1_menos["ii"] is False


def test_evaluar_regla_no_finito_no_mejora():
    regla = hr.evaluar_regla(float("nan"), 0.80, 100.0, 0.80)
    assert regla == {"i": False, "ii": False, "mejora": False}


def test_brecha_corte_mediana_y_cociente():
    filas = [
        {
            "ventana": "w1",
            "tramo": "valid",
            "semilla": s,
            "combo": "x5_sigmoide",
            "corte": 15,
            "rmse_train": train,
            "rmse_eval": evalu,
        }
        for s, train, evalu in ((0, 10.0, 15.0), (1, 20.0, 25.0), (2, 30.0, 45.0))
    ]
    filas += [
        {
            "ventana": "w1",
            "tramo": "valid",
            "semilla": 0,
            "combo": "x1_sigmoide",
            "corte": 15,
            "rmse_train": 1.0,
            "rmse_eval": 1.0,
        },
        {
            "ventana": "w1",
            "tramo": "valid",
            "semilla": 0,
            "combo": "x5_sigmoide",
            "corte": 30,
            "rmse_train": 2.0,
            "rmse_eval": 2.0,
        },
    ]
    df = pd.DataFrame(filas)

    brecha = hr.brecha_corte(df, "x5_sigmoide", 15)

    assert brecha["rmse_train"] == pytest.approx(20.0)
    assert brecha["rmse_eval"] == pytest.approx(25.0)
    assert brecha["cociente"] == pytest.approx(1.25)
    assert brecha["n"] == 3

    vacio = hr.brecha_corte(df, "x5_sigmoide", 30, tramo="test")
    assert np.isnan(vacio["cociente"]) and vacio["n"] == 0


def test_rho_k24_mediana_entre_ventanas_semillas_y_zonas():
    def fila(
        ventana="w1",
        semilla=0,
        combo="x5_sigmoide",
        corte=15,
        zona="gec",
        variante="aprendida",
        k=24,
        num=0.25,
    ):
        return {
            "ventana": ventana,
            "tramo": "valid",
            "semilla": semilla,
            "combo": combo,
            "corte": corte,
            "zona": zona,
            "variante": variante,
            "k": k,
            "num_lin": num,
            "den_lin": 10.0,
            "quieto": 1.0,
            "n": 10,
        }

    filas = [
        # semilla 0 ventana 1: rho = 0.5 (suma quieto 2, suma num 0.5)
        fila(zona="gec", num=0.25),
        fila(zona="fuera", num=0.25),
        # semilla 0 ventana 2: rho = 1.0
        fila(ventana="w2", zona="gec", num=1.0),
        fila(ventana="w2", zona="fuera", num=1.0),
        # semilla 1 ventana 1: rho = 1.5
        fila(semilla=1, zona="gec", num=2.25),
        fila(semilla=1, zona="fuera", num=2.25),
        # distractores
        fila(k=12, num=100.0),
        fila(combo="x1_sigmoide", num=100.0),
        fila(corte=30, num=100.0),
        fila(variante="ridge", num=100.0),
    ]
    df = pd.DataFrame(filas)

    rho = hr.rho_k24(df, "x5_sigmoide", 15)

    assert rho == pytest.approx(1.0)


def _ventana(target):
    target = np.asarray(target, dtype=float)
    return SimpleNamespace(
        nombre="2023-05",
        index=pd.date_range(
            "2023-05-01 23:00",
            periods=len(target),
            freq="D",
            tz="America/Santiago",
        ),
        target=target,
        umbrales=np.full(target.shape[1], 50.0),
        tramos={"valid": (0, len(target) - 1)},
    )


def test_pareado_a_lc_arma_dos_filas_por_celda():
    ventana = _ventana([[100.0] * 6, [10.0] * 6])
    a = np.array([[130.0] * 6, [80.0] * 6])
    lc = np.array([[130.0] * 6, [10.0] * 6])
    vents = {ventana.nombre: ventana}
    clave = (ventana.nombre, 5.0, 15)

    tabla = hr.pareado_a_lc(
        vents,
        {clave: a},
        {clave: lc},
        factores=(5.0,),
        cortes=(15,),
    )

    assert len(tabla) == 2
    assert set(tabla["campana"]) == {hr.CAMPANA_A, hr.REFERENCIA}
    fila_a = tabla[tabla["campana"] == hr.CAMPANA_A].iloc[0]
    fila_lc = tabla[tabla["campana"] == hr.REFERENCIA].iloc[0]
    assert int(fila_a["dias"]) == 2
    assert fila_a["rmse_pond"] == pytest.approx(
        np.sqrt((51.0 * 30.0**2 + 1.0 * 70.0**2) / 52.0)
    )
    assert fila_lc["rmse_pond"] == pytest.approx(
        np.sqrt((51.0 * 30.0**2 + 1.0 * 0.0**2) / 52.0)
    )


def test_control_pre_exige_f1_077_y_rmse_1859():
    assert hr.control_pre(0.7727, 18.5936) is True
    assert hr.control_pre(0.80, 18.59) is False
    assert hr.control_pre(0.77, 18.60) is False
    assert hr.control_pre(float("nan"), 18.59) is False


def test_diferencia_max_ignora_nan():
    a = np.array([[1.0, np.nan], [2.0, 3.0]])
    b = np.array([[1.5, 4.0], [2.0, 1.0]])
    assert hr.diferencia_max(a, b) == pytest.approx(2.0)
    assert hr.diferencia_max(None, b) is None
