"""Tests sinteticos de `hp_lin_analisis` (design 10 y 11)."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sinca.train import hp_lin_analisis as hl


def _fila_lin(
    ventana="2023-02",
    tramo="valid",
    semilla=0,
    combo="x5_sigmoide",
    corte=45,
    zona="gec",
    variante="aprendida",
    k=4,
    num_lin=4.0,
    quieto=16.0,
    n=10,
):
    return {
        "ventana": ventana,
        "tramo": tramo,
        "semilla": semilla,
        "combo": combo,
        "corte": corte,
        "zona": zona,
        "variante": variante,
        "k": k,
        "num_lin": num_lin,
        "den_lin": 100.0,
        "quieto": quieto,
        "n": n,
    }


def test_tabla_rho_linealidad_filtra_y_suma_zonas():
    df = pd.DataFrame(
        [
            _fila_lin(zona="gec", num_lin=1.0, quieto=4.0, n=10),
            _fila_lin(zona="fuera", num_lin=3.0, quieto=12.0, n=10),
            # distractores: combo, corte, variante, tramo y k
            _fila_lin(combo="x1_sigmoide"),
            _fila_lin(corte=15),
            _fila_lin(variante="ridge"),
            _fila_lin(tramo="test"),
            _fila_lin(k=3),
            _fila_lin(semilla=1),
        ]
    )

    tabla = hl.tabla_rho_linealidad(
        df, "x5_sigmoide", 45, semillas=(0,)
    )

    assert len(tabla) == 1
    fila = tabla.iloc[0]
    assert int(fila["semilla"]) == 0
    assert str(fila["ventana"]) == "2023-02"
    assert int(fila["k"]) == 4
    assert fila["num"] == pytest.approx(4.0)
    assert fila["quieto"] == pytest.approx(16.0)
    assert fila["rho"] == pytest.approx(0.5)


def test_tabla_rho_linealidad_vacia_conserva_columnas():
    df = pd.DataFrame([_fila_lin()])

    tabla = hl.tabla_rho_linealidad(df, "x1_sigmoide", 45)

    assert tabla.empty
    assert {"semilla", "ventana", "k", "rho"}.issubset(tabla.columns)


def test_m_rho_mediana_entre_ventanas_y_sobre_k():
    tabla = pd.DataFrame(
        [
            {"semilla": 0, "ventana": "v1", "k": 4, "rho": 1.0},
            {"semilla": 0, "ventana": "v2", "k": 4, "rho": 1.2},
            {"semilla": 0, "ventana": "v1", "k": 8, "rho": 0.8},
            {"semilla": 0, "ventana": "v2", "k": 8, "rho": 1.0},
            # no finito se ignora
            {"semilla": 0, "ventana": "v3", "k": 8, "rho": float("nan")},
            {"semilla": 1, "ventana": "v1", "k": 4, "rho": 2.0},
        ]
    )

    salida = hl.m_rho_por_semilla(tabla, semillas=(0,), k_valores=(4, 8))

    # k=4: mediana(1.0, 1.2) = 1.1; k=8: mediana(0.8, 1.0, nan) = 0.9;
    # M_rho(0) = mediana(1.1, 0.9) = 1.0.
    assert salida[0] == pytest.approx(1.0)


def test_rho_factor_corte_mediana_de_tres_semillas_valores_a_mano():
    tabla = pd.DataFrame(
        [
            {"semilla": s, "ventana": "v1", "k": 4, "rho": rho}
            for s, rho in ((0, 1.03), (1, 1.09), (2, 0.98))
        ]
    )

    salida = hl.rho_factor_corte(tabla, semillas=(0, 1, 2), k_valores=(4,))

    assert salida["rho"] == pytest.approx(1.03)
    assert salida["por_semilla"][0] == pytest.approx(1.03)
    assert salida["por_semilla"][1] == pytest.approx(1.09)
    assert salida["por_semilla"][2] == pytest.approx(0.98)


def test_leer_a1_borde_rho_igual_a_uno_no_cumple():
    assert hl.leer_a1(0.999) is True
    assert hl.leer_a1(1.0) is False
    assert hl.leer_a1(1.01) is False
    assert hl.leer_a1(float("nan")) is False


def test_leer_a2_tres_de_cuatro_y_dos_de_cuatro():
    lc_3 = {15: 0.9, 30: 0.9, 45: 0.9, 60: 1.0}
    sp = {15: 1.0, 30: 1.0, 45: 1.0, 60: 1.0}
    lc_2 = {15: 0.9, 30: 0.9, 45: 1.0, 60: 1.0}

    assert hl.leer_a2(lc_3, sp) is True
    assert hl.leer_a2(lc_2, sp) is False


def test_leer_b_y_c_bordes():
    assert hl.leer_b(0.67, 0.70) is True  # F1 sp - 0.03 justo
    assert hl.leer_b(0.6699, 0.70) is False
    assert hl.leer_b(None, 0.70) is False

    assert hl.leer_c(102.0, 100.0) is True  # rmse sp + 2 % justo
    assert hl.leer_c(102.0001, 100.0) is False
    assert hl.leer_c(float("nan"), 100.0) is False


def test_control_sp_exige_1_03_a_dos_decimales():
    assert hl.control_sp(1.03) is True
    assert hl.control_sp(1.034) is True
    assert hl.control_sp(1.04) is False
    assert hl.control_sp(0.79) is False
    assert hl.control_sp(float("nan")) is False


def test_evaluar_regla_d63_mejora_solo_si_todas():
    lc_cortes = {15: 0.9, 30: 0.9, 45: 0.9, 60: 0.9}
    sp_cortes = {15: 1.0, 30: 1.0, 45: 1.0, 60: 1.0}
    ok = hl.evaluar_regla_d63(
        0.90, lc_cortes, sp_cortes, 0.80, 0.80, 25.0, 25.0
    )
    assert ok == {"a1": True, "a2": True, "b": True, "c": True, "mejora": True}

    no = hl.evaluar_regla_d63(
        0.90, lc_cortes, sp_cortes, 0.70, 0.80, 25.0, 25.0
    )
    assert no["a1"] and no["a2"]
    assert no["b"] is False
    assert no["mejora"] is False


def test_ensamble_semillas_promedia_0_1_2():
    base = np.ones((2, 3))
    preds = {
        0: base * 1.0,
        1: base * 2.0,
        2: base * 3.0,
        -1: base * 9.0,
    }

    out = hl.ensamble_semillas(preds)

    assert np.allclose(out, base * 2.0)


def _ventana(target, index=None):
    target = np.asarray(target, dtype=float)
    if index is None:
        index = pd.date_range(
            "2023-05-01 23:00",
            periods=len(target),
            freq="D",
            tz="America/Santiago",
        )
    return SimpleNamespace(
        nombre="2023-05",
        index=index,
        target=target,
        umbrales=np.full(target.shape[1], 50.0),
        tramos={"valid": (0, len(target) - 1)},
    )


def test_metricas_par_usa_filas_comunes_y_agrega():
    ventana = _ventana([[100.0] * 6, [10.0] * 6])
    lc = np.array([[np.nan] * 6, [80.0] * 6])
    sp = np.array([[130.0] * 6, [10.0] * 6])

    par = hl.metricas_par(ventana, lc, sp)

    assert par is not None
    assert par["lc"]["dias"] == 1
    assert par["sp"]["dias"] == 1
    assert par["lc"]["rmse_pond"] == pytest.approx(70.0)
    assert par["sp"]["rmse_pond"] == pytest.approx(0.0)

    agrupado = hl.agregar_par([par])
    assert agrupado["lc"]["dias"] == 1
    assert agrupado["sp"]["tp"] == 0
    assert hl.agregar_par([])["lc"]["dias"] == 0


def test_pareado_por_celda_arma_dos_filas_por_celda():
    ventana = _ventana([[100.0] * 6, [10.0] * 6])
    lc = np.array([[130.0] * 6, [80.0] * 6])
    sp = np.array([[130.0] * 6, [10.0] * 6])
    vents = {ventana.nombre: ventana}
    clave = (ventana.nombre, 5.0, 15)

    tabla = hl.pareado_por_celda(
        vents,
        {clave: lc},
        {clave: sp},
        {(5.0, 15): 0.9},
        {(5.0, 15): 1.0},
        factores=(5.0,),
        cortes=(15,),
    )

    assert len(tabla) == 2
    assert set(tabla["campana"]) == {hl.CAMPANA_LC, hl.CAMPANA_SP}
    fila_lc = tabla[tabla["campana"] == hl.CAMPANA_LC].iloc[0]
    fila_sp = tabla[tabla["campana"] == hl.CAMPANA_SP].iloc[0]
    assert fila_lc["rho"] == pytest.approx(0.9)
    assert fila_sp["rho"] == pytest.approx(1.0)
    assert int(fila_lc["dias"]) == 2
    assert fila_lc["rmse_pond"] == pytest.approx(
        np.sqrt((51.0 * 30.0**2 + 1.0 * 70.0**2) / 52.0)
    )


def test_metricas_par_zona_separa_gec_y_fuera():
    index = pd.DatetimeIndex(
        ["2023-05-01 23:00", "2023-10-01 23:00"], tz="America/Santiago"
    )
    ventana = _ventana([[100.0] * 6, [100.0] * 6], index=index)
    lc = np.array([[130.0] * 6, [130.0] * 6])
    sp = np.array([[10.0] * 6, [10.0] * 6])

    gec = hl.metricas_par_zona(ventana, lc, sp, "gec")
    fuera = hl.metricas_par_zona(ventana, lc, sp, "fuera")

    assert gec is not None and fuera is not None
    assert gec["lc"]["dias"] == 1
    assert fuera["lc"]["dias"] == 1
    assert gec["sp"]["rmse_pond"] == pytest.approx(90.0)
    assert fuera["lc"]["rmse_pond"] == pytest.approx(30.0)
