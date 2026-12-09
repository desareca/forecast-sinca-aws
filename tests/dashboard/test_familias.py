"""Tests de `dashboard/calc/familias.py`: cadenas de modos (design 10, D37).

El fixture se arma aquí: `K` diagonal por bloques (rotaciones 2x2 y un modo
real) y `U` elegida para que `Phi = U W` tenga las formas buscadas.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc import familias
from sinca.train import modos as train_modos

SERIES = ("s0", "s1", "s2")
DIM = 6  # 2 horas x 3 series; el bloque de `t` primero
TH24 = 2.0 * np.pi / 24.0
TH12 = 2.0 * np.pi / 12.0
ESPECTRO = [(0.99, 0.0), (0.95, TH24), (0.80, TH12)]


def _clave(modulo: float, angulo: float) -> tuple[float, float]:
    return round(float(modulo), 6), round(abs(float(angulo)), 6)


def _K(espectro: list[tuple[float, float]]) -> np.ndarray:
    """`K` real por bloques: 1x1 si el ángulo es 0 y rotación 2x2 si no."""
    bloques = []
    for modulo, angulo in espectro:
        if angulo == 0:
            bloques.append(np.array([[modulo]], dtype=float))
        else:
            bloques.append(
                modulo
                * np.array(
                    [
                        [np.cos(angulo), -np.sin(angulo)],
                        [np.sin(angulo), np.cos(angulo)],
                    ]
                )
            )
    salida = np.zeros((0, 0))
    for bloque in bloques:
        filas = salida.shape[0]
        nuevo = np.zeros((filas + bloque.shape[0],) * 2)
        nuevo[:filas, :filas] = salida
        nuevo[filas:, filas:] = bloque
        salida = nuevo
    return salida


def _vector(indice: int) -> np.ndarray:
    salida = np.zeros(DIM)
    salida[indice] = 1.0
    return salida


A = _vector(0)
B = _vector(1)
C = _vector(2)
# El modo `b` cambia de forma en `w2`: similitud 0,85 con el de `w1`.
B2 = 0.85 * B + np.sqrt(1.0 - 0.85**2) * _vector(3)
FORMAS = {_clave(0.99, 0.0): A, _clave(0.95, TH24): B, _clave(0.80, TH12): C}
FORMAS2 = {_clave(0.99, 0.0): A, _clave(0.95, TH24): B2, _clave(0.80, TH12): C}


def _preparar(nombre: str, formas: dict, espectro=None) -> familias.Ventana:
    """Ventana con `Phi` igual a las columnas pedidas: `U = Phi W^-1`."""
    espectro = ESPECTRO if espectro is None else espectro
    K = _K(espectro)
    valores, vectores = np.linalg.eig(K)
    orden = train_modos.ordered_indices(valores)
    objetivo = np.column_stack(
        [
            formas.get(_clave(abs(valor), np.angle(valor)), np.zeros(DIM))
            for valor in valores[orden]
        ]
    )
    U = objetivo @ np.linalg.inv(vectores[:, orden])
    return familias.preparar(nombre, K, U, SERIES)


def _ventanas() -> list[familias.Ventana]:
    return [
        _preparar("w0", FORMAS),
        _preparar("w1", FORMAS),
        _preparar("w2", FORMAS2),
        _preparar("w3", FORMAS2),
    ]


def _pares() -> pd.DataFrame:
    return familias.emparejamientos(_ventanas())


# --- Phi normalizado ----------------------------------------------------------
def test_preparar_solo_im_positivo_y_normaliza():
    K = _K(ESPECTRO)
    U = np.arange(DIM * 5, dtype=float).reshape(DIM, 5) + 1.0

    ventana = familias.preparar("w0", K, U, SERIES)

    assert len(ventana.lambdas) == 3
    assert (ventana.lambdas.imag >= 0).all()
    assert np.allclose(np.linalg.norm(ventana.formas, axis=0), 1.0)
    assert np.allclose(ventana.pesos.sum(axis=0), 1.0)
    assert list(ventana.k) == [0, 2, 4]


def test_preparar_reproduce_la_forma_pedida():
    ventana = _ventanas()[0]

    assert np.allclose(np.abs(ventana.formas[:, 1]), B)


# --- Emparejamiento -----------------------------------------------------------
def test_emparejamiento_uno_a_uno():
    bloque = _pares()
    w1 = bloque[bloque["ventana"] == "w1"]

    assert list(bloque.columns) == list(familias.PARES_COLUMNS)
    assert len(w1) == 3
    assert w1["i"].is_unique
    assert w1["j"].is_unique


def test_similitud_del_modo_que_cambia_de_forma():
    ventanas = _ventanas()

    similitud = familias.similitudes(ventanas[1], ventanas[2])

    assert similitud[1, 1] == pytest.approx(0.85, abs=1e-6)


def test_emparejamiento_rectangular():
    ventanas = [
        _preparar("w0", FORMAS, [(0.95, TH24), (0.80, TH12)]),
        _preparar("w1", FORMAS),
    ]

    pares = familias.emparejamientos(ventanas)

    assert sorted(pares["j"]) == [1, 2]
    assert sorted(pares["i"]) == [0, 1]


def test_sin_ventanas_no_hay_pares():
    assert familias.emparejamientos([]).empty


# --- Cadenas, umbral y filtros ------------------------------------------------
def test_umbral_corta_la_familia_y_crea_otra():
    ventanas, pares = _ventanas(), _pares()

    con_08 = familias.familias(ventanas, pares, 0.8, series=SERIES)
    con_09 = familias.familias(ventanas, pares, 0.9, series=SERIES)

    assert [c.persistencia for c in con_08 if c.serie == "s1"] == [4]
    assert sorted(c.persistencia for c in con_09 if c.serie == "s1") == [2, 2]


def test_filtros_de_persistencia_y_modulo():
    ventanas, pares = _ventanas(), _pares()

    sin_filtro = familias.familias(ventanas, pares, 0.9, series=SERIES)
    por_persistencia = familias.familias(
        ventanas, pares, 0.9, persistencia_min=4, series=SERIES
    )
    por_modulo = familias.familias(
        ventanas, pares, 0.9, modulo_min=0.85, series=SERIES
    )

    assert sorted(c.n for c in sin_filtro) == [1, 2, 3, 4]
    assert sorted(c.n for c in por_persistencia) == [1, 2]
    assert all(c.modulo >= 0.85 for c in por_modulo)
    assert all(c.persistencia >= 2 for c in por_modulo)


def test_numeracion_estable_al_mover_los_filtros():
    ventanas, pares = _ventanas(), _pares()

    base = familias.familias(ventanas, pares, 0.8, series=SERIES)
    filtrada = familias.familias(
        ventanas, pares, 0.8, persistencia_min=4, modulo_min=0.9, series=SERIES
    )

    assert {c.serie: c.n for c in base} == {"s0": 1, "s1": 2, "s2": 3}
    assert {c.serie: c.n for c in filtrada} == {"s0": 1, "s1": 2}


def test_la_numeracion_cambia_con_el_umbral():
    ventanas, pares = _ventanas(), _pares()

    estricto = familias.familias(ventanas, pares, 0.9, series=SERIES)

    assert [c.n for c in estricto if c.serie == "s1"] == [3, 4]


def test_desempate_por_modulo_y_por_angulo():
    espectro = [(0.95, TH24), (0.90, TH12)]
    formas = {_clave(0.95, TH24): A, _clave(0.90, TH12): B}
    ventanas = [_preparar("w0", formas, espectro), _preparar("w1", formas, espectro)]
    pares = familias.emparejamientos(ventanas)

    por_modulo = familias.familias(ventanas, pares, 0.8, series=SERIES)
    assert [(c.n, round(c.modulo, 2)) for c in por_modulo] == [(1, 0.95), (2, 0.9)]

    espectro = [(0.90, TH12), (0.90, TH24)]
    formas = {_clave(0.90, TH12): A, _clave(0.90, TH24): B}
    ventanas = [_preparar("w0", formas, espectro), _preparar("w1", formas, espectro)]
    pares = familias.emparejamientos(ventanas)

    por_angulo = familias.familias(ventanas, pares, 0.8, series=SERIES)
    assert [c.n for c in por_angulo] == [1, 2]
    assert [round(c.periodo) for c in por_angulo] == [24, 12]


def test_orden_de_la_mas_lenta_a_la_mas_rapida():
    ventanas, pares = _ventanas(), _pares()

    cadenas = familias.familias(ventanas, pares, 0.8, series=SERIES)

    assert [c.n for c in cadenas] == [1, 2, 3]
    assert cadenas[0].periodo == float("inf")
    assert [round(c.periodo) for c in cadenas[1:]] == [24, 12]


def test_etiquetas():
    cadenas = familias.familias(_ventanas(), _pares(), 0.8, series=SERIES)

    assert cadenas[0].etiqueta == "F1 · tendencia · s0"
    assert cadenas[1].etiqueta == "F2 · 24,0 h · s1"


# --- Salidas de las vistas ----------------------------------------------------
def test_mapa_y_mapa_periodo():
    ventanas = _ventanas()
    cadenas = familias.familias(ventanas, _pares(), 0.8, series=SERIES)
    nombres = [ventana.nombre for ventana in ventanas]

    matriz = familias.mapa(cadenas, nombres)
    periodos = familias.mapa_periodo(cadenas, nombres)

    assert list(matriz.index) == [1, 2, 3]
    assert list(matriz.columns) == nombres
    assert matriz.loc[2].to_numpy() == pytest.approx([0.95] * 4)
    assert matriz.loc[1].notna().all()
    assert matriz.loc[3].notna().all()
    assert np.isinf(periodos.loc[1, "w0"])
    assert periodos.loc[2, "w3"] == pytest.approx(24.0)


def test_detalle_por_ventana_y_serie():
    cadenas = familias.familias(_ventanas(), _pares(), 0.8, series=SERIES)

    detalle = familias.detalle(cadenas[1], SERIES)

    assert list(detalle.columns) == list(familias.DETALLE_COLUMNS)
    assert set(detalle["ventana"]) == {"w0", "w1", "w2", "w3"}
    assert np.allclose(detalle.groupby("ventana")["peso"].sum(), 1.0)


def _ventana_forma(dim: int, valores: dict[int, float] | None = None) -> familias.Ventana:
    """Ventana de una columna con la forma pedida en `Phi[:, 0]`."""
    formas = np.zeros((dim, 1), dtype=complex)
    for fila, valor in (valores or {0: 1.0}).items():
        formas[fila, 0] = valor
    return familias.Ventana(
        nombre="w",
        formas=formas,
        lambdas=np.array([0.9]),
        k=np.array([0]),
        pesos=np.zeros((len(SERIES), 1)),
    )


def test_forma_con_bloque_t_primero():
    ventana = _ventanas()[0]

    salida = familias.forma(ventana, 1, 2, series=SERIES)

    assert list(salida.columns) == list(familias.FORMA_COLUMNS)
    assert sorted(salida["retardo"].unique()) == [0, 1]
    primero = salida[salida["retardo"] == 0].set_index("serie")["valor"]
    assert primero["s1"] == pytest.approx(1.0)
    assert primero[["s0", "s2"]].abs().max() < 1e-9
    assert salida[salida["retardo"] == 1]["valor"].abs().max() < 1e-9


def test_forma_no_cambia_con_la_fase():
    ventana = _ventanas()[0]
    girada = dataclasses.replace(
        ventana, formas=ventana.formas * np.exp(1j * 0.7)
    )

    assert np.allclose(
        familias.forma(ventana, 1, 2, series=SERIES)["valor"],
        familias.forma(girada, 1, 2, series=SERIES)["valor"],
    )


def test_forma_sin_meteo_con_h_72():
    ventana = _ventana_forma(72 * len(SERIES))

    salida = familias.forma(ventana, 0, 72, series=SERIES)

    assert set(salida["serie"]) == set(SERIES)
    for serie, grupo in salida.groupby("serie"):
        assert len(grupo) == 72
        assert list(grupo["retardo"]) == list(range(72))
    assert salida[salida["serie"] == "s0"]["valor"].iloc[0] == pytest.approx(1.0)


def test_forma_separa_mp_y_meteo():
    h, n_meteo = 96, 5
    mp = h * len(SERIES)
    ventana = _ventana_forma(mp + 24 * n_meteo, {0: 1.0, mp: -0.5})

    salida = familias.forma(ventana, 0, h, n_meteo, series=SERIES)

    for serie, grupo in salida.groupby("serie"):
        puntos = 24 if serie.startswith("meteo") else h
        assert len(grupo) == puntos
        assert list(grupo["retardo"]) == list(range(puntos))
    assert set(salida["serie"]) == set(SERIES) | {f"meteo{k}" for k in range(1, 6)}
    meteo = salida[salida["serie"] == "meteo1"]
    assert meteo["valor"].iloc[0] == pytest.approx(-0.5)


def test_forma_usa_los_retardos_de_meteo_dados():
    """Campañas con `retardos_meteo` = 48 (ampliadas): el bloque mide 48."""
    h, n_meteo = 96, 5
    mp = h * len(SERIES)
    ventana = _ventana_forma(mp + 48 * n_meteo, {0: 1.0, mp: -0.5})

    salida = familias.forma(ventana, 0, h, n_meteo, m=48, series=SERIES)

    meteo = salida[salida["serie"] == "meteo1"]
    assert len(meteo) == 48
    assert meteo["valor"].iloc[0] == pytest.approx(-0.5)
    assert len(salida[salida["serie"] == SERIES[0]]) == h


def test_forma_rechaza_dim_que_no_calza():
    ventana = _ventana_forma(6 * 72)

    with pytest.raises(ValueError, match="dim_estado"):
        familias.forma(ventana, 0, 96)
