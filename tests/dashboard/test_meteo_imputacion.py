"""Tests de `dashboard/calc/meteo_imputacion.py` (design 13, D41)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc.meteo_imputacion import (
    CALIDAD_COLUMNS,
    HUECO_COLUMNS,
    LARGOS,
    SEPARACION_HORAS,
    TRAMOS,
    ancho_meteo,
    evaluar,
    huecos_artificiales,
    sinca_imputado,
)
from sinca.features.imputacion import AJUSTE_COLUMNS, imputar_meteo

TZ = "America/Santiago"
ESTACIONES = ("Padre Las Casas II", "Nielol", "Las Encinas")


def _index(start: str = "2025-01-01 00:00", dias: int = 40) -> pd.DatetimeIndex:
    return pd.date_range(
        pd.Timestamp(start, tz=TZ), periods=24 * dias, freq="h"
    )


def _sinca(
    index: pd.DatetimeIndex | None = None,
    variables=("pres", "temp", "wspd", "rhum", "rain", "glob"),
) -> pd.DataFrame:
    index = _index() if index is None else index
    h = np.arange(len(index), dtype=float)
    ciclos = {
        "temp": lambda k: 11.0 + k + 6.0 * np.sin(2 * np.pi * h / 24.0 - 0.8),
        "rhum": lambda k: 70.0 + 2.0 * k + 10.0 * np.sin(2 * np.pi * h / 24.0 + 1.1),
        "pres": lambda k: 1000.0 + 3.0 * k + 3.0 * np.cos(2 * np.pi * h / 24.0),
        "wspd": lambda k: 2.0 + 0.3 * k + np.sin(2 * np.pi * h / 24.0 + 0.3),
        "rain": lambda k: np.zeros(len(h)),
        "glob": lambda k: np.clip(
            400.0 + 350.0 * np.sin(2 * np.pi * h / 24.0 - 1.0), 0.0, None
        ),
    }
    frames = []
    for k, estacion in enumerate(ESTACIONES):
        df = pd.DataFrame({"estacion": estacion, "timestamp": index})
        for variable in variables:
            df[variable] = ciclos[variable](k)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def _nan(sinca: pd.DataFrame, estacion: str, variable: str, ini: int, horas: int):
    filas = sinca["estacion"] == estacion
    posiciones = np.flatnonzero(filas.to_numpy())[ini : ini + horas]
    sinca.iloc[posiciones, sinca.columns.get_loc(variable)] = np.nan


def test_ancho_meteo_trae_las_12_series():
    ancho = ancho_meteo(_sinca())

    assert ancho.shape[1] == 12
    assert len(ancho) == 24 * 40
    esperadas = {
        f"{estacion}|{variable}"
        for estacion in ESTACIONES
        for variable in ("pres", "temp", "wspd", "rhum")
    }
    assert set(ancho.columns) == esperadas


def test_ida_y_vuelta_sin_imputar_es_el_original():
    sinca = _sinca()
    imp = imputar_meteo(ancho_meteo(sinca))

    vuelta = sinca_imputado(sinca, imp)

    for variable in ("pres", "temp", "wspd", "rhum", "rain", "glob"):
        pd.testing.assert_series_equal(
            vuelta[variable], sinca[variable], check_names=False
        )


def test_con_imputacion_suben_los_no_nulos():
    sinca = _sinca()
    _nan(sinca, "Nielol", "temp", 100, 10)
    _nan(sinca, "Padre Las Casas II", "pres", 200, 6)

    vuelta = sinca_imputado(sinca, imputar_meteo(ancho_meteo(sinca)))

    for estacion, variable in (("Nielol", "temp"), ("Padre Las Casas II", "pres")):
        antes = sinca.loc[sinca["estacion"] == estacion, variable].notna().sum()
        despues = vuelta.loc[vuelta["estacion"] == estacion, variable].notna().sum()
        assert despues > antes
    # `rain` y `glob` no se tocan.
    for variable in ("rain", "glob"):
        pd.testing.assert_series_equal(
            vuelta[variable], sinca[variable], check_names=False
        )


# --- Huecos artificiales (design 13) -----------------------------------------
def _ancho(dias: int = 120) -> pd.DataFrame:
    return ancho_meteo(_sinca(_index(dias=dias)))


def test_huecos_artificiales_reproducible():
    ancho = _ancho()

    uno = huecos_artificiales(ancho, rondas=2, por_ronda=1, semilla=5)
    otro = huecos_artificiales(ancho, rondas=2, por_ronda=1, semilla=5)

    assert len(uno) == len(otro) == 2
    for primero, segundo in zip(uno, otro):
        pd.testing.assert_frame_equal(primero, segundo)


def test_huecos_artificiales_cumplen_las_restricciones():
    ancho = _ancho()
    rondas = huecos_artificiales(ancho, rondas=2, por_ronda=1, semilla=3)

    total = 0
    for filas in rondas:
        assert not filas.empty
        total += len(filas)
        ocupado = np.zeros(len(ancho), dtype=np.int64)
        for row in filas.itertuples(index=False):
            lo, hi = LARGOS[row.tramo]
            assert lo <= row.horas <= hi
            assert row.horas == row.fin - row.ini + 1
            assert 1 <= row.ini and row.fin <= len(ancho) - 2
            valores = ancho[row.serie].to_numpy(dtype=float)
            assert np.isfinite(valores[row.ini - 1 : row.fin + 2]).all()
            ocupado[row.ini : row.fin + 1] += 1
        assert ocupado.max() <= 1
        for serie, grupo in filas.groupby("serie"):
            grupo = grupo.sort_values("ini")
            fines = grupo["fin"].to_list()
            for anterior, siguiente in zip(fines, grupo["ini"].to_list()[1:]):
                assert siguiente - anterior >= SEPARACION_HORAS
            observadas = np.isfinite(ancho[serie].to_numpy(dtype=float)).sum()
            assert grupo["horas"].sum() <= 0.10 * observadas
    assert total > 0


def test_huecos_artificiales_no_borran_horas_faltantes():
    ancho = _ancho()
    serie = "Nielol|temp"
    ancho.iloc[500:900, ancho.columns.get_loc(serie)] = np.nan

    rondas = huecos_artificiales(ancho, rondas=3, por_ronda=2, semilla=1)

    con_huecos = 0
    for filas in rondas:
        valores = ancho[serie].to_numpy(dtype=float)
        propios = filas[filas["serie"] == serie]
        con_huecos += len(propios)
        for row in propios.itertuples(index=False):
            assert np.isfinite(valores[row.ini : row.fin + 1]).all()
    assert con_huecos > 0


# --- Evaluacion (design 13) ---------------------------------------------------
def _pres_perfecta(periodos: int = 3000) -> pd.DataFrame:
    index = pd.date_range(
        pd.Timestamp("2025-01-01", tz=TZ), periods=periodos, freq="h"
    )
    h = np.arange(periodos, dtype=float)
    b = 1000.0 + 3.0 * np.sin(2 * np.pi * h / 24.0)
    return pd.DataFrame({"A|pres": b - 3.0, "B|pres": b}, index=index)


def _hueco(serie: str, tramo: str, ini: int, horas: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "serie": serie,
                "tramo": tramo,
                "ini": ini,
                "fin": ini + horas - 1,
                "horas": horas,
            }
        ],
        columns=list(HUECO_COLUMNS),
    )


def _indice(tabla: pd.DataFrame) -> pd.DataFrame:
    return tabla.set_index(["variable", "metodo", "largo"])


def test_imputacion_perfecta_da_error_cero():
    ancho = _pres_perfecta()

    tabla, ajustes = evaluar(ancho, huecos=[_hueco("A|pres", "5-12", 100, 10)])

    fila = _indice(tabla).loc[("pres", "vecina", "5-12")]
    assert fila["n_huecos"] == 1
    assert fila["n"] == 10
    assert fila["cobertura"] == 1.0
    assert fila["rmse"] == pytest.approx(0.0, abs=1e-6)
    assert fila["mae"] == pytest.approx(0.0, abs=1e-6)
    assert fila["sesgo"] == pytest.approx(0.0, abs=1e-6)
    assert list(ajustes["serie"]) == ["A|pres", "B|pres"]


def test_perfil_no_cubre_el_tramo_49_168():
    index = pd.date_range(
        pd.Timestamp("2025-01-01", tz=TZ), periods=3000, freq="h"
    )
    h = np.arange(len(index), dtype=float)
    a = 11.0 + 6.0 * np.sin(2 * np.pi * h / 24.0)
    ancho = pd.DataFrame({"A|temp": a, "B|temp": a + 2.0}, index=index)

    tabla, _ = evaluar(ancho, huecos=[_hueco("A|temp", "49-168", 100, 60)])

    filas = _indice(tabla)
    perfil = filas.loc[("temp", "perfil", "49-168")]
    assert perfil["n_huecos"] == 1
    assert perfil["n"] == 0
    assert pd.isna(perfil["rmse"])
    assert pd.isna(perfil["rmse_interp"])
    assert filas.loc[("temp", "perfil", "todos"), "n"] == 0
    assert filas.loc[("temp", "vecina", "49-168"), "n"] == 60
    assert filas.loc[("temp", "regla", "49-168"), "n"] == 60


def test_rmse_interp_usa_las_mismas_horas_del_metodo():
    ancho = _pres_perfecta(2000)
    # La vecina no tiene dato en una hora dentro del hueco: el método imputa 9.
    ancho.iloc[105, ancho.columns.get_loc("B|pres")] = np.nan

    tabla, _ = evaluar(ancho, huecos=[_hueco("A|pres", "5-12", 100, 10)])

    fila = _indice(tabla).loc[("pres", "vecina", "5-12")]
    assert fila["n"] == 9
    assert fila["cobertura"] == pytest.approx(0.9)
    real = ancho["A|pres"].to_numpy(dtype=float)
    izq, der = real[99], real[110]
    interp = izq + (der - izq) * np.arange(1, 11) / 11.0
    horas = [pos for pos in range(100, 110) if pos != 105]
    deseado = (interp[[pos - 100 for pos in horas]] - real[horas])
    completo = interp - real[100:110]
    assert fila["rmse_interp"] == pytest.approx(
        float(np.sqrt(np.mean(deseado**2))), rel=1e-9
    )
    assert not np.isclose(
        fila["rmse_interp"], float(np.sqrt(np.mean(completo**2)))
    )


def test_tabla_con_columnas_y_filas_esperadas():
    ancho = _pres_perfecta(2000)

    tabla, ajustes = evaluar(ancho, huecos=[_hueco("A|pres", "5-12", 100, 10)])

    assert list(tabla.columns) == list(CALIDAD_COLUMNS)
    assert len(tabla) == len(TRAMOS) + 1
    assert list(tabla["variable"]) == ["pres"] * (len(TRAMOS) + 1)
    assert list(tabla["metodo"]) == ["vecina"] * (len(TRAMOS) + 1)
    assert list(tabla["largo"]) == [*TRAMOS, "todos"]
    assert list(ajustes.columns) == list(AJUSTE_COLUMNS)
    assert len(ajustes) == 2


def test_largo_todos_suma_los_tramos():
    ancho = _pres_perfecta(3000)
    huecos = [
        _hueco("A|pres", "5-12", 100, 10),
        _hueco("A|pres", "25-48", 500, 30),
        _hueco("B|pres", "169-720", 1500, 200),
    ]

    tabla, _ = evaluar(ancho, huecos=[pd.concat(huecos, ignore_index=True)])

    filas = _indice(tabla)
    tramos = tabla[tabla["largo"] != "todos"]
    todos = filas.loc[("pres", "vecina", "todos")]
    assert todos["n_huecos"] == tramos["n_huecos"].sum() == 3
    assert todos["n"] == tramos["n"].sum() == 240
    assert todos["cobertura"] == 1.0


