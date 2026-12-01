"""Calidad de la imputación de meteo en huecos artificiales (design 13, D41).

Puro, sin streamlit. Arma el `ancho` de las 12 series `Estacion|variable` desde
el frame de SINCA, lo devuelve a la forma de `sinca` con lo imputado, borra
huecos artificiales sobre corridas observadas y mide el error de cada método
de `imputar_meteo` contra la interpolación lineal de referencia.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...features.imputacion import IMPUTABLES, SERIE_SEP, imputar_meteo
from ...ingest.config import STATIONS
from ...train import data

# Tres estaciones de SINCA y las cuatro variables que imputa el módulo.
ESTACIONES: tuple[str, ...] = tuple(STATIONS)
VARIABLES: tuple[str, ...] = IMPUTABLES


def _variable(serie: str) -> str:
    """`Estacion|variable` -> variable ('' si no hay separador)."""
    return str(serie).rsplit(SERIE_SEP, 1)[1] if SERIE_SEP in str(serie) else ""


def _columna(estacion: str, variable: str) -> str:
    return f"{estacion}{SERIE_SEP}{variable}"


def ancho_meteo(sinca: pd.DataFrame) -> pd.DataFrame:
    """DataFrame horario con las 12 series `Estacion|variable` de SINCA.

    Cada serie sale de `train.data.values_series` (solo lectura) y se reindexa a
    la grilla horaria común; lo que no existe queda en NaN.
    """
    if sinca is None or sinca.empty:
        return pd.DataFrame()
    series: dict[str, pd.Series] = {}
    for estacion in ESTACIONES:
        for variable in VARIABLES:
            if variable not in sinca.columns:
                continue
            series[_columna(estacion, variable)] = data.values_series(
                sinca, estacion, variable
            )
    if not series:
        return pd.DataFrame()
    con_datos = [serie for serie in series.values() if len(serie)]
    if not con_datos:
        return pd.DataFrame(columns=list(series), index=pd.DatetimeIndex([]))
    ini = min(serie.index.min() for serie in con_datos)
    fin = max(serie.index.max() for serie in con_datos)
    index = pd.date_range(ini, fin, freq="h", tz=con_datos[0].index.tz)
    return pd.DataFrame(
        {name: serie.reindex(index) for name, serie in series.items()}, index=index
    )


def sinca_imputado(sinca: pd.DataFrame, imp) -> pd.DataFrame:
    """Frame con la forma de `sinca` y las variables imputadas con `imp.valores`.

    `rain`, `glob` y el resto de columnas quedan igual, y también los valores
    observados (sólo cambian las horas que `imp` llenó). Fila sin hora en la
    grilla de `imp` queda como está.
    """
    if sinca is None:
        return pd.DataFrame()
    out = sinca.copy()
    if (
        out.empty
        or imp is None
        or imp.valores is None
        or imp.valores.empty
    ):
        return out
    timestamps = pd.DatetimeIndex(pd.to_datetime(out["timestamp"]))
    for estacion in ESTACIONES:
        filas = (out["estacion"] == estacion).to_numpy()
        if not filas.any():
            continue
        for variable in VARIABLES:
            col = _columna(estacion, variable)
            if variable not in out.columns or col not in imp.valores.columns:
                continue
            valores = imp.valores[col].reindex(timestamps).to_numpy()
            out.loc[filas, variable] = valores[filas]
    return out
