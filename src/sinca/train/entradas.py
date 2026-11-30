"""Entradas externas del DMDc: series de meteo y matriz de control (design 2).

Las series de meteo salen de la regla B de D19, con la misma funcion que
LightGBM B (`lgbm.excluded_features`) sobre las features `met_<variable>_lag24`
y el tramo de ajuste del test. Una (estacion, variable) entra si ninguna de las
series de MP de esa estacion la excluye. El control es el calendario
factorizado de `features.build`, conocido a futuro.
"""
from __future__ import annotations

import pandas as pd

from ..features.build import calendar_features, holiday_dates
from . import config, lgbm, partition

# Variables de meteo de SINCA que pueden entrar al estado (sin `blh`).
METEO_VARIABLES: tuple[str, ...] = ("temp", "rhum", "pres", "wspd", "glob")

# Misma cobertura minima que LightGBM B (regla B de D19).
MIN_COBERTURA = lgbm.DEFAULT_MIN_COBERTURA


def meteo_feature(variable: str) -> str:
    """Nombre de la feature de LightGBM que mide la cobertura de la variable."""
    return f"met_{variable}_lag24"


def _fit_range() -> tuple[pd.Timestamp, pd.Timestamp]:
    """Tramo de ajuste del test (2024-01-01 a 2025-12-31 00:00)."""
    return partition.window_ranges(partition.TEST_WINDOW)["train"]


def series_meteo(frames: dict[str, pd.DataFrame]) -> list[tuple[str, str]]:
    """Series (estacion, variable) que la regla B no excluye.

    `frames` es un frame por slug de `data.series_frame`. Se recorre en el orden
    de estaciones de `SERIES` y de `METEO_VARIABLES`, y una variable entra solo
    si ninguna de las series de MP de su estacion la excluye.
    """
    ini, fin = _fit_range()
    estaciones: list[str] = []
    for slug in config.SERIES:
        estacion = config.SERIES[slug][0]
        if estacion in estaciones:
            continue
        if any(config.SERIES[otro][0] == estacion for otro in frames):
            estaciones.append(estacion)

    excluidas: dict[str, set[str]] = {}
    for estacion in estaciones:
        excluidas[estacion] = set()
        for slug, frame in frames.items():
            if config.SERIES[slug][0] != estacion:
                continue
            excluded, _ = lgbm.excluded_features(frame, ini, fin, MIN_COBERTURA)
            excluidas[estacion].update(excluded)

    out: list[tuple[str, str]] = []
    for estacion in estaciones:
        for variable in METEO_VARIABLES:
            if meteo_feature(variable) not in excluidas[estacion]:
                out.append((estacion, variable))
    return out


def control(index: pd.DatetimeIndex, feriados: pd.DataFrame | None) -> pd.DataFrame:
    """Matriz de control `c`: las columnas del calendario en `index`."""
    return calendar_features(index, holiday_dates(feriados))
