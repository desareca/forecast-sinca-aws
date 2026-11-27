"""Filtros del menú lateral del dashboard (design 4).

Cada página muestra los filtros que necesita: estación, contaminante y fechas
dentro del rango de la página. La barra lateral siempre muestra la fecha del
pull.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ..ingest.config import STATIONS, TARGET_VARS, TIMEZONE
from .data import pull_info

POLLUTANT_LABELS = {"pm25": "MP2.5", "pm10": "MP10"}

# Sin scipy no hay Kendall; ver `calc/relations.py`.
CORRELATION_METHODS = {"Pearson": "pearson", "Spearman": "spearman"}


def sidebar_header() -> None:
    """Título y marca del pull en la barra lateral."""
    with st.sidebar:
        st.title("SINCA Temuco")
        info = pull_info()
        if info.get("pulled_at"):
            fecha = str(info["pulled_at"])[:10]
            st.caption(f"Datos: pull {fecha} · {info.get('files', 0)} archivos")
        else:
            st.caption("Datos: sin pull local (.pull.json)")


def station_select(options: list[str] | None = None, key: str = "estacion") -> str:
    return st.sidebar.selectbox(
        "Estación", list(options or STATIONS), key=key
    )


def pollutant_select(options: list[str] | None = None, key: str = "contaminante") -> str:
    return st.sidebar.selectbox(
        "Contaminante",
        list(options or TARGET_VARS),
        format_func=lambda pollutant: POLLUTANT_LABELS.get(pollutant, pollutant),
        key=key,
    )


def correlation_select(key: str = "correlacion") -> str:
    """Tipo de correlación para la página (`pearson` o `spearman`)."""
    label = st.sidebar.selectbox(
        "Correlación",
        list(CORRELATION_METHODS),
        key=key,
        help="Spearman es el rango: menos sensible a valores extremos.",
    )
    return CORRELATION_METHODS[label]


def date_range(timestamps: pd.Series, key: str = "fechas"):
    """Rango de fechas del menú, acotado a los datos de la página.

    Devuelve `(inicio, fin)` como timestamps de Santiago con el fin exclusivo,
    o `None` si no hay datos.
    """
    values = pd.to_datetime(pd.Series(timestamps)).dropna()
    if values.empty:
        return None
    low, high = values.min().date(), values.max().date()
    selection = st.sidebar.date_input(
        "Fechas",
        value=(low, high),
        min_value=low,
        max_value=high,
        key=key,
    )
    if isinstance(selection, (tuple, list)) and len(selection) == 2:
        start, end = selection
    else:
        start = end = selection
    return (
        pd.Timestamp(start, tz=TIMEZONE),
        pd.Timestamp(end, tz=TIMEZONE) + pd.Timedelta(days=1),
    )
