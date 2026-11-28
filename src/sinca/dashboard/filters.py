"""Filtros del menú lateral del dashboard (design 4).

Cada página muestra los filtros que necesita: estación, contaminante y fechas
dentro del rango de la página. La barra lateral siempre muestra la fecha del
pull.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from ..ingest.config import STATIONS, TARGET_VARS, TIMEZONE
from .calc import campaigns as calc_campaigns
from .data import data_dir, pull_info

POLLUTANT_LABELS = {"pm25": "MP2.5", "pm10": "MP10"}

# Base de horas de la sección Modelos (design 3).
HORAS = {"Comunes (horas comunes)": "comunes", "Todas las horas": "todas"}


@dataclass(frozen=True)
class Seleccion:
    """Campañas y base elegidas en la barra lateral de Modelos."""

    campanas: tuple[str, ...]
    base: str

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


def models_sidebar() -> Seleccion | None:
    """Selector global de Modelos: campañas y horas comunes o todas.

    Sin campañas importadas devuelve `None`; sin ninguna seleccionada,
    devuelve la `Seleccion` vacía para que la página se detenga.
    """
    inventario = calc_campaigns.listar(data_dir())
    nombres = [item.nombre for item in inventario.campanas]
    with st.sidebar:
        st.subheader("Modelos")
        if not nombres:
            st.info(
                "Sin campañas importadas en `data/training/`. "
                "Corre `scripts/import_run.py <campaña>`."
            )
            return None
        campanas = st.multiselect(
            "Campañas",
            nombres,
            default=calc_campaigns.baseline_existentes(nombres),
            key="modelos_campanas",
        )
        etiqueta = st.radio(
            "Horas",
            list(HORAS),
            key="modelos_horas",
            help="Comunes compara solo las horas presentes en todas las campañas (D23).",
        )
        for aviso in inventario.avisos:
            st.caption(aviso)
    seleccion = Seleccion(tuple(campanas), HORAS[etiqueta])
    if not seleccion.campanas:
        st.info("Elige al menos una campaña en la barra lateral.")
    return seleccion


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
