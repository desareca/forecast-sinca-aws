"""Página Meteo (rango completo): completitud, huecos y estado del DMDc.

Solo lee `data/validated/`; los cálculos están en `dashboard/calc/meteo.py` y
`dashboard/calc/quality.py` (design 1, 2 y 7).
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ...calc import meteo, quality
from ...data import load_sinca

TITLE = "Meteo"
RANGO = "completo"


def _span(sinca: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Rango fijo: del primer al último timestamp de SINCA."""
    stamps = pd.to_datetime(sinca["timestamp"])
    return stamps.min(), stamps.max()


def _completitud(sinca: pd.DataFrame, span) -> None:
    mensual = quality.monthly_completeness(
        sinca, pollutants=meteo.meteo_variables(sinca), span=span
    )
    if mensual.empty:
        st.info("Sin series de meteo para el rango.")
        return
    mensual["mes"] = mensual["mes"].astype(str)
    pivot = mensual.pivot(index="serie", columns="mes", values="completitud") * 100
    fig = px.imshow(
        pivot.round(1),
        aspect="auto",
        color_continuous_scale="RdBu",
        zmin=0.0,
        zmax=100.0,
        labels={"x": "Mes", "y": "Serie", "color": "Completitud (%)"},
    )
    fig.update_traces(hovertemplate="%{y}<br>%{x}<br>%{z:.1f} %<extra></extra>")
    fig.update_layout(
        height=40 * len(pivot) + 60,
        margin=dict(l=0, r=0, t=10, b=0),
        coloraxis_colorbar=dict(title="Completitud (%)", ticksuffix="%"),
    )
    st.plotly_chart(fig, use_container_width=True)


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Qué series de meteo SINCA sirven para el estado del DMDc? "
        "Rango completo, resolución horaria."
    )

    sinca = load_sinca(RANGO)
    if sinca.empty:
        st.info("Sin datos validados en `data/`. Correr `scripts/pull_data.py`.")
        return

    span = _span(sinca)

    st.subheader("Completitud mensual")
    _completitud(sinca, span)
