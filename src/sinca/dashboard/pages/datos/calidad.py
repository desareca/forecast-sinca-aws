"""Página Calidad (rango completo): huecos y cuarentenas (design 6).

Resolución horaria; heatmap mensual. Solo grafica: los cálculos están en
`dashboard/calc/quality.py`.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ... import filters
from ...calc import quality
from ...data import load_features, load_quarantine, load_quarantine_reasons, load_sinca

TITLE = "Calidad"
RANGO = "completo"

RESUMEN_LABELS = {
    "serie": "Serie",
    "primera": "Primera",
    "ultima": "Última",
    "horas_esperadas": "Horas esperadas",
    "horas_con_dato": "Horas con dato",
    "completitud": "Completitud (%)",
    "cuarentenas": "Cuarentenas",
}


def _en_rango(df: pd.DataFrame, rango_fechas) -> pd.DataFrame:
    if df is None or df.empty or rango_fechas is None:
        return df
    start, end = rango_fechas
    stamps = pd.to_datetime(df["timestamp"])
    return df[(stamps >= start) & (stamps < end)]


def _resumen(sinca: pd.DataFrame, quarantine: pd.DataFrame) -> None:
    resumen = quality.series_summary(sinca, quarantine)
    if resumen.empty:
        st.info("Sin series para el periodo elegido.")
        return
    tabla = resumen[list(RESUMEN_LABELS)].rename(columns=RESUMEN_LABELS).copy()
    tabla["Completitud (%)"] = (tabla["Completitud (%)"] * 100).round(1)
    st.dataframe(tabla, hide_index=True, use_container_width=True)


def _heatmap(sinca: pd.DataFrame) -> None:
    mensual = quality.monthly_completeness(sinca)
    if mensual.empty:
        return
    mensual["mes"] = mensual["mes"].astype(str)
    pivot = mensual.pivot(index="serie", columns="mes", values="completitud") * 100
    fig = px.imshow(
        pivot.round(1),
        aspect="auto",
        color_continuous_scale="Blues",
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


def _cuarentenas(reasons: pd.DataFrame) -> None:
    if reasons is None or reasons.empty:
        st.info("Sin cuarentenas en el pull local.")
        return
    fig = px.bar(
        reasons,
        x="estacion",
        y="filas",
        color="motivo",
        barmode="stack",
        labels={"estacion": "Estación", "filas": "Filas", "motivo": "Motivo"},
    )
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"Total en cuarentena: {int(reasons['filas'].sum())} filas.")


def _huecos(rango_fechas) -> None:
    features = _en_rango(load_features(RANGO), rango_fechas)
    gaps = quality.target_gaps(features)
    if gaps.empty:
        st.info("Sin huecos del target en el periodo elegido.")
        return
    st.dataframe(gaps, hide_index=True, use_container_width=True)


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Hay huecos o cuarentenas que obliguen a imputar o excluir? "
        "Rango completo, resolución horaria."
    )

    sinca = load_sinca(RANGO)
    if sinca.empty:
        st.info("Sin datos validados en `data/`. Correr `scripts/pull_data.py`.")
        return

    rango_fechas = filters.date_range(sinca["timestamp"])
    sinca = _en_rango(sinca, rango_fechas)
    quarantine = _en_rango(load_quarantine(), rango_fechas)

    st.subheader("Resumen por serie")
    _resumen(sinca, quarantine)

    st.subheader("Completitud mensual")
    _heatmap(sinca)

    st.subheader("Cuarentenas por motivo y estación")
    _cuarentenas(load_quarantine_reasons())

    st.subheader("Huecos más largos del target")
    st.caption("Top 10 por serie; solo el tramo entre la primera y la última fila.")
    _huecos(rango_fechas)
