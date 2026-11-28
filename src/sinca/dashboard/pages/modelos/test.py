"""Página Test de Modelos: real contra predicho y error por mes (design 5).

Solo grafica: los cálculos están en `dashboard/calc/test_series.py`.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ... import filters, models
from ...calc import test_series
from ....train import compare, config, metrics

TITLE = "Test"
RANGO = "completo"

REAL_COLOR = "#a855f7"

SERIE_LABEL = {
    serie: f"{estacion} {filters.POLLUTANT_LABELS.get(pollutant, pollutant)}"
    for serie, (estacion, pollutant) in config.SERIES.items()
}
SERIE_DE = {label: serie for serie, label in SERIE_LABEL.items()}


def _filtros() -> str:
    etiqueta = st.sidebar.selectbox("Serie", list(SERIE_DE), key="test_serie")
    return SERIE_DE[etiqueta]


def _horario(data: pd.DataFrame, serie: str) -> None:
    if data.empty:
        st.info("Sin horas del tramo test para la serie elegida.")
        return
    umbral = metrics.icap_threshold(config.SERIES[serie][1])
    fig = go.Figure()
    real = data.drop_duplicates("timestamp").sort_values("timestamp")
    fig.add_scatter(
        x=real["timestamp"],
        y=real["y_true"],
        mode="lines",
        name="real",
        line=dict(color=REAL_COLOR, width=2),
    )
    for campana, block in data.groupby("campana", sort=False):
        block = block.sort_values("timestamp")
        fig.add_scattergl(
            x=block["timestamp"],
            y=block["y_pred"],
            mode="lines",
            name=str(campana),
            opacity=0.85,
        )
    fig.add_hline(
        y=umbral,
        line_dash="dash",
        line_color="firebrick",
        annotation_text=f"Umbral {umbral:.0f}",
    )
    fig.update_layout(
        height=420,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Fecha",
        yaxis_title="Concentración (ug/m3)",
        legend_title_text="Modelo",
    )
    fig.update_xaxes(
        rangeslider_visible=True,
        rangeslider=dict(bgcolor="#f3f4f6", bordercolor="#9ca3af", borderwidth=1),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Línea violeta: valor real. Línea punteada: umbral del contaminante "
        "(concentración del ancla ICAP 100). Desliza la barra para acercar."
    )


def _mensual(out: pd.DataFrame, metrica: str) -> None:
    data = out.dropna(subset=["valor"])
    if data.empty:
        st.info("Sin meses del test para comparar.")
        return
    fig = px.bar(
        data,
        x="mes",
        y="valor",
        color="campana",
        barmode="group",
        labels={"mes": "Mes", "valor": metrica, "campana": "Modelo"},
    )
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Sigue el modelo a los picos del test y en qué meses falla? Rango completo; "
        "horas comunes o todas."
    )

    seleccion = filters.models_sidebar()
    if seleccion is None or not seleccion.campanas:
        return

    predicciones = models.load_predictions(seleccion.campanas, seleccion.base)
    if predicciones.error:
        st.error(predicciones.error)
        return
    if seleccion.base == compare.COMUNES and len(seleccion.campanas) > 1:
        st.caption("Horas comunes: solo las horas presentes en todas las campañas.")

    serie = _filtros()

    st.subheader("Real contra predicho")
    data = test_series.hourly(predicciones.por_campana, serie)
    _horario(data, serie)

    st.subheader(f"{test_series.METRICA} por mes")
    st.caption(
        "`rmse_pond` sobre las horas del tramo test de cada mes local, con la misma "
        "métrica y umbral que `compare`."
    )
    _mensual(test_series.monthly_error(predicciones.por_campana, serie), test_series.METRICA)
