"""Página Ventanas de Modelos: error por ventana de validación (design 5).

Solo grafica: los cálculos están en `dashboard/calc/windows.py`.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ... import filters, models
from ...calc import windows
from ....train import compare, config

TITLE = "Ventanas"
RANGO = "completo"

SERIE_LABEL = {
    serie: f"{estacion} {filters.POLLUTANT_LABELS.get(pollutant, pollutant)}"
    for serie, (estacion, pollutant) in config.SERIES.items()
}
SERIE_LABEL[windows.PROMEDIO] = "promedio"
SERIE_DE = {label: serie for serie, label in SERIE_LABEL.items()}


def _filtros() -> tuple[str, str]:
    etiqueta = st.sidebar.selectbox("Serie", list(SERIE_DE), key="ventanas_serie")
    metrica = st.sidebar.selectbox(
        "Métrica", list(compare.METRICAS_MD), key="ventanas_metrica"
    )
    return SERIE_DE[etiqueta], metrica


def _grafico(wide: pd.DataFrame, metrica: str) -> None:
    if wide.empty:
        st.info("Sin ventanas de validación para la selección.")
        return
    posicion = {str(name): index for index, name in enumerate(wide.index)}
    x = list(posicion.values())
    fig = go.Figure()
    for campana in wide.columns:
        fig.add_scatter(
            x=x,
            y=wide[campana].to_numpy(),
            mode="lines+markers",
            name=str(campana),
            customdata=list(wide.index),
            hovertemplate="%{customdata}<br>%{y:.2f}<extra>"
            + str(campana)
            + "</extra>",
        )
    for ini, fin in windows.gec_spans(wide.index):
        fig.add_vrect(
            x0=posicion[ini] - 0.5,
            x1=posicion[fin] + 0.5,
            fillcolor="orange",
            opacity=0.12,
            line_width=0,
        )
    fig.update_layout(
        height=400,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(
            title="Ventana",
            tickmode="array",
            tickvals=x[::3],
            ticktext=[name for name in wide.index[::3]],
            tickangle=-45,
        ),
        yaxis_title=metrica,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Una línea por modelo sobre las 36 ventanas valid. Franjas naranjas: "
        "ventana GEC (1 de abril a 15 de septiembre)."
    )


def _mayores(tabla: pd.DataFrame, metrica: str, serie: str) -> None:
    out = windows.mayor_error(tabla, metrica, serie, top=5)
    if out.empty:
        st.info("Sin ventanas para rankear.")
        return
    out = out.assign(puesto=out.groupby("campana").cumcount() + 1)
    display = out.pivot(index="campana", columns="puesto", values="valor")
    display.columns = [f"#{puesto}" for puesto in display.columns]
    display.index.name = "Modelo"
    st.dataframe(display.round(2), use_container_width=True)


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿El error es estable o se concentra en algunas ventanas? Rango completo; "
        "horas comunes o todas."
    )

    seleccion = filters.models_sidebar()
    if seleccion is None or not seleccion.campanas:
        return

    cargada = models.load_table(seleccion.campanas, seleccion.base)
    if cargada.error:
        st.error(cargada.error)
        return
    if seleccion.base == compare.COMUNES and len(seleccion.campanas) > 1:
        st.caption(f"Horas comunes: {cargada.comunes} filas (serie, ventana, tramo y timestamp).")
    for aviso in cargada.avisos:
        st.caption(aviso)

    serie, metrica = _filtros()

    st.subheader("Error por ventana")
    _grafico(windows.serie_por_ventana(cargada.tabla, metrica, serie), metrica)

    st.subheader("5 ventanas de mayor error")
    st.caption(
        "Por modelo y de mayor a menor. En los sesgos se ordena por valor absoluto, "
        "así que el signo del valor indica el sentido del error."
    )
    _mayores(cargada.tabla, metrica, serie)
