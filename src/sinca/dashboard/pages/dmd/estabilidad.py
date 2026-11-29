"""Página Estabilidad de DMD: `|lambda|` y período del modo por ventana.

Solo grafica: los cálculos están en `dashboard/calc/modes.py`.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ... import filters, models
from ...calc import modes, windows
from ....train import partition

TITLE = "Estabilidad"
RANGO = "completo"


def _grafico(tabla: pd.DataFrame, columna: str, eje: str) -> None:
    posicion = {str(name): index for index, name in enumerate(tabla["ventana"])}
    x = list(posicion.values())
    fig = go.Figure()
    fig.add_scatter(
        x=x,
        y=tabla[columna].to_numpy(),
        mode="lines+markers",
        name="modo elegido",
        customdata=list(tabla["ventana"]),
        hovertemplate="%{customdata}<br>%{y:.2f}<extra></extra>",
    )
    validas = [str(name) for name in tabla["ventana"] if name != partition.TEST_WINDOW]
    for ini, fin in windows.gec_spans(validas):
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
            ticktext=[str(name) for name in tabla["ventana"][::3]],
            tickangle=-45,
        ),
        yaxis_title=eje,
    )
    st.plotly_chart(fig, use_container_width=True)


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿El modo elegido se mantiene en el tiempo? |λ| y período por ventana "
        "(36 valid y el test). Franjas naranjas: ventana GEC."
    )

    seleccion = filters.dmd_sidebar()
    if seleccion is None:
        return

    frame = seleccion.filtrar(models.load_modos(seleccion.campana))
    tabla = modes.estabilidad(frame, seleccion.banda, seleccion.modo)
    if tabla.empty or tabla["modulo"].isna().all():
        st.info("Sin modos de esa banda en las ventanas de la campaña.")
        return

    _grafico(tabla, "modulo", "|λ| del modo elegido")
    _grafico(tabla, "periodo", "Período del modo elegido (h)")
