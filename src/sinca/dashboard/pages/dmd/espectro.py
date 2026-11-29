"""Página Espectro de DMD: `lambda` en el plano complejo, por ventana.

Solo grafica: los cálculos están en `dashboard/calc/modes.py`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ... import filters, models
from ...calc import modes

TITLE = "Espectro"
RANGO = "completo"

COLORES = {
    modes.DIARIO: "#1f77b4",
    modes.SEMIDIARIO: "#ff7f0e",
    modes.LENTO: "#2ca02c",
    modes.OTRAS: "#9467bd",
}


def _hover(frame: pd.DataFrame) -> list[list[float]]:
    return list(
        zip(
            frame["modulo"].astype(float),
            frame["periodo_h"].astype(float),
        )
    )


def _traza(frame: pd.DataFrame, banda: str, inestable: bool) -> go.Scatter:
    color = COLORES.get(banda, "#7f7f7f")
    nombre = f"{banda} · |λ| > 1" if inestable else banda
    return go.Scatter(
        x=frame["lambda_re"],
        y=frame["lambda_im"],
        mode="markers",
        name=nombre,
        marker=dict(
            color=color,
            size=11 if inestable else 8,
            symbol="x-thin" if inestable else "circle",
            line=dict(color="black" if inestable else color, width=2),
        ),
        customdata=_hover(frame),
        hovertemplate=(
            "Re %{x:.3f} · Im %{y:.3f}<br>"
            "|λ| %{customdata[0]:.3f}<br>"
            "período %{customdata[1]:.1f} h<extra></extra>"
        ),
    )


def _grafico(ajuste: pd.DataFrame, replicas: pd.DataFrame) -> go.Figure:
    circulo = np.linspace(0.0, 2.0 * np.pi, 200)
    fig = go.Figure()
    fig.add_scatter(
        x=np.cos(circulo),
        y=np.sin(circulo),
        mode="lines",
        name="|λ| = 1",
        line=dict(color="gray", dash="dot"),
        hoverinfo="skip",
    )
    if not replicas.empty:
        fig.add_scatter(
            x=replicas["lambda_re"],
            y=replicas["lambda_im"],
            mode="markers",
            name=f"bootstrap ({replicas['replica'].nunique()} réplicas)",
            marker=dict(color="lightgray", size=4),
            opacity=0.6,
            hoverinfo="skip",
        )
    for banda in modes.BANDAS:
        de_banda = ajuste[ajuste["banda"] == banda]
        for inestable in (False, True):
            grupo = de_banda[de_banda["inestable"] == inestable]
            if grupo.empty:
                continue
            fig.add_trace(_traza(grupo, banda, inestable))
    fig.update_layout(
        height=600,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(title="Parte real", zeroline=True, zerolinewidth=1),
        yaxis=dict(
            title="Parte imaginaria",
            zeroline=True,
            zerolinewidth=1,
            scaleanchor="x",
            scaleratio=1,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Dónde están los modos en el plano complejo? Color por banda; los "
        "λ fuera del círculo unitario van marcados con ×. En 2023-01, 2025-01 "
        "y el test se suman en gris los λ del bootstrap."
    )

    seleccion = filters.dmd_sidebar(con_ventana=True)
    if seleccion is None:
        return
    if seleccion.ventana is None:
        st.info("Sin ventanas en `zona/modos.parquet`.")
        return

    frame = seleccion.filtrar(models.load_modos(seleccion.campana))
    ajuste = modes.con_banda(modes.de_ventana(frame, seleccion.ventana))
    if ajuste.empty:
        st.info(f"Sin modos en la ventana {seleccion.ventana}.")
        return

    st.subheader(f"Ventana {seleccion.ventana}")
    st.plotly_chart(_grafico(ajuste, modes.replicas(frame, seleccion.ventana)),
                    use_container_width=True)
