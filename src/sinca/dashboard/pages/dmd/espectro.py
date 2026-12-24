"""Página Espectro de DMD: `lambda` en el plano complejo, por ventana.

Solo grafica: los cálculos están en `dashboard/calc/modes.py`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ... import filters, models
from ...calc import cobertura as calc_cobertura
from ...calc import hp_modos, modes, precalc
from ....train import config

TITLE = "Espectro"
RANGO = "completo"

COLORES = {
    modes.DIARIO: "#1f77b4",
    modes.SEMIDIARIO: "#ff7f0e",
    modes.LENTO: "#2ca02c",
    modes.OTRAS: "#9467bd",
}


def _etiqueta(slug: str) -> str:
    """Nombre legible de una serie: `MP2.5 · Padre Las Casas II`."""
    estacion, contaminante = config.SERIES.get(slug, (slug, ""))
    return f"{filters.POLLUTANT_LABELS.get(contaminante, contaminante)} · {estacion}"


def _barras_pesos(pesos: pd.DataFrame) -> go.Figure:
    tabla = pesos.assign(etiqueta=[_etiqueta(s) for s in pesos["serie"]])
    tabla = tabla.sort_values("peso")
    fig = go.Figure(
        go.Bar(
            x=tabla["peso"] * 100.0,
            y=tabla["etiqueta"],
            orientation="h",
            marker_color="#1f77b4",
            text=[f"{valor:.0f} %" for valor in tabla["peso"] * 100.0],
            textposition="auto",
            hovertemplate="%{y}<br>%{x:.1f} %<extra></extra>",
        )
    )
    fig.update_layout(
        height=260,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(title="Peso en el modo (%)", range=[0, 100]),
        yaxis_title=None,
    )
    return fig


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
        "y el test se suman en gris los λ del bootstrap (DMD). Koopman HP y "
        "AE grafican λ = r·e^{iθ} sin réplicas."
    )

    seleccion = filters.dmd_sidebar(
        con_ventana=True, seccion=calc_cobertura.DINAMICA
    )
    if seleccion is None:
        return
    filters.aviso_log_dmd(seleccion.campana)
    hp = models.usa_hp_modos(seleccion.campana)
    ae = models.usa_ae_operadores(seleccion.campana)
    if seleccion.ventana is None:
        if hp:
            origen = "zona/hp_modos.parquet"
        elif ae:
            origen = "zona/operadores.npz"
        else:
            origen = "zona/modos.parquet"
        st.info(f"Sin ventanas en `{origen}`.")
        return
    if hp:
        frame = seleccion.filtrar(
            hp_modos.preparar(models.load_hp_modos(seleccion.campana))
        )
        replicas = pd.DataFrame()
    elif ae:
        frame = seleccion.filtrar(models.load_ae_modos(seleccion.campana))
        replicas = pd.DataFrame()
    else:
        if not models.avisar_precalc(seleccion.campana, (precalc.ESPECTRO_FILE,)):
            return
        frame = seleccion.filtrar(models.load_espectro(seleccion.campana))
        replicas = modes.replicas(frame, seleccion.ventana)

    ajuste = modes.de_ventana(frame, seleccion.ventana)
    if ajuste.empty:
        st.info(f"Sin modos en la ventana {seleccion.ventana}.")
        return

    st.subheader(f"Ventana {seleccion.ventana}")
    st.plotly_chart(_grafico(ajuste, replicas), use_container_width=True)

    pesos = modes.pesos_modo(
        frame, seleccion.ventana, seleccion.banda, seleccion.modo
    )
    if pesos.empty:
        if hp:
            st.info("Koopman HP no guarda peso por serie.")
        elif ae:
            st.info("AE no guarda peso por serie ni bootstrap.")
        else:
            st.info("Sin peso por serie para ese modo en la ventana.")
        return
    st.subheader(f"Forma del modo {seleccion.modo} {seleccion.banda}")
    st.caption(
        "Peso de cada serie en el modo elegido (|Φ|² normalizado por modo). "
        "Sale de `modos.parquet`; no se recalcula Φ."
    )
    st.plotly_chart(_barras_pesos(pesos), use_container_width=True)
