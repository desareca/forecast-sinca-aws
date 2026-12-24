"""Página Estabilidad de DMD: `|lambda|` y período del modo por ventana.

Solo grafica: los cálculos están en `dashboard/calc/modes.py`.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ... import filters, models
from ...calc import cobertura as calc_cobertura
from ...calc import hp_modos, precalc, windows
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
    if "n" in tabla.columns:
        for fila in tabla[tabla["n"] > 0].itertuples():
            fig.add_shape(
                type="line",
                x0=posicion[str(fila.ventana)],
                x1=posicion[str(fila.ventana)],
                y0=fila.bajo,
                y1=fila.alto,
                line=dict(color="black", width=2),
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


def _similitud(tabla: pd.DataFrame) -> None:
    x = list(range(len(tabla)))
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=tabla["similitud"].to_numpy(),
            mode="lines+markers",
            customdata=list(tabla["ventana"]),
            hovertemplate="%{customdata}<br>similitud %{y:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=320,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(
            title="Ventana",
            tickmode="array",
            tickvals=x[::3],
            ticktext=[str(name) for name in tabla["ventana"][::3]],
            tickangle=-45,
        ),
        yaxis=dict(title="Similitud con la ventana anterior", range=[0, 1]),
    )
    st.plotly_chart(fig, use_container_width=True)


def render() -> None:
    st.title(TITLE)
    seleccion = filters.dmd_sidebar(seccion=calc_cobertura.DINAMICA)
    if seleccion is None:
        _caption_generica()
        return
    hp = models.usa_hp_modos(seleccion.campana)
    ae = models.usa_ae_operadores(seleccion.campana)
    if hp:
        st.caption(
            "¿El modo elegido se mantiene en el tiempo? |λ|, período y vida "
            "media por ventana. Franjas naranjas: ventana GEC. Koopman HP no "
            "tiene bootstrap ni Φ."
        )
    elif ae:
        st.caption(
            "¿El modo elegido se mantiene en el tiempo? |λ|, período y vida "
            "media por ventana. Franjas naranjas: ventana GEC. AE no tiene "
            "bootstrap, peso por serie ni Φ."
        )
    else:
        _caption_generica()
    filters.aviso_log_dmd(seleccion.campana)

    if hp:
        frame = seleccion.filtrar(
            hp_modos.preparar(models.load_hp_modos(seleccion.campana))
        )
        tabla = hp_modos.estabilidad(frame, seleccion.banda, seleccion.modo)
    elif ae:
        frame = seleccion.filtrar(models.load_ae_modos(seleccion.campana))
        tabla = hp_modos.estabilidad(frame, seleccion.banda, seleccion.modo)
    else:
        if not models.avisar_precalc(seleccion.campana, (precalc.ESTABILIDAD_FILE,)):
            return
        frame = models.load_estabilidad(seleccion.campana)
        filtro = (frame["banda"] == seleccion.banda) & (
            frame["modo"].astype(int) == int(seleccion.modo)
        )
        tabla = frame[filtro].reset_index(drop=True)
    if tabla.empty or tabla["modulo"].isna().all():
        st.info("Sin modos de esa banda en las ventanas de la campaña.")
        return

    _grafico(tabla, "modulo", "|λ| del modo elegido")
    _grafico(tabla, "periodo", "Período del modo elegido (h)")
    if hp:
        _grafico(tabla, "vida_media", "Vida media del modo elegido (h)")
        st.info(
            "Koopman HP no tiene bootstrap ni Φ: sin barras p5–p95 y la "
            "forma por serie no aplica."
        )
        return
    if ae:
        _grafico(tabla, "vida_media", "Vida media del modo elegido (h)")
        st.info(
            "AE no tiene bootstrap, peso por serie ni Φ: sin barras p5–p95 "
            "y la forma por serie no aplica."
        )
        return

    con_bootstrap = tabla[tabla["n"] > 0]
    if not con_bootstrap.empty:
        detalle = " · ".join(
            f"{fila.ventana} (n={int(fila.n)})" for fila in con_bootstrap.itertuples()
        )
        st.caption(f"Bootstrap p5–p95: {detalle}.")
    else:
        st.caption("Sin réplicas del bootstrap en las ventanas de la campaña.")

    st.subheader("Forma del modo entre ventanas")
    similitud = tabla[["ventana", "similitud"]]
    if similitud.empty or similitud["similitud"].isna().all():
        st.info("Sin Φ en `operadores.npz` para comparar la forma del modo.")
        return
    st.caption(
        "Similitud de forma del modo elegido con su ventana anterior: "
        "|⟨Φa, Φb⟩| / (‖Φa‖ ‖Φb‖), de 0 a 1. La última barra compara el test "
        "con 2025-12."
    )
    _similitud(similitud)


def _caption_generica() -> None:
    st.caption(
        "¿El modo elegido se mantiene en el tiempo? |λ| y período por ventana "
        "(36 valid y el test). Franjas naranjas: ventana GEC. Barras negras: "
        "p5–p95 del bootstrap en 2023-01, 2025-01 y el test."
    )
