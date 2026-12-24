"""Página Coeficientes: `a`, `b` y `c` por ventana de cada modelo (design 5)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ... import filters, models
from ...calc import coeficientes as calc_coef
from ...data import data_dir
from ....train import config

TITLE = "Coeficientes"
RANGO = "completo"


def figura(datos_por_fuente: dict[str, pd.DataFrame]) -> go.Figure:
    """Tres filas (`a`, `b`, `c`), fuentes juntas por ventana, con `b = 1` y `b = 2`."""
    todas = pd.concat(
        [frame for frame in datos_por_fuente.values() if frame is not None],
        ignore_index=True,
    )
    ventanas = calc_coef.opciones_ventana(todas)
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        subplot_titles=("a", "b", "c"),
    )
    for fila, columna in enumerate(("a", "b", "c"), start=1):
        for etiqueta, datos in datos_por_fuente.items():
            alineado = (
                datos.set_index("ventana")
                .reindex(ventanas)
                .reset_index()
            )
            fig.add_trace(
                go.Scatter(
                    x=alineado["ventana"].tolist(),
                    y=alineado[columna].to_numpy(dtype=float),
                    mode="lines+markers",
                    name=etiqueta,
                    legendgroup=etiqueta,
                    showlegend=fila == 1,
                    hovertemplate=(
                        f"{etiqueta} · {columna} · %{{x}}"
                        "<br>%{y:.4f}<extra></extra>"
                    ),
                ),
                row=fila,
                col=1,
            )
    for valor in calc_coef.B_REFERENCIAS:
        fig.add_hline(
            y=float(valor),
            row=2,
            col=1,
            line_dash="dash",
            line_color="gray",
            annotation_text=f"b = {valor:g}",
            annotation_position="top left",
        )
    fig.update_layout(
        height=620,
        margin=dict(l=0, r=0, t=30, b=0),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0.0),
        xaxis3_title="Ventana",
    )
    return fig


def _opcion(clave: str, opciones: list, defecto=None):
    """Valor de un widget con memoria propia por modelo."""
    if st.session_state.get(clave) not in opciones:
        st.session_state[clave] = opciones[0] if defecto is None else defecto
    return st.session_state[clave]


def controles_modelo(
    modelo_id: str, fuentes: dict[str, calc_coef.Fuente]
) -> tuple[str, object, str | None, int | None] | None:
    """Controles propios de un modelo: serie, semilla, combo y corte."""
    frames = [
        fuente.filas
        for fuente in fuentes.values()
        if fuente.filas is not None and not fuente.filas.empty
    ]
    if not frames:
        return None
    todas = pd.concat(frames, ignore_index=True)
    series = calc_coef.opciones_serie(todas) or list(config.ALL_SERIES)
    semillas = calc_coef.opciones_semilla(todas)
    combos = calc_coef.opciones_combo(todas)
    cortes = calc_coef.opciones_corte(todas)

    columnas = st.columns(4)
    with columnas[0]:
        serie = st.selectbox(
            "Serie", series, key=f"coef_{modelo_id}_serie"
        )
    with columnas[1]:
        semilla: object = None
        if semillas:
            clave = f"coef_{modelo_id}_semilla"
            if len(semillas) > 1:
                _opcion(clave, semillas)
                semilla = st.selectbox("Semilla", semillas, key=clave)
            else:
                semilla = semillas[0]
    with columnas[2]:
        combo: str | None = None
        if combos:
            clave = f"coef_{modelo_id}_combo"
            if len(combos) > 1:
                _opcion(clave, combos)
                combo = st.selectbox("Combo", combos, key=clave)
            else:
                combo = combos[0]
    with columnas[3]:
        corte: int | None = None
        if cortes:
            clave = f"coef_{modelo_id}_corte"
            if len(cortes) > 1:
                _opcion(clave, cortes)
                corte = st.selectbox("Corte", cortes, key=clave)
            else:
                corte = cortes[0]
    return serie, semilla, combo, corte


def render() -> None:
    st.title(TITLE)
    st.caption(
        "Coeficientes de calibración por modelo: `a`, `b` y `c` por ventana y "
        "serie, de V0 y V2+V4+V1. En `b` se marcan las referencias `b = 1` y "
        "`b = 2`. V0 no usa `c`: se muestra 0."
    )

    seleccion = filters.calibracion_sidebar()
    if seleccion is None or not seleccion.modelos:
        return
    for indice, modelo_id in enumerate(seleccion.modelos):
        if not filters.toggle_modelo(
            "cal_coef_abrir", modelo_id, indice == 0
        ):
            continue
        fuentes = models.load_coeficientes(modelo_id, data_dir())
        st.subheader(modelo_id)
        if not fuentes:
            st.caption("Sin coeficientes de calibración para este modelo.")
            continue
        controles = controles_modelo(modelo_id, fuentes)
        if controles is None:
            st.caption("Sin filas para la selección.")
            continue
        serie, semilla, combo, corte = controles
        por_fuente = {
            fuente.etiqueta: calc_coef.por_ventana(
                fuente.filas,
                serie,
                semilla=semilla,
                combo=combo,
                corte=corte,
            )
            for fuente in fuentes.values()
        }
        por_fuente = {
            etiqueta: datos
            for etiqueta, datos in por_fuente.items()
            if datos is not None and not datos.empty
        }
        if not por_fuente:
            st.caption("Sin filas para la selección.")
            continue
        st.caption(f"{serie} · {' y '.join(por_fuente)} en todas las ventanas")
        st.plotly_chart(
            figura(por_fuente),
            use_container_width=True,
            key=f"coef_{modelo_id}",
        )
