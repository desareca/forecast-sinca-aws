"""Página Coeficientes: `a`, `b` y `c` por ventana de cada modelo (design 5)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ... import filters, models
from ...calc import coeficientes as calc_coef
from ...data import data_dir
from ....train import config, partition

TITLE = "Coeficientes"
RANGO = "completo"


def figura(datos: pd.DataFrame, x_col: str = "ventana") -> go.Figure:
    """Tres filas (`a`, `b`, `c`) con líneas `b = 1` y `b = 2`."""
    x = datos[x_col].tolist()
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        subplot_titles=("a", "b", "c"),
    )
    for fila, columna in enumerate(("a", "b", "c"), start=1):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=datos[columna].to_numpy(dtype=float),
                mode="lines+markers",
                name=columna,
                hovertemplate=(
                    f"{x_col} %{{x}}<br>{columna} %{{y:.4f}}<extra></extra>"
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
        showlegend=False,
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
) -> tuple[str, str | None, object, str | None, int | None] | None:
    """Controles propios de un modelo: serie, ventana, semilla, combo y corte."""
    frames = [
        fuente.filas
        for fuente in fuentes.values()
        if fuente.filas is not None and not fuente.filas.empty
    ]
    if not frames:
        return None
    todas = pd.concat(frames, ignore_index=True)
    series = calc_coef.opciones_serie(todas) or list(config.ALL_SERIES)
    ventanas = calc_coef.opciones_ventana(todas)
    semillas = calc_coef.opciones_semilla(todas)
    combos = calc_coef.opciones_combo(todas)
    cortes = calc_coef.opciones_corte(todas)

    columnas = st.columns(5)
    with columnas[0]:
        serie = st.selectbox(
            "Serie", series, key=f"coef_{modelo_id}_serie"
        )
    with columnas[1]:
        ventana = None
        if ventanas:
            defecto = (
                partition.TEST_WINDOW
                if partition.TEST_WINDOW in ventanas
                else ventanas[-1]
            )
            clave = f"coef_{modelo_id}_ventana"
            _opcion(clave, ventanas, defecto)
            ventana = st.selectbox("Ventana", ventanas, key=clave)
    with columnas[2]:
        semilla: object = None
        if semillas:
            clave = f"coef_{modelo_id}_semilla"
            if len(semillas) > 1:
                _opcion(clave, semillas)
                semilla = st.selectbox("Semilla", semillas, key=clave)
            else:
                semilla = semillas[0]
    with columnas[3]:
        combo: str | None = None
        if combos:
            clave = f"coef_{modelo_id}_combo"
            if len(combos) > 1:
                _opcion(clave, combos)
                combo = st.selectbox("Combo", combos, key=clave)
            else:
                combo = combos[0]
    with columnas[4]:
        corte: int | None = None
        if cortes:
            clave = f"coef_{modelo_id}_corte"
            if len(cortes) > 1:
                _opcion(clave, cortes)
                corte = st.selectbox("Corte", cortes, key=clave)
            else:
                corte = cortes[0]
    return serie, ventana, semilla, combo, corte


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
        serie, ventana, semilla, combo, corte = controles
        for clave, fuente in fuentes.items():
            datos = calc_coef.por_ventana(
                fuente.filas,
                serie,
                ventana=ventana,
                semilla=semilla,
                combo=combo,
                corte=corte,
            )
            if datos.empty:
                st.caption(f"Sin filas para {fuente.etiqueta}.")
                continue
            st.caption(f"{fuente.etiqueta} · {serie} · ventana {ventana}")
            st.plotly_chart(
                figura(datos, "ventana"),
                use_container_width=True,
                key=f"coef_{modelo_id}_{clave}",
            )
