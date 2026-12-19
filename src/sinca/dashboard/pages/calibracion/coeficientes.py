"""Página Coeficientes: `a`, `b` y `c` por ventana (G1) o época (G2)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ... import filters, models
from ...calc import calibracion as calc_calibracion
from ...calc import coeficientes as calc_coef
from ...data import data_dir
from ....train import config, partition

TITLE = "Coeficientes"
RANGO = "completo"


def figura(datos: pd.DataFrame, x_col: str) -> go.Figure:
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
        xaxis3_title="Época" if x_col == "epoca" else "Ventana",
    )
    return fig


def _filtros_sidebar(
    fuentes_por_modelo: dict[str, dict[str, calc_coef.Fuente]],
) -> tuple[str, str, str | None, object, str | None, int | None] | None:
    disponibles = [
        clave
        for clave in calc_coef.FUENTES
        if any(clave in fuentes for fuentes in fuentes_por_modelo.values())
    ]
    if not disponibles:
        return None
    with st.sidebar:
        clave = st.selectbox(
            "Calibración",
            disponibles,
            format_func=lambda item: calc_coef.ETIQUETAS_FUENTE.get(item, item),
            key="coef_fuente",
        )
        frames = {
            modelo_id: fuentes[clave]
            for modelo_id, fuentes in fuentes_por_modelo.items()
            if clave in fuentes
        }
        todas = pd.concat(
            [fuente.filas for fuente in frames.values()], ignore_index=True
        )
        por_epoca = all(fuente.por_epoca for fuente in frames.values())

        series = calc_coef.opciones_serie(todas) or list(config.ALL_SERIES)
        serie = st.selectbox("Serie", series, key="coef_serie")

        ventana = None
        if por_epoca:
            ventanas = calc_coef.opciones_ventana(todas)
            if ventanas:
                if st.session_state.get("coef_ventana") not in ventanas:
                    st.session_state["coef_ventana"] = (
                        partition.TEST_WINDOW
                        if partition.TEST_WINDOW in ventanas
                        else ventanas[0]
                    )
                ventana = st.selectbox("Ventana", ventanas, key="coef_ventana")

        semillas = calc_coef.opciones_semilla(todas)
        semilla: object = None
        if len(semillas) > 1:
            if por_epoca:
                opciones = ["Todas", *[str(valor) for valor in semillas]]
                if st.session_state.get("coef_semilla") not in opciones:
                    st.session_state["coef_semilla"] = "Todas"
                elegida = st.selectbox("Semilla", opciones, key="coef_semilla")
                semilla = None if elegida == "Todas" else int(elegida)
            else:
                if st.session_state.get("coef_semilla") not in semillas:
                    st.session_state["coef_semilla"] = semillas[0]
                semilla = st.selectbox("Semilla", semillas, key="coef_semilla")
        elif semillas:
            semilla = semillas[0]

        combos = calc_coef.opciones_combo(todas)
        combo: str | None = None
        if len(combos) > 1:
            if st.session_state.get("coef_combo") not in combos:
                st.session_state["coef_combo"] = combos[0]
            combo = st.selectbox("Combo", combos, key="coef_combo")

        cortes = calc_coef.opciones_corte(todas)
        corte: int | None = None
        if len(cortes) > 1:
            if st.session_state.get("coef_corte") not in cortes:
                st.session_state["coef_corte"] = cortes[0]
            corte = st.selectbox("Corte", cortes, key="coef_corte")
    return clave, serie, ventana, semilla, combo, corte


def render() -> None:
    st.title(TITLE)
    st.caption(
        "Coeficientes de calibración por modelo. G1: `a`, `b` y `c` por ventana "
        "(V0 o V2+V4+V1); G2: por época. En `b` se marcan las referencias "
        "`b = 1` y `b = 2`."
    )

    seleccion = filters.calibracion_sidebar()
    if seleccion is None or not seleccion.modelos:
        return
    fuentes_por_modelo = {
        modelo_id: models.load_coeficientes(modelo_id, data_dir())
        for modelo_id in seleccion.modelos
    }
    filtros = _filtros_sidebar(fuentes_por_modelo)
    if filtros is None:
        st.info("Sin coeficientes de calibración en `data/training/`.")
        return
    clave, serie, ventana, semilla, combo, corte = filtros
    if clave == "v0":
        st.caption("V0 no usa `c`: se muestra 0.")

    for modelo_id in seleccion.modelos:
        definicion = calc_calibracion.definicion(modelo_id)
        fuente = fuentes_por_modelo[modelo_id].get(clave)
        st.subheader(definicion.nombre)
        if fuente is None:
            st.caption(
                f"Sin {calc_coef.ETIQUETAS_FUENTE.get(clave, clave)} para este modelo."
            )
            continue
        if fuente.por_epoca:
            if ventana is None:
                st.caption("Sin ventanas para mostrar por época.")
                continue
            datos = calc_coef.por_epoca(
                fuente.filas,
                ventana,
                serie,
                semilla=semilla,
                combo=combo,
                corte=corte,
            )
            titulo = (
                f"{fuente.etiqueta} · {serie} · {ventana} · por época"
            )
            x_col = "epoca"
        else:
            datos = calc_coef.por_ventana(
                fuente.filas,
                serie,
                semilla=semilla,
                combo=combo,
                corte=corte,
            )
            titulo = f"{fuente.etiqueta} · {serie} · por ventana"
            x_col = "ventana"
        if datos.empty:
            st.caption("Sin filas para la selección.")
            continue
        st.caption(titulo)
        st.plotly_chart(figura(datos, x_col), use_container_width=True)
