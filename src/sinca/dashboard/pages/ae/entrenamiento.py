"""Página Entrenamiento de AE: curvas del test y búsqueda GEC (design 9).

Solo grafica: las curvas y marcas salen de `dashboard/calc/ae.py`.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ... import data, filters
from ...calc import ae as calc_ae
from ...calc import campaigns as calc_campaigns

TITLE = "Entrenamiento"
RANGO = "completo"

ORIGEN_LABEL = {"busqueda": "búsqueda", "reajuste": "reajuste"}
TIPO_TITULO = {
    "mejor_epoca": "Mejores épocas",
    "epocas": "Épocas totales (parada)",
}


def _valida(clave: str, opciones: list) -> None:
    """Borra el estado de un filtro si su valor ya no está en las opciones."""
    if st.session_state.get(clave) not in opciones:
        st.session_state.pop(clave, None)


def _curvas_test(curvas: pd.DataFrame) -> None:
    if curvas.empty:
        st.info("`entrenamiento.json` no trae curvas del test.")
        return
    fig = go.Figure()
    for semilla, block in curvas.groupby("semilla", sort=True):
        fig.add_scatter(
            x=block["epoca"],
            y=block["rec"],
            mode="lines+markers",
            name=f"semilla {semilla} · rec",
        )
        if block["pred"].notna().any():
            fig.add_scatter(
                x=block["epoca"],
                y=block["pred"],
                mode="lines+markers",
                name=f"semilla {semilla} · pred",
                line=dict(dash="dash"),
            )
    fig.update_layout(
        height=360,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Época",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)
    if curvas["pred"].isna().all():
        st.caption("`pred` queda vacío con β = 0; `rec` se ve completa.")


def _filtros_busqueda(opciones: pd.DataFrame) -> tuple[int | None, str | None, int | None]:
    """(d, ventana, semilla) del selector, con clave fija por campo."""
    valores: list = []
    for columna, clave in (
        ("d", "ae_busqueda_d"),
        ("ventana", "ae_busqueda_ventana"),
        ("semilla", "ae_busqueda_semilla"),
    ):
        valores_columna = list(dict.fromkeys(opciones[columna]))
        _valida(clave, valores_columna)
        valor = st.selectbox(
            {"d": "Dimensión (d)", "ventana": "Ventana", "semilla": "Semilla"}[columna],
            valores_columna,
            key=clave,
        )
        valores.append(valor)
    return valores[0], valores[1], valores[2]


def _curva_busqueda(curva: dict) -> None:
    curvas = curva["curvas"].assign(
        ridge=curva["curvas"]["ridge"].map(lambda valor: "sin ridge" if pd.isna(valor) else str(valor))
    )
    fig = go.Figure()
    for ridge, block in curvas.groupby("ridge", sort=True):
        fig.add_scatter(
            x=block["epoca"],
            y=block["rmse_pond"],
            mode="lines+markers",
            name=f"ridge {ridge}",
        )
    if curva["mejor_epoca"] is not None:
        fig.add_vline(
            x=curva["mejor_epoca"],
            line_color="green",
            annotation_text=f"mejor {curva['mejor_epoca']}",
        )
    for epoca in curva["baja_lr"]:
        fig.add_vline(
            x=epoca,
            line_dash="dot",
            line_color="orange",
            annotation_text=f"baja lr {epoca}",
        )
    if curva["epocas"] is not None:
        fig.add_vline(
            x=curva["epocas"],
            line_dash="dash",
            line_color="firebrick",
            annotation_text=f"parada {curva['epocas']}",
        )
    fig.update_layout(
        height=360,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Época",
        yaxis_title="`rmse_pond` del ridge",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"(d {curva['d']} · ventana {curva['ventana']} · semilla {curva['semilla']}): "
        "`rmse_pond` por ridge y época, con la mejor época, las bajadas de lr y la "
        "parada marcadas."
    )


def _histogramas(hist: pd.DataFrame) -> None:
    for tipo in calc_ae.HISTOGRAMA_TIPOS:
        block = hist[hist["tipo"] == tipo]
        if block.empty:
            continue
        st.subheader(TIPO_TITULO.get(tipo, tipo), divider=True)
        fig = px.bar(
            block.assign(origen=block["origen"].map(ORIGEN_LABEL)),
            x="epoca",
            y="n",
            color="origen",
            barmode="group",
            labels={"epoca": "Época", "n": "Corridas", "origen": "Origen"},
        )
        fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, use_container_width=True)


def _epocas_test(epocas: dict) -> None:
    col1, col2 = st.columns(2)
    col1.metric(
        "Épocas del test (E)",
        "–" if epocas["epocas"] is None else int(epocas["epocas"]),
    )
    col2.metric(
        "Bajada de lr del test",
        "–" if epocas["baja_lr_en"] is None else f"época {int(epocas['baja_lr_en'])}",
    )


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Cómo aprende el AE? Curvas del test por semilla y, en la búsqueda GEC, la "
        "curva elegida, los histogramas de épocas y las épocas del test. Rango completo."
    )

    seleccion = filters.ae_sidebar()
    if seleccion is None or not seleccion.campanas:
        return
    nombre = seleccion.campanas[0]
    folder = calc_campaigns.carpeta(data.data_dir(), nombre)
    etiqueta = calc_campaigns.nombre_corto(nombre)
    if calc_campaigns.es_log(folder):
        st.info(
            f"{etiqueta}: campaña log1p; `rec` y `pred` están en z-log y no se "
            "comparan con las de su homóloga."
        )

    st.subheader("Test")
    _curvas_test(calc_ae.curvas_entrenamiento(calc_ae.leer_entrenamiento(folder)))

    doc = calc_ae.leer_curvas(folder)
    opciones = calc_ae.opciones_busqueda(doc)
    if opciones.empty:
        st.info("Sin `curvas.json`: solo las curvas del test y no las de la búsqueda.")
        return

    st.subheader("Búsqueda GEC", divider=True)
    curva = calc_ae.curva_busqueda(doc, *_filtros_busqueda(opciones))
    if curva is not None:
        _curva_busqueda(curva)

    st.subheader("Histogramas", divider=True)
    _histogramas(calc_ae.histogramas(doc))

    st.subheader("Test final", divider=True)
    _epocas_test(calc_ae.epocas_test(doc))
