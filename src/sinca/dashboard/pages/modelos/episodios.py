"""Página Episodios de Modelos: confusión diaria de `ICAP_zona` (design 5).

Solo grafica: los cálculos están en `dashboard/calc/model_episodes.py`.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ... import filters, models
from ...calc import campaigns as calc_campaigns
from ...calc import model_episodes
from ....train import compare

TITLE = "Episodios"
RANGO = "completo"

ETIQUETAS = {"valid": "Validación", "test": "Test"}
COLORES = {
    "acierto": "#166534",
    "perdido": "#b91c1c",
    "falsa alarma": "#d97706",
    "normal": "#e5e7eb",
}
ORDEN = list(model_episodes.ESTADOS)


def _filtros(campanas) -> tuple[str, str]:
    tramo = st.sidebar.radio(
        "Tramo",
        list(model_episodes.TRAMOS),
        format_func=lambda value: ETIQUETAS[value],
        key="episodios_tramo",
    )
    modelo = st.sidebar.selectbox("Modelo", list(campanas), key="episodios_modelo")
    return tramo, modelo


def _kpis(out: pd.DataFrame) -> None:
    columnas = [
        "recall",
        "precision",
        "f1",
        "accuracy",
        "falsas_alarmas",
        "tp",
        "fn",
        "fp",
        "tn",
    ]
    display = out.set_index("campana")[columnas].round(3)
    display.index.name = "Modelo"
    st.dataframe(display, use_container_width=True)


ALTO_BASE = 60
ALTO_POR_MODELO = 24
ALTO_BASE_LEYENDA = 20
ALTO_POR_FILA = 30


def _alto(data: pd.DataFrame) -> int:
    """La regla por modelo, pero nunca menos que el alto de la leyenda.

    La leyenda lleva una fila por estado más la del título "Estado".
    """
    modelos = int(data["campana"].nunique())
    filas = int(data["estado"].nunique()) + 1
    return max(
        ALTO_BASE + ALTO_POR_MODELO * modelos,
        ALTO_BASE_LEYENDA + ALTO_POR_FILA * filas,
    )


def _franja(dias: pd.DataFrame) -> None:
    if dias.empty:
        st.info("Sin días de las 23:00 para el tramo elegido.")
        return
    data = dias.assign(dia=pd.to_datetime(dias["dia"]))
    fig = px.scatter(
        data,
        x="dia",
        y="campana",
        color="estado",
        color_discrete_map=COLORES,
        category_orders={"estado": ORDEN},
        hover_data={"icap_real": ":.0f", "icap_pred": ":.0f", "estado": False},
    )
    fig.update_traces(marker=dict(symbol="square", size=16))
    fig.update_layout(
        height=_alto(data),
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Día",
        yaxis_title="",
        legend_title_text="Estado",
    )
    st.plotly_chart(fig, use_container_width=True)


def _fallos(dias: pd.DataFrame, modelo: str) -> None:
    out = model_episodes.dias_con_fallo(dias, modelo)
    if out.empty:
        st.info("Ese modelo no tiene días con fallo en el tramo.")
        return
    display = out[["dia", "estado", "icap_real", "icap_pred"]].copy()
    display["icap_real"] = display["icap_real"].round(0)
    display["icap_pred"] = display["icap_pred"].round(0)
    display.columns = ["día", "estado", "ICAP real", "ICAP predicho"]
    st.dataframe(display, use_container_width=True, hide_index=True)


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿El modelo anticipa los episodios o avisa de más? Día = fila de las 23:00 "
        "locales; solo horas con las 6 series. Rango completo."
    )

    seleccion = filters.models_sidebar()
    if seleccion is None or not seleccion.campanas:
        return
    filters.mostrar_notas_modelos(seleccion.campanas)

    predicciones = models.load_predictions(seleccion.campanas, seleccion.base)
    if predicciones.error:
        st.error(predicciones.error)
        return
    if seleccion.base == compare.COMUNES and len(seleccion.campanas) > 1:
        st.caption("Horas comunes: solo las horas presentes en todas las campañas.")

    cortos = calc_campaigns.etiquetas_tabla(seleccion.campanas, models.data_dir())
    por_campana = {
        cortos.get(str(nombre), str(nombre)): frame
        for nombre, frame in predicciones.por_campana.items()
    }
    zonas = model_episodes.zonas(por_campana)
    if zonas.sin_icap:
        st.warning(
            "Sin `icap_zona` (les falta alguna de las 6 series): "
            + ", ".join(zonas.sin_icap)
        )
    campanas = tuple(zonas.por_campana)
    if not campanas:
        st.info("Ninguna campaña tiene `icap_zona` para calcular episodios.")
        return

    tramo, modelo = _filtros(campanas)

    st.subheader("KPIs por modelo")
    st.caption(
        "Episodio = `ICAP_zona` mayor que 100. TP acierto, FN perdido, FP falsa "
        "alarma, TN normal. La tasa de falsas alarmas es FP / (FP + TN)."
    )
    _kpis(model_episodes.confusion(zonas, tramo))

    st.subheader("Franja diaria")
    st.caption(
        "Un cuadrado por día y modelo: verde acierto, rojo perdido, ámbar falsa "
        "alarma y gris normal."
    )
    dias = model_episodes.franja(zonas, tramo)
    _franja(dias)

    st.subheader("Días con fallo")
    _fallos(dias, modelo)
