"""Página Meteo (rango completo): completitud, huecos y estado del DMDc.

Solo lee `data/validated/`; los cálculos están en `dashboard/calc/meteo.py`,
`dashboard/calc/quality.py` y `dashboard/calc/meteo_imputacion.py` (design 1,
2, 7 y 14).
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ...calc import meteo, meteo_imputacion, quality
from ...data import (
    load_calidad_imputacion,
    load_imputacion,
    load_meteo_zona,
    load_sinca,
)

TITLE = "Meteo"
RANGO = "completo"

RESUMEN_LABELS = {
    "serie": "Serie",
    "n_huecos": "Huecos",
    "horas_en_huecos": "Horas en huecos",
    "hueco_max_horas": "Hueco mayor (h)",
}
HUECOS_LABELS = {"serie": "Serie", "inicio": "Inicio", "fin": "Fin", "horas": "Horas"}
CALIDAD_LABELS = {
    "variable": "Variable",
    "metodo": "Método",
    "largo": "Largo (h)",
    "n_huecos": "Huecos",
    "n": "Horas imputadas",
    "cobertura": "Cobertura",
    "rmse": "RMSE",
    "mae": "MAE",
    "sesgo": "Sesgo",
    "rmse_interp": "RMSE interp",
}
AJUSTES_LABELS = {
    "serie": "Serie",
    "vecina": "Vecina",
    "n": "Horas",
    "r": "r",
    "pendiente": "Pendiente",
    "intercepto": "Intercepto",
    "offset": "Offset",
    "rmse": "RMSE",
    "elegida": "Elegida",
    "usa_vecina": "Usa vecina",
}


def _span(sinca: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Rango fijo: del primer al último timestamp de SINCA."""
    stamps = pd.to_datetime(sinca["timestamp"])
    return stamps.min(), stamps.max()


def _series_meteo(sinca: pd.DataFrame) -> list[str]:
    """Todas las series `Estacion|variable` de meteo presentes en SINCA."""
    estaciones = sorted(sinca["estacion"].astype(str).unique())
    variables = meteo.meteo_variables(sinca)
    return [f"{estacion}|{variable}" for estacion in estaciones for variable in variables]


def _completitud(sinca: pd.DataFrame, span) -> None:
    con_imp = st.checkbox("Con imputación", key="meteo_imp_comp")
    datos = sinca if not con_imp else meteo_imputacion.sinca_imputado(sinca, load_imputacion())
    mensual = quality.monthly_completeness(
        datos, pollutants=meteo.meteo_variables(datos), span=span
    )
    if mensual.empty:
        st.info("Sin series de meteo para el rango.")
        return
    mensual["mes"] = mensual["mes"].astype(str)
    pivot = mensual.pivot(index="serie", columns="mes", values="completitud") * 100
    fig = px.imshow(
        pivot.round(1),
        aspect="auto",
        color_continuous_scale="RdBu",
        zmin=0.0,
        zmax=100.0,
        labels={"x": "Mes", "y": "Serie", "color": "Completitud (%)"},
    )
    fig.update_traces(hovertemplate="%{y}<br>%{x}<br>%{z:.1f} %<extra></extra>")
    fig.update_layout(
        height=40 * len(pivot) + 60,
        margin=dict(l=0, r=0, t=10, b=0),
        coloraxis_colorbar=dict(title="Completitud (%)", ticksuffix="%"),
    )
    st.plotly_chart(fig, use_container_width=True)


def _huecos(sinca: pd.DataFrame, span) -> None:
    huecos = meteo.huecos_meteo(sinca, span)
    resumen = meteo.resumen_huecos(huecos, _series_meteo(sinca))
    tabla = resumen[list(RESUMEN_LABELS)].rename(columns=RESUMEN_LABELS)
    st.dataframe(tabla, hide_index=True, use_container_width=True)
    if huecos.empty:
        st.info("Sin huecos de más de 4 h en el rango.")
        return
    lista = huecos[list(HUECOS_LABELS)].rename(columns=HUECOS_LABELS)
    st.dataframe(lista, hide_index=True, use_container_width=True)


SIN_NIELOL = "Sin Nielol|rhum"
TRAMOS = {"Evaluación": "eval", "Train": "train"}


def _selector(disponibles: list[str]) -> list[str]:
    opciones = ["Todas"]
    if "Nielol|rhum" in disponibles:
        opciones.append(SIN_NIELOL)
    opciones.append("Elegir")
    conjunto = st.radio("Series del estado", opciones, key="meteo_conjunto")
    if conjunto == "Elegir":
        return st.multiselect(
            "Series a incluir", disponibles, default=disponibles, key="meteo_series"
        )
    if conjunto == SIN_NIELOL:
        return [serie for serie in disponibles if serie != "Nielol|rhum"]
    return list(disponibles)


def _tramo() -> str:
    etiqueta = st.radio("Tramo", list(TRAMOS), key="meteo_tramo")
    return TRAMOS[etiqueta]


def _estado(zona) -> None:
    con_mp_previo = bool(st.session_state.get("meteo_mp", False))
    h_previo = int(st.session_state.get("meteo_h", 96))
    imp_previo = bool(st.session_state.get("meteo_imp_estado", False))
    mp_titulo = (
        f"meteo + MP (h = {h_previo})" if con_mp_previo else "solo meteo"
    )
    imp_titulo = "con imputación" if imp_previo else "sin imputación"
    st.subheader(f"Estado completo (24 retardos) — {mp_titulo} — {imp_titulo}")
    if zona.meteo is None or zona.meteo.empty:
        st.info("La regla B no deja series de meteo para el estado.")
        return
    disponibles = list(zona.meteo.columns)
    series = _selector(disponibles)
    tramo = _tramo()

    con_mp = st.checkbox("Con MP (h)", key="meteo_mp")
    mp = None
    if con_mp:
        h = int(st.selectbox("h (MP)", (48, 72, 96), index=2, key="meteo_h"))
        mp = (zona.values, zona.observado, h)

    con_imp = st.checkbox("Con imputación", key="meteo_imp_estado")
    fuente = zona if not con_imp else meteo.con_imputacion(zona, load_imputacion())

    if not series:
        st.info("Elige al menos una serie para el estado completo.")
        return

    tabla = meteo.por_ventana(fuente.meteo, series, tramo=tramo, mp=mp)
    datos = tabla.assign(pct=tabla["pct"] * 100)
    fig = px.bar(
        datos,
        x="ventana",
        y="pct",
        labels={"ventana": "Ventana", "pct": "% horas completas"},
    )
    fig.add_hline(
        y=60.0,
        line_dash="dash",
        line_color="gray",
        annotation_text="60 %",
        annotation_position="top left",
    )
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)

    matriz = meteo.por_serie_ventana(fuente.meteo, series, tramo=tramo, mp=mp) * 100
    fig2 = px.imshow(
        matriz.round(1),
        aspect="auto",
        color_continuous_scale="RdBu",
        zmin=0.0,
        zmax=100.0,
        labels={"x": "Ventana", "y": "Serie", "color": "% horas completas"},
    )
    fig2.update_layout(
        height=40 * len(matriz) + 60,
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig2, use_container_width=True)


def _calidad() -> None:
    st.subheader("Calidad de la imputación")
    tabla, ajustes = load_calidad_imputacion()
    if tabla is None or tabla.empty:
        st.info("Sin datos de meteo para evaluar la imputación.")
        return
    largos = ["todos", *[t for t in meteo_imputacion.TRAMOS if t in set(tabla["largo"])]]
    variables = ["Todas", *sorted(tabla["variable"].unique())]
    variable = st.selectbox("Variable", variables, key="meteo_cal_variable")
    largo = st.selectbox("Largo del hueco (h)", largos, key="meteo_cal_largo")
    vista = tabla[tabla["largo"] == largo]
    if variable != "Todas":
        vista = vista[vista["variable"] == variable]
    tabla_vista = vista[list(CALIDAD_LABELS)].rename(columns=CALIDAD_LABELS)
    st.dataframe(tabla_vista, hide_index=True, use_container_width=True)

    st.subheader("Ajustes de la vecina")
    if ajustes is None or ajustes.empty:
        st.info("Sin ajustes de vecina.")
        return
    ajustes_vista = ajustes[list(AJUSTES_LABELS)].rename(columns=AJUSTES_LABELS)
    st.dataframe(ajustes_vista, hide_index=True, use_container_width=True)


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Qué series de meteo SINCA sirven para el estado del DMDc? "
        "Rango completo, resolución horaria."
    )

    sinca = load_sinca(RANGO)
    if sinca.empty:
        st.info("Sin datos validados en `data/`. Correr `scripts/pull_data.py`.")
        return

    span = _span(sinca)

    st.subheader("Completitud mensual")
    _completitud(sinca, span)

    st.subheader("Huecos de más de 4 h")
    _huecos(sinca, span)

    _estado(load_meteo_zona())
    _calidad()
