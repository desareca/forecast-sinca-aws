"""Página Energía y método de DMD: energía del modo, condición y reparto.

Solo grafica: los cálculos están en `dashboard/calc/modes.py`.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ... import filters, models
from ...calc import campaigns as calc_campaigns
from ...calc import cobertura as calc_cobertura
from ...calc import modes, precalc
from ...data import data_dir

TITLE = "Energía y método"
RANGO = "completo"
AVISO_SEMILLA = (
    "Solo semilla 0; en Dinámica no se promedian semillas (el orden de modos "
    "con |λ| parecidos y la fase/escala de los vectores propios lo hacen "
    "poco fiable)."
)
AVISO_AE = (
    "AE: energía en el latente, sin Φ por serie (no tiene V_r); no comparable "
    "con DMD en µg/m³."
)

COLORES = {
    modes.DIARIO: "#1f77b4",
    modes.SEMIDIARIO: "#ff7f0e",
    modes.LENTO: "#2ca02c",
    modes.OTRAS: "#9467bd",
}


def _eje_ventanas(fig: go.Figure, nombres: list[str]) -> None:
    x = list(range(len(nombres)))
    fig.update_layout(
        height=400,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(
            title="Ventana",
            tickmode="array",
            tickvals=x[::3],
            ticktext=nombres[::3],
            tickangle=-45,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )


def _gec_resto(tabla: pd.DataFrame) -> None:
    fig = go.Figure()
    nombres = list(tabla["ventana"])
    for columna, nombre, color in (
        ("gec", "GEC", "#d62728"),
        ("resto", "resto", "#7f7f7f"),
    ):
        fig.add_bar(
            x=list(range(len(nombres))),
            y=tabla[columna].to_numpy(),
            name=nombre,
            marker_color=color,
            customdata=nombres,
            hovertemplate="%{customdata}<br>%{y:.3f}<extra>" + nombre + "</extra>",
        )
    fig.update_layout(barmode="stack", yaxis_title="Energía media |b|²")
    _eje_ventanas(fig, nombres)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Energía media de la amplitud del modo elegido en la ventana GEC y fuera "
        "de ella. Barras apiladas por ventana."
    )


def _condicion(condicion: dict[str, float], nombres: list[str]) -> None:
    valores = [condicion.get(nombre) for nombre in nombres]
    fig = go.Figure()
    fig.add_scatter(
        x=list(range(len(nombres))),
        y=valores,
        mode="lines+markers",
        name="condición de W",
        customdata=nombres,
        hovertemplate="%{customdata}<br>%{y:.3g}<extra></extra>",
    )
    fig.update_layout(
        yaxis=dict(
            title="Número de condición",
            type="log",
            tickformat="~s",
            hoverformat=",.0f",
        ),
    )
    _eje_ventanas(fig, nombres)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Condición de la matriz de modos `W`, leída del precálculo "
        "(`condicion.json`). Escala logarítmica; valores altos indican modos "
        "casi degenerados."
    )


def _reparto(tabla: pd.DataFrame) -> None:
    fig = go.Figure()
    nombres = list(dict.fromkeys(tabla["ventana"]))
    for banda in modes.BANDAS:
        de_banda = tabla[tabla["banda"] == banda].set_index("ventana")
        fig.add_bar(
            x=list(range(len(nombres))),
            y=[float(de_banda["pct"].get(nombre, 0.0)) for nombre in nombres],
            name=banda,
            marker_color=COLORES.get(banda, "#7f7f7f"),
            customdata=nombres,
            hovertemplate="%{customdata}<br>%{y:.1f} %<extra>" + banda + "</extra>",
        )
    fig.update_layout(barmode="stack", yaxis_title="% de la energía de la ventana")
    _eje_ventanas(fig, nombres)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Reparto relativo de la energía entre bandas (solo Im ≥ 0). Cada ventana "
        "suma 100 %."
    )


def _empuje_calendario(tabla: pd.DataFrame) -> None:
    nombres = list(tabla["ventana"])
    x = list(range(len(nombres)))
    fig = go.Figure()
    fig.add_scatter(
        x=x,
        y=tabla["p95"].to_numpy(),
        mode="lines",
        line=dict(width=0),
        hoverinfo="skip",
        showlegend=False,
    )
    fig.add_scatter(
        x=x,
        y=tabla["p05"].to_numpy(),
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        fillcolor="rgba(31,119,180,0.18)",
        name="p5–p95",
        hoverinfo="skip",
    )
    fig.add_scatter(
        x=x,
        y=tabla["mediana"].to_numpy(),
        mode="lines+markers",
        name="mediana",
        customdata=list(zip(nombres, tabla["horas"])),
        hovertemplate="%{customdata[0]}<br>%{y:.2f} · %{customdata[1]} h usables<extra></extra>",
    )
    fig.update_layout(yaxis_title="‖B̃·c‖ / ‖Ã·x̃‖")
    _eje_ventanas(fig, nombres)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Mediana y banda p5–p95 de la razón por ventana, sobre las horas usables "
        "del tramo valid (el test en la 37ª). El calendario es relativo a `c` = 0, "
        "la media del train; valores altos indican que manda el control."
    )


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Dónde vive la energía del modo y qué tan frágil es el ajuste? Energía "
        "GEC/resto, condición de la matriz de modos y reparto por banda."
    )
    filters.aviso_koopman_sin_peso()

    seleccion = filters.dmd_sidebar(seccion=calc_cobertura.ENERGIA)
    if seleccion is None:
        return
    filters.aviso_log_dmd(seleccion.campana)

    carpeta = calc_campaigns.carpeta(data_dir(), seleccion.campana)
    es_redes = models.es_redes(seleccion.campana)
    es_ae = es_redes and calc_campaigns.modelo(carpeta) == "ae_dmd"
    if es_redes:
        st.caption(AVISO_SEMILLA)
    if es_ae:
        st.caption(AVISO_AE)

    info = calc_campaigns.zona_info(carpeta)
    archivos = (
        precalc.ENERGIA_FILE,
        precalc.REPARTO_FILE,
        precalc.CONDICION_FILE,
    )
    if "calendario" in info.entradas and not es_redes:
        archivos += (precalc.EMPUJE_FILE,)
    if not models.avisar_precalc(seleccion.campana, archivos):
        return

    st.subheader("Energía del modo elegido")
    energia = models.load_energia(seleccion.campana)
    filtro = (energia["banda"] == seleccion.banda) & (
        energia["modo"].astype(int) == int(seleccion.modo)
    )
    tabla = energia[filtro][list(modes.ENERGIA_COLUMNS)].reset_index(drop=True)
    if tabla.empty:
        st.info("Sin energía del modo elegido en las ventanas de la campaña.")
    else:
        _gec_resto(tabla)

    st.subheader("Condición de la matriz de modos")
    condicion = models.load_condicion(seleccion.campana)
    orden = pd.DataFrame({"ventana": list(condicion)})
    nombres = [
        ventana for ventana in modes.ventanas(orden) if ventana in condicion
    ]
    if not nombres:
        st.info("Sin condición del precálculo para las ventanas de la campaña.")
    else:
        _condicion(condicion, nombres)

    st.subheader("Reparto por banda")
    reparto = models.load_reparto(seleccion.campana)
    if reparto.empty or not reparto["pct"].abs().sum():
        st.info("Sin energía por banda en las ventanas de la campaña.")
    else:
        _reparto(reparto)

    if es_redes:
        return
    st.subheader("Empuje del calendario")
    if "calendario" not in info.entradas:
        st.info("Sin calendario en la campaña: no hay empuje que medir.")
        return
    empuje = models.load_empuje(seleccion.campana)
    if empuje.empty:
        st.info("Sin empuje del calendario en el precálculo.")
    else:
        _empuje_calendario(empuje)
