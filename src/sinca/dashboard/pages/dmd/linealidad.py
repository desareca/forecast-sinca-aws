"""Página Linealidad: ρ(k) de Koopman HP, AE y DMD/DMDc, y brecha train/test.

Solo grafica: los cálculos están en `dashboard/calc/linealidad.py`.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ... import filters, models
from ...calc import linealidad as calc_linealidad

TITLE = "Linealidad"
RANGO = "completo"

COLORES = {
    "aprendida": "#1f77b4",
    "ridge": "#ff7f0e",
    "pre": "#7f7f7f",
}


def figura_rho(datos: pd.DataFrame, columna: str = "variante") -> go.Figure:
    """ρ(k) contra k, una curva por variante o versión."""
    fig = go.Figure()
    con_den = "den_lin" in datos.columns
    for variante in list(dict.fromkeys(datos[columna].astype(str))):
        parte = datos[datos[columna].astype(str) == variante]
        if con_den:
            plantilla = (
                "k %{x}<br>ρ %{y:.3f}<br>"
                "den_lin %{customdata:.3g}<extra>" + variante + "</extra>"
            )
        else:
            plantilla = (
                "k %{x}<br>ρ %{y:.3f}<br>"
                "num %{customdata:.3g}<extra>" + variante + "</extra>"
            )
        fig.add_scatter(
            x=parte["k"],
            y=parte["rho"],
            mode="lines+markers",
            name=variante,
            line=dict(color=COLORES.get(variante)),
            customdata=parte["den_lin"] if con_den else parte["num"],
            hovertemplate=plantilla,
        )
    fig.update_layout(
        height=420,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="k (horas)",
        yaxis_title="ρ(k)",
        legend_title_text="Versión" if columna == "version" else "Variante",
    )
    return fig


def figura_referencia(datos: pd.DataFrame) -> go.Figure:
    """`Σ quieto / Σ den_lin` por k como referencia (no decide)."""
    fig = go.Figure()
    for variante in list(dict.fromkeys(datos["variante"].astype(str))):
        parte = datos[datos["variante"].astype(str) == variante]
        fig.add_scatter(
            x=parte["k"],
            y=parte["referencia"],
            mode="lines+markers",
            name=variante,
            line=dict(color=COLORES.get(variante)),
            hovertemplate=(
                "k %{x}<br>quieto / den_lin %{y:.3f}<extra>"
                + variante
                + "</extra>"
            ),
        )
    fig.update_layout(
        height=320,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="k (horas)",
        yaxis_title="quieto / den_lin (referencia)",
        legend_title_text="Variante",
    )
    return fig


def figura_brecha(tabla: pd.DataFrame) -> go.Figure:
    """Brecha `rmse_eval / rmse_train` por ventana y tramo."""
    fig = go.Figure()
    claves = ["tramo"]
    for columna in ("semilla", "combo"):
        if columna in tabla.columns and tabla[columna].nunique(dropna=True) > 1:
            claves.append(columna)
    for clave, grupo in tabla.groupby(claves, dropna=False, sort=False):
        valores = clave if isinstance(clave, tuple) else (clave,)
        nombre = " · ".join(str(valor) for valor in valores)
        fig.add_scatter(
            x=grupo["ventana"].astype(str),
            y=grupo["gap"],
            mode="lines+markers",
            name=nombre,
            customdata=list(zip(grupo["rmse_train"], grupo["rmse_eval"])),
            hovertemplate=(
                "%{x}<br>gap %{y:.2f}<br>"
                "train %{customdata[0]:.2f} · eval %{customdata[1]:.2f}"
                "<extra>" + nombre + "</extra>"
            ),
        )
    fig.update_layout(
        height=400,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Ventana",
        yaxis_title="rmse_eval / rmse_train",
        legend_title_text="Tramo",
    )
    return fig


def render() -> None:
    st.title(TITLE)
    st.caption(
        "Linealidad: ρ(k) = √(Σ num_lin / Σ quieto) sumando ventanas, por "
        "tramo, zona y variante; la referencia es Σ quieto / Σ den_lin y no "
        "decide. En DMD/DMDc, ρ = √(Σ num / Σ quieto) por versión desde "
        "`rho-dmd-offline.parquet`. Abajo, la brecha train/test "
        "`rmse_eval / rmse_train` desde `hp_corte.parquet` donde exista."
    )

    seleccion = filters.linealidad_sidebar()
    if seleccion is None:
        return
    filters.aviso_log_dmd(seleccion.campana)
    if seleccion.dmd:
        frame = models.load_rho_dmd(seleccion.campana)
        columna = "version"
    else:
        frame = models.load_hp_linealidad(seleccion.campana)
        columna = "variante"
        if not calc_linealidad.tiene_pre(frame):
            st.caption(calc_linealidad.NOTA_PRE)

    st.subheader("Linealidad ρ(k)")
    if not seleccion.variantes:
        st.info(
            "Elige al menos una versión en la barra lateral."
            if seleccion.dmd
            else "Elige al menos una variante en la barra lateral."
        )
    else:
        if seleccion.dmd:
            datos = calc_linealidad.rho_dmd(
                frame,
                tramo=seleccion.tramo,
                zona=seleccion.zona,
                versiones=seleccion.variantes,
            )
        else:
            datos = calc_linealidad.rho(
                frame,
                tramo=seleccion.tramo,
                zona=seleccion.zona,
                variantes=seleccion.variantes,
                semilla=seleccion.semilla,
                corte=seleccion.corte,
            )
        if datos.empty:
            st.info("Sin filas de linealidad para la selección.")
        else:
            st.plotly_chart(
                figura_rho(datos, columna), use_container_width=True
            )
            if "referencia" in datos.columns:
                st.plotly_chart(
                    figura_referencia(datos), use_container_width=True
                )

    st.subheader("Brecha train/test")
    if not models.hay_hp_corte(seleccion.campana):
        st.info("Esta campaña no tiene `hp_corte.parquet`: brecha no aplicable.")
        return
    corte = models.load_hp_corte(seleccion.campana)
    tabla = calc_linealidad.brecha(
        corte, semilla=seleccion.semilla, corte=seleccion.corte
    )
    if tabla.empty:
        st.info("Sin filas de `hp_corte.parquet` para la selección.")
        return
    st.plotly_chart(figura_brecha(tabla), use_container_width=True)
    st.dataframe(tabla, use_container_width=True)
    st.caption(
        "gap = rmse_eval / rmse_train. La tabla muestra `rmse_train` contra "
        "`rmse_eval` por ventana, tramo y corte."
    )
