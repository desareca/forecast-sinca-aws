"""Página Linealidad: ρ(k) de Koopman HP, AE y DMD/DMDc, y brecha train/test.

Solo grafica: los cálculos están en `dashboard/calc/linealidad.py`.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ... import filters, models
from ...calc import campaigns as calc_campaigns
from ...calc import linealidad as calc_linealidad

TITLE = "Linealidad"
RANGO = "completo"

# Paleta cualitativa: un color por modelo y variante/versión.
COLORES: tuple[str, ...] = tuple(px.colors.qualitative.Alphabet)


def _color(posicion: int) -> str:
    return COLORES[posicion % len(COLORES)]


def _etiquetas_traza(datos: pd.DataFrame, columna: str) -> pd.Series:
    """Nombre de cada curva: `modelo · variante` si hay columna `modelo`."""
    base = datos[columna].astype(str)
    if "modelo" not in datos.columns:
        return base
    return datos["modelo"].astype(str) + " · " + base


def figura_rho(datos: pd.DataFrame, columna: str = "variante") -> go.Figure:
    """ρ(k) contra k, una curva por modelo y variante/versión."""
    fig = go.Figure()
    etiquetas = _etiquetas_traza(datos, columna)
    nombres = list(dict.fromkeys(etiquetas))
    colores = {nombre: _color(pos) for pos, nombre in enumerate(nombres)}
    for nombre in nombres:
        parte = datos[etiquetas == nombre]
        color = colores[nombre]
        con_den = "den_lin" in datos.columns and bool(
            parte["den_lin"].notna().any()
        )
        if con_den:
            detalle = parte["den_lin"]
            plantilla = (
                "k %{x}<br>ρ %{y:.3f}<br>"
                "den_lin %{customdata:.3g}<extra>" + nombre + "</extra>"
            )
        else:
            campo = "num" if "num" in datos.columns else "num_lin"
            detalle = parte[campo] if campo in datos.columns else None
            plantilla = (
                "k %{x}<br>ρ %{y:.3f}<br>"
                "num %{customdata:.3g}<extra>" + nombre + "</extra>"
            )
        fig.add_scatter(
            x=parte["k"],
            y=parte["rho"],
            mode="lines+markers",
            name=nombre,
            line=dict(color=color),
            marker=dict(color=color),
            customdata=detalle,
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
    etiquetas = _etiquetas_traza(datos, "variante")
    modelos: list[str] = []
    for nombre in list(dict.fromkeys(etiquetas)):
        parte = datos[etiquetas == nombre]
        modelo = (
            str(parte["modelo"].astype(str).iloc[0])
            if "modelo" in datos.columns
            else str(nombre)
        )
        if modelo not in modelos:
            modelos.append(modelo)
        color = _color(modelos.index(modelo))
        fig.add_scatter(
            x=parte["k"],
            y=parte["referencia"],
            mode="lines+markers",
            name=nombre,
            line=dict(color=color),
            marker=dict(color=color),
            hovertemplate=(
                "k %{x}<br>quieto / den_lin %{y:.3f}<extra>"
                + nombre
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
    for campana in seleccion.campanas:
        filters.aviso_log_dmd(campana)
    if not seleccion.campanas:
        st.info("Elige al menos un modelo en la barra lateral.")
        return
    hp_camps = [
        campana
        for campana in seleccion.campanas
        if models.hay_hp_linealidad(campana)
    ]
    dmd_camps = [
        campana for campana in seleccion.campanas if campana not in hp_camps
    ]
    if any(
        not calc_linealidad.tiene_pre(models.load_hp_linealidad(campana))
        for campana in hp_camps
    ):
        st.caption(calc_linealidad.NOTA_PRE)

    st.subheader("Linealidad ρ(k)")
    if (hp_camps and not seleccion.variantes) or (
        dmd_camps and not seleccion.versiones
    ):
        st.info(
            "Elige al menos una versión en la barra lateral."
            if dmd_camps and not seleccion.versiones
            else "Elige al menos una variante en la barra lateral."
        )
    else:
        datos_hp: list[pd.DataFrame] = []
        datos_dmd: list[pd.DataFrame] = []
        for campana in seleccion.campanas:
            etiqueta = calc_campaigns.nombre_corto(campana)
            if campana in hp_camps:
                datos = calc_linealidad.rho(
                    models.load_hp_linealidad(campana),
                    tramo=seleccion.tramo,
                    zona=seleccion.zona,
                    variantes=seleccion.variantes,
                    semilla=seleccion.semilla,
                    corte=seleccion.corte,
                )
                if not datos.empty:
                    datos_hp.append(datos.assign(modelo=etiqueta))
            else:
                datos = calc_linealidad.rho_dmd(
                    models.load_rho_dmd(campana),
                    tramo=seleccion.tramo,
                    zona=seleccion.zona,
                    versiones=seleccion.versiones,
                )
                if not datos.empty:
                    datos_dmd.append(datos.assign(modelo=etiqueta))
        if not datos_hp and not datos_dmd:
            st.info("Sin filas de linealidad para la selección.")
        else:
            if datos_hp:
                juntos_hp = pd.concat(datos_hp, ignore_index=True)
            if datos_dmd:
                juntos_dmd = pd.concat(datos_dmd, ignore_index=True).rename(
                    columns={"version": "variante"}
                )
            partes = [
                frame
                for frame in (
                    juntos_hp if datos_hp else None,
                    juntos_dmd if datos_dmd else None,
                )
                if frame is not None
            ]
            st.plotly_chart(
                figura_rho(pd.concat(partes, ignore_index=True), "variante"),
                use_container_width=True,
            )
            if datos_hp:
                st.plotly_chart(
                    figura_referencia(juntos_hp), use_container_width=True
                )

    st.subheader("Brecha train/test")
    con_corte = [
        campana
        for campana in seleccion.campanas
        if models.hay_hp_corte(campana)
    ]
    if not con_corte:
        st.info("Esta campaña no tiene `hp_corte.parquet`: brecha no aplicable.")
        return
    campana_brecha = con_corte[0]
    if len(seleccion.campanas) > 1:
        st.caption(f"Modelo: {calc_campaigns.nombre_corto(campana_brecha)}")
    corte = models.load_hp_corte(campana_brecha)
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
