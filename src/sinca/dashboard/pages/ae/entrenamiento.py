"""Página Entrenamiento de AE: curvas de `hp_curvas.json` (design 7).

Solo grafica: las pérdidas por época, la época 0 y `curva_pre` salen de
`dashboard/calc/ae.py`. En Koopman el combo va fijo según la entrada
(`@x5` → `x5_sigmoide`), sin selector.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from ... import data, filters
from ...calc import ae as calc_ae
from ...calc import campaigns as calc_campaigns

TITLE = "Entrenamiento"
RANGO = "completo"

METRICAS = calc_ae.METRICAS_CURVA
METRICAS_PANEL = ("rec", "pred", "lin")
METRICAS_LINEAL = ("num_lin", "den_lin")


def _opcion(clave: str, opciones: list):
    """Valor de un widget con memoria propia por selector."""
    if st.session_state.get(clave) not in opciones:
        st.session_state[clave] = opciones[0]
    return st.selectbox(clave.replace("ae_curvas_", "").capitalize(), opciones, key=clave)


def _opciones(valores) -> list:
    salida: list = []
    for valor in valores:
        if pd.isna(valor):
            continue
        if valor not in salida:
            salida.append(valor)
    return salida


def _filtros(doc: dict) -> tuple[str, object] | None:
    curvas = calc_ae.curvas_hp(doc)
    if curvas.empty:
        return None
    ventanas = _opciones(curvas["ventana"])
    semillas = _opciones(curvas["semilla"])
    ventana = _opcion("ae_curvas_ventana", ventanas)
    semilla = _opcion("ae_curvas_semilla", semillas)
    return ventana, semilla


def _figura(curvas: pd.DataFrame, pre: pd.DataFrame) -> go.Figure:
    hay_lineal = any(
        metrica in curvas.columns and curvas[metrica].notna().any()
        for metrica in METRICAS_LINEAL
    )
    filas = 2 if hay_lineal else 1
    fig = make_subplots(
        rows=filas,
        cols=1,
        shared_xaxes=True,
        subplot_titles=(
            ("rec · pred · lin", "num_lin · den_lin")
            if hay_lineal
            else ("rec · pred · lin",)
        ),
    )
    for metrica in METRICAS_PANEL:
        if metrica not in curvas.columns or curvas[metrica].isna().all():
            continue
        fig.add_scatter(
            x=curvas["epoca"],
            y=curvas[metrica],
            mode="lines+markers",
            name=metrica,
            row=1,
            col=1,
        )
    if pre is not None and not pre.empty and "epoca" in pre.columns:
        epoca = pd.to_numeric(pre["epoca"], errors="coerce")
        x_pre = epoca - (float(epoca.max()) + 1.0)
        fig.add_scatter(
            x=x_pre,
            y=pre["rec"],
            mode="lines",
            name="precalentado · rec",
            line=dict(dash="dash"),
            row=1,
            col=1,
        )
    if hay_lineal:
        for metrica in METRICAS_LINEAL:
            if metrica not in curvas.columns or curvas[metrica].isna().all():
                continue
            fig.add_scatter(
                x=curvas["epoca"],
                y=curvas[metrica],
                mode="lines+markers",
                name=metrica,
                row=2,
                col=1,
            )
    fig.update_layout(
        height=560 if hay_lineal else 380,
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.06),
    )
    fig.update_xaxes(title_text="Época", row=filas, col=1)
    return fig


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Cómo aprende el modelo? Pérdidas por época de `hp_curvas.json` por "
        "ventana y semilla (en Koopman, combo fijo según la entrada: "
        "`x1_sigmoide` o `x5_sigmoide`), con la época 0 y `curva_pre` cuando "
        "existen. Arriba: `rec`, `pred` y `lin`; abajo: `num_lin` y `den_lin`; "
        "`curva_pre` en épocas previas −30..−1. Rango completo."
    )

    seleccion = filters.ae_sidebar()
    if seleccion is None or not seleccion.campanas:
        return
    nombre = seleccion.campanas[0]
    folder = calc_campaigns.carpeta(data.data_dir(), nombre)
    etiqueta = calc_campaigns.nombre_corto(nombre)
    st.caption(f"Modelo: {etiqueta}")

    doc = calc_ae.leer_hp_curvas(folder)
    curvas = calc_ae.curvas_hp(doc)
    if curvas.empty:
        st.info("`hp_curvas.json` no trae curvas.")
        return

    filtros = _filtros(doc)
    if filtros is None:
        return
    ventana, semilla = filtros
    x5 = nombre.endswith("@x5")
    sel = curvas[
        (curvas["ventana"].astype(str) == str(ventana))
        & (curvas["semilla"].astype(str) == str(semilla))
    ]
    sel = calc_ae.filtrar_combo(sel, x5)

    pre = calc_ae.curva_pre_hp(doc)
    if not pre.empty:
        pre = pre[
            (pre["ventana"].astype(str) == str(ventana))
            & (pre["semilla"].astype(str) == str(semilla))
        ]
        pre = calc_ae.filtrar_combo(pre, x5)

    if sel.empty:
        st.info("Sin curvas para los filtros elegidos.")
        return
    combos = _opciones(sel["combo"]) if "combo" in sel.columns else []
    if combos:
        st.caption(f"Combo: {combos[0]}")
    st.plotly_chart(_figura(sel, pre), use_container_width=True)
    if "pred" in sel.columns and sel["pred"].isna().all():
        st.caption("`pred` queda vacío con β = 0; `rec` se ve completa.")
    if (sel["epoca"] == 0).any():
        st.caption("Incluye la época 0 (pasada sin paso del optimizador).")
