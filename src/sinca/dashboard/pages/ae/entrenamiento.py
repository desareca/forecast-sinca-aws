"""Página Entrenamiento de AE: curvas de `hp_curvas.json` (design 7).

Solo grafica: las pérdidas por época, la época 0 y `curva_pre` salen de
`dashboard/calc/ae.py`.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ... import data, filters
from ...calc import ae as calc_ae
from ...calc import campaigns as calc_campaigns

TITLE = "Entrenamiento"
RANGO = "completo"

METRICAS = calc_ae.METRICAS_CURVA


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


def _filtros(doc: dict) -> tuple[str, object, str | None] | None:
    curvas = calc_ae.curvas_hp(doc)
    if curvas.empty:
        return None
    ventanas = _opciones(curvas["ventana"])
    semillas = _opciones(curvas["semilla"])
    combos = _opciones(curvas["combo"])
    ventana = _opcion("ae_curvas_ventana", ventanas)
    semilla = _opcion("ae_curvas_semilla", semillas)
    combo = None
    if len(combos) > 1:
        combo = _opcion("ae_curvas_combo", combos)
    elif combos:
        combo = combos[0]
    return ventana, semilla, combo


def _figura(curvas: pd.DataFrame, pre: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for metrica in METRICAS:
        if metrica not in curvas.columns or curvas[metrica].isna().all():
            continue
        fig.add_scatter(
            x=curvas["epoca"],
            y=curvas[metrica],
            mode="lines+markers",
            name=metrica,
        )
    if pre is not None and not pre.empty:
        fig.add_scatter(
            x=pre["epoca"],
            y=pre["rec"],
            mode="lines",
            name="precalentado · rec",
            line=dict(dash="dash"),
        )
    fig.update_layout(
        height=420,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Época",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Cómo aprende el modelo? Pérdidas por época de `hp_curvas.json` por "
        "ventana y semilla (y combo en Koopman), con la época 0 y `curva_pre` "
        "cuando existen. Rango completo."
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
    ventana, semilla, combo = filtros
    sel = curvas[
        (curvas["ventana"].astype(str) == str(ventana))
        & (curvas["semilla"].astype(str) == str(semilla))
    ]
    if combo is not None:
        sel = sel[sel["combo"].astype(str) == str(combo)]
    else:
        sel = sel[sel["combo"].isna()]

    pre = calc_ae.curva_pre_hp(doc)
    if not pre.empty:
        pre = pre[
            (pre["ventana"].astype(str) == str(ventana))
            & (pre["semilla"].astype(str) == str(semilla))
        ]
        if combo is not None:
            pre = pre[pre["combo"].astype(str) == str(combo)]
        else:
            pre = pre[pre["combo"].isna()]

    if sel.empty:
        st.info("Sin curvas para los filtros elegidos.")
        return
    st.plotly_chart(_figura(sel, pre), use_container_width=True)
    if "pred" in sel.columns and sel["pred"].isna().all():
        st.caption("`pred` queda vacío con β = 0; `rec` se ve completa.")
    if (sel["epoca"] == 0).any():
        st.caption("Incluye la época 0 (pasada sin paso del optimizador).")
