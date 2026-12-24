"""Página Reconstrucción de AE: real contra reconstruido en valid y test (design 7).

Solo grafica: la selección de corte, ensamble y combo sale de `dashboard/calc/ae.py`;
el valor real, de `validated/` (`data.load_meteo_zona`).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ... import data, filters
from ...calc import ae as calc_ae
from ...calc import campaigns as calc_campaigns
from ....train import config

TITLE = "Reconstrucción"
RANGO = "completo"

REAL_COLOR = "#a855f7"

SERIE_LABEL = {
    serie: f"{estacion} {filters.POLLUTANT_LABELS.get(pollutant, pollutant)}"
    for serie, (estacion, pollutant) in config.SERIES.items()
}


def _grafico(
    recs: dict[str, pd.DataFrame],
    reales: pd.DataFrame,
    serie: str,
    etiquetas: dict[str, str],
) -> None:
    primero = next(iter(recs.values()))
    real = reales[serie].reindex(primero.index)
    fig = go.Figure()
    fig.add_scatter(
        x=real.index,
        y=real,
        mode="lines",
        name="real",
        line=dict(color=REAL_COLOR, width=2),
    )
    for nombre, rec in recs.items():
        fig.add_scattergl(
            x=rec.index,
            y=rec[serie],
            mode="lines",
            name=etiquetas[nombre],
            opacity=0.85,
        )
    fig.update_layout(
        height=420,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Fecha",
        yaxis_title="Concentración (µg/m³)",
        legend_title_text="Campaña",
    )
    fig.update_xaxes(rangeslider_visible=True)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Línea violeta: valor real observado en `validated/`. Las demás, la "
        "reconstrucción del tramo elegido. Desliza la barra para acercar."
    )


def _mensual(recs: dict[str, pd.DataFrame], reales: pd.DataFrame) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for nombre, rec in recs.items():
        out = calc_ae.mensual(rec, reales.reindex(rec.index))
        if not out.empty:
            frames.append(out.assign(campana=nombre))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _tabla_mensual(
    tabla: pd.DataFrame, metrica: str, etiquetas: dict[str, str]
) -> pd.DataFrame:
    block = tabla.assign(
        fila=tabla["campana"].map(etiquetas) + " · " + tabla["serie"].map(SERIE_LABEL)
    )
    display = block.pivot(index="fila", columns="mes", values=metrica).round(2)
    display.index.name = "Campaña · serie"
    display.columns.name = "Mes"
    return display


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Cómo reconstruye el modelo el tramo valid y test? Real contra "
        "reconstruido por serie, con corte final y ensamble por defecto, y el "
        "`rmse` y sesgo por mes."
    )

    seleccion = filters.ae_sidebar(multiple=True)
    if seleccion is None or not seleccion.campanas:
        st.info("Elige al menos una campaña AE en la barra lateral.")
        return

    etiquetas = {
        nombre: calc_campaigns.nombre_corto(nombre) for nombre in seleccion.campanas
    }
    carpetas: dict[str, tuple[Path, bool]] = {}
    tramos: set[str] = set()
    cortes: set[int] = set()
    for nombre in seleccion.campanas:
        folder = calc_campaigns.carpeta(data.data_dir(), nombre)
        if not calc_ae.hay_reconstruccion(folder):
            st.warning(f"{etiquetas[nombre]}: sin `zona/hp_reconstruccion.parquet`.")
            continue
        tramos_c, cortes_c = calc_ae.leer_opciones_reconstruccion(folder)
        tramos.update(tramos_c)
        cortes.update(cortes_c)
        carpetas[nombre] = (folder, nombre.endswith("@x5"))
    if not carpetas:
        return

    opciones_tramo = [tramo for tramo in calc_ae.TRAMOS if tramo in tramos] or list(
        calc_ae.TRAMOS
    )
    col1, col2, col3 = st.columns(3)
    tramo = col1.selectbox(
        "Tramo",
        opciones_tramo,
        index=opciones_tramo.index("test") if "test" in opciones_tramo else 0,
        key="ae_reconstruccion_tramo",
    )
    cortes_lista = sorted(cortes)
    if cortes_lista:
        corte = col2.selectbox(
            "Corte",
            cortes_lista,
            index=len(cortes_lista) - 1,
            key="ae_reconstruccion_corte",
        )
    else:
        corte = None
    serie = col3.selectbox(
        "Serie",
        list(SERIE_LABEL),
        format_func=lambda slug: SERIE_LABEL.get(slug, slug),
        key="ae_reconstruccion_serie",
    )

    recs: dict[str, pd.DataFrame] = {}
    for nombre, (folder, x5) in carpetas.items():
        raw = calc_ae.leer_reconstruccion(folder, tramo=tramo, serie=serie)
        if raw.empty:
            st.warning(
                f"{etiquetas[nombre]}: sin reconstrucción para el corte {corte}."
            )
            continue
        rec = calc_ae.preparar_reconstruccion(
            raw, tramo=tramo, corte=corte, x5=x5
        )
        if rec.empty:
            st.warning(
                f"{etiquetas[nombre]}: sin reconstrucción para el corte {corte}."
            )
            continue
        recs[nombre] = rec
    if not recs:
        return

    frame = data.load_meteo_zona()
    reales = frame.values.where(frame.observado)

    _grafico(recs, reales, serie, etiquetas)

    tabla = _mensual(recs, reales)
    if tabla.empty:
        st.info("Sin horas comunes entre la reconstrucción y `validated/`.")
        return
    st.subheader("RMSE por mes", divider=True)
    st.dataframe(_tabla_mensual(tabla, "rmse", etiquetas), use_container_width=True)
    st.subheader("Sesgo por mes", divider=True)
    st.dataframe(_tabla_mensual(tabla, "sesgo", etiquetas), use_container_width=True)
    st.caption(
        "Error = reconstruido − real, en µg/m³ y por mes local del tramo. Solo "
        "las horas con ambos valores."
    )
