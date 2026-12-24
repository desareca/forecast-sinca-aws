"""Página Reconstrucción de AE: real contra reconstruido en valid y test (design 7).

Solo grafica: la selección de corte, ensamble y combo sale de `dashboard/calc/ae.py`;
el valor real, de `validated/` (`data.load_meteo_zona`).
"""
from __future__ import annotations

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


def _cortes(raws: dict[str, tuple[pd.DataFrame, bool]]) -> list[int]:
    valores: set[int] = set()
    for raw, _ in raws.values():
        if "corte" in raw.columns:
            for valor in pd.to_numeric(raw["corte"], errors="coerce").dropna():
                valores.add(int(valor))
    return sorted(valores)


def _tramos(raws: dict[str, tuple[pd.DataFrame, bool]]) -> list[str]:
    presentes = {
        str(valor)
        for raw, _ in raws.values()
        if "tramo" in raw.columns
        for valor in raw["tramo"].dropna()
    }
    return [tramo for tramo in calc_ae.TRAMOS if tramo in presentes] or list(
        calc_ae.TRAMOS
    )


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
    raws: dict[str, tuple[pd.DataFrame, bool]] = {}
    for nombre in seleccion.campanas:
        folder = calc_campaigns.carpeta(data.data_dir(), nombre)
        raw = calc_ae.leer_reconstruccion(folder)
        if raw.empty:
            st.warning(f"{etiquetas[nombre]}: sin `zona/hp_reconstruccion.parquet`.")
            continue
        x5 = nombre.endswith("@x5")
        raws[nombre] = (raw, x5)
    if not raws:
        return

    col1, col2 = st.columns(2)
    tramos = _tramos(raws)
    tramo = col1.selectbox(
        "Tramo",
        tramos,
        index=tramos.index("test") if "test" in tramos else 0,
        key="ae_reconstruccion_tramo",
    )
    cortes = _cortes(raws)
    if cortes:
        corte = col2.selectbox(
            "Corte",
            cortes,
            index=len(cortes) - 1,
            key="ae_reconstruccion_corte",
        )
    else:
        corte = None

    recs: dict[str, pd.DataFrame] = {}
    for nombre, (raw, x5) in raws.items():
        rec = calc_ae.preparar_reconstruccion(
            raw, tramo=tramo, corte=corte, x5=x5
        )
        if rec.empty:
            st.warning(f"{etiquetas[nombre]}: sin reconstrucción para el corte {corte}.")
            continue
        recs[nombre] = rec
    if not recs:
        return

    frame = data.load_meteo_zona()
    reales = frame.values.where(frame.observado)

    serie = st.selectbox(
        "Serie",
        list(SERIE_LABEL),
        format_func=lambda slug: SERIE_LABEL.get(slug, slug),
        key="ae_reconstruccion_serie",
    )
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
