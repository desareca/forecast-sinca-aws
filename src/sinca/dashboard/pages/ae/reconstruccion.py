"""Página Reconstrucción de AE: real contra reconstruido del test (design 9).

Solo grafica: el índice y el error mensual salen de `dashboard/calc/ae.py`; el
valor real, de `validated/` (`data.load_meteo_zona`).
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
        "reconstrucción del test de cada campaña. Desliza la barra para acercar."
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
        "¿Cómo reconstruye el AE el tramo test? Real contra reconstruido por serie, "
        "con `rmse` y sesgo por mes. Solo test: " + calc_ae.VALID_NO_GUARDADA + "."
    )

    seleccion = filters.ae_sidebar(multiple=True)
    if seleccion is None or not seleccion.campanas:
        st.info("Elige al menos una campaña AE en la barra lateral.")
        return

    etiquetas = {
        nombre: calc_campaigns.nombre_corto(nombre) for nombre in seleccion.campanas
    }
    recs: dict[str, pd.DataFrame] = {}
    logs: list[str] = []
    for nombre in seleccion.campanas:
        folder = calc_campaigns.carpeta(data.data_dir(), nombre)
        try:
            rec = calc_ae.reconstruccion(folder)
        except calc_ae.IndiceNoCalza as exc:
            st.error(f"{etiquetas[nombre]}: {exc}")
            continue
        if rec.empty:
            st.warning(f"{etiquetas[nombre]}: sin `zona/reconstruccion.parquet`.")
            continue
        recs[nombre] = rec
        if calc_campaigns.es_log(folder):
            logs.append(etiquetas[nombre])
    if not recs:
        return

    st.warning(calc_ae.VALID_NO_GUARDADA + ". Solo se muestra el test.")
    if logs:
        st.info(
            "Campañas log1p ("
            + ", ".join(logs)
            + "): la reconstrucción ya está en µg/m³ (`expm1`); el `rmse_rec` de "
            "Configs está en z-log y no se compara con el de su homóloga."
        )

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
        "Error = reconstruido − real, en µg/m³ y por mes local del test. Solo las "
        "horas con ambos valores."
    )
