"""Página Episodios (rango eda): ICAP_zona por día (design 6-7).

KPIs de días de episodio, días por año y tramo, origen del máximo de la zona,
calendario semanal y peores días. Resolución diaria. Solo grafica: los cálculos
están en `dashboard/calc/episodes.py`.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ... import filters
from ...calc import episodes as calc
from ...data import load_features, load_sinca

TITLE = "Episodios"
RANGO = "eda"


def _en_rango(df: pd.DataFrame, rango_fechas) -> pd.DataFrame:
    if df is None or df.empty or rango_fechas is None:
        return df
    start, end = rango_fechas
    stamps = pd.to_datetime(df["timestamp"])
    return df[(stamps >= start) & (stamps < end)]


def _kpis(zone: pd.DataFrame, features: pd.DataFrame) -> None:
    episodios = calc.episode_days(zone)
    por_anio = pd.to_datetime(episodios["fecha"]).dt.year.value_counts().sort_index()
    anios = sorted(por_anio.index)
    columns = st.columns(len(anios) + 2)

    columns[0].metric("Días > 100", int(len(episodios)))
    for index, anio in enumerate(anios, start=1):
        columns[index].metric(str(anio), int(por_anio.loc[anio]))
    columns[-1].metric(
        "% horas con w > 1",
        f"{calc.mean_weight_fraction(features):.1%}",
        help="Filas con target sobre el umbral (MP10 150, MP2.5 50), media de las series.",
    )


def _por_anio_y_tramo(zone: pd.DataFrame) -> None:
    counts = calc.episode_counts(zone)
    if counts.empty:
        return
    fig = px.bar(
        counts,
        x="anio",
        y="dias",
        color="tramo",
        barmode="group",
        labels={"anio": "Año", "dias": "Días", "tramo": "ICAP_zona >"},
    )
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)


def _origen(zone: pd.DataFrame) -> None:
    origen = calc.origin_counts(zone)
    if origen.empty:
        return
    fig = px.bar(
        origen,
        x="serie",
        y="dias",
        labels={"serie": "Serie", "dias": "Días como máximo"},
    )
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)


def _origen_por_tramo(zone: pd.DataFrame) -> None:
    counts = calc.episode_origin_counts(zone)
    if counts.empty:
        return
    labels = {
        str(row.serie): f"{row.estacion} "
        f"{filters.POLLUTANT_LABELS.get(row.pollutant, row.pollutant)}"
        for row in zone[["serie", "estacion", "pollutant"]]
        .drop_duplicates("serie")
        .itertuples()
    }
    counts["origen"] = counts["serie"].map(labels).fillna(counts["serie"])
    fig = px.bar(
        counts,
        x="anio",
        y="dias",
        color="origen",
        facet_col="tramo",
        facet_col_wrap=2,
        barmode="stack",
        labels={"anio": "Año", "dias": "Días", "origen": "Origen del máximo"},
    )
    fig.for_each_annotation(lambda annotation: annotation.update(text=annotation.text.replace("tramo=", "> ")))
    fig.update_layout(height=500, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Cada barra suma los días sobre ese tramo, apilados por la serie que produjo "
        "el máximo de la zona."
    )


def _calendario(zone: pd.DataFrame) -> None:
    calendario = calc.weekly_calendar(zone)
    if calendario.empty:
        return
    fig = px.density_heatmap(
        calendario,
        x="semana",
        y="dia_semana",
        z="episodio",
        facet_col="anio",
        facet_col_wrap=3,
        histfunc="sum",
        color_continuous_scale="Reds",
        labels={"semana": "Semana", "dia_semana": "Día", "anio": "Año"},
    )
    fig.update_yaxes(categoryorder="array", categoryarray=list(calc.DOW_LABELS))
    fig.update_layout(height=420, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Cada celda es un día; en rojo los días de episodio (ICAP_zona > 100).")


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Cuántos días con ICAP_zona > 100 hay por año y quién los produce? "
        "Rango eda, resolución diaria."
    )

    sinca = load_sinca(RANGO)
    if sinca.empty:
        st.info("Sin datos validados en `data/`. Correr `scripts/pull_data.py`.")
        return

    rango_fechas = filters.date_range(sinca["timestamp"])
    sinca = _en_rango(sinca, rango_fechas)
    features = _en_rango(load_features(RANGO), rango_fechas)

    daily = calc.daily_icap(sinca)
    zone = calc.zone_icap(daily)
    if zone.empty:
        st.info("Sin días con 18 horas válidas para calcular el ICAP.")
        return

    st.subheader("Resumen")
    _kpis(zone, features)

    st.subheader("Días de episodio por año y tramo")
    _por_anio_y_tramo(zone)

    st.subheader("Origen del máximo de la zona")
    _origen(zone)

    st.subheader("Días por año, tramo y origen del máximo")
    _origen_por_tramo(zone)

    st.subheader("Calendario semanal")
    _calendario(zone)

    st.subheader("Peores días")
    st.dataframe(
        calc.worst_days(zone, top=10),
        hide_index=True,
        use_container_width=True,
    )
