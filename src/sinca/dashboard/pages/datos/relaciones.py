"""Página Relaciones (rango eda): lags y parecido entre series (design 6).

Correlación entre las 6 series, ACF 0-168 h, correlación cruzada MP vs meteo y
vs BLH (lag 0-72 h) y correlación de cada feature con el target. Resolución
horaria. Solo grafica: los cálculos están en `dashboard/calc/relations.py`.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from ... import filters
from ...calc import relations, to_long
from ...data import load_features, load_open_meteo, load_sinca

TITLE = "Relaciones"
RANGO = "eda"


def _en_rango(df: pd.DataFrame, rango_fechas) -> pd.DataFrame:
    if df is None or df.empty or rango_fechas is None:
        return df
    start, end = rango_fechas
    stamps = pd.to_datetime(df["timestamp"])
    return df[(stamps >= start) & (stamps < end)]


def _correlacion(long: pd.DataFrame, method: str, nombre: str) -> None:
    corr = relations.series_correlation(long, method)
    if corr.empty:
        st.info("Sin pares para correlacionar las series.")
        return
    fig = px.imshow(
        corr,
        aspect="equal",
        color_continuous_scale="RdBu_r",
        zmin=-1.0,
        zmax=1.0,
        text_auto=".2f",
        labels={"x": "Serie", "y": "Serie", "color": "Correlación"},
    )
    fig.update_layout(height=460, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(f"{nombre} sobre la grilla horaria, pares completos.")


def _lags(long: pd.DataFrame, method: str, calcular, etiqueta: str) -> None:
    frames = []
    for serie in sorted(long["serie"].unique()):
        frame = calcular(long, serie, method=method)
        if not frame.empty:
            frames.append(frame.assign(serie=serie))
    if not frames:
        st.info(f"Sin datos para la {etiqueta}.")
        return
    out = pd.concat(frames, ignore_index=True)
    fig = px.line(
        out,
        x="lag",
        y="correlacion",
        color="serie",
        labels={"lag": "Lag (h)", "correlacion": etiqueta, "serie": "Serie"},
    )
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)


def _cruzada(out: pd.DataFrame, variable_label: str) -> None:
    if out is None or out.empty:
        st.info(f"Sin datos de correlación con {variable_label}.")
        return
    fig = px.line(
        out,
        x="lag",
        y="correlacion",
        color="serie",
        facet_col="variable",
        facet_col_wrap=3,
        labels={
            "lag": "Lag (h)",
            "correlacion": "Correlación",
            "serie": "Serie",
            "variable": variable_label,
        },
    )
    altura = 320 if out["variable"].nunique() <= 3 else 560
    fig.update_layout(height=altura, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, use_container_width=True)


def _features_target(features: pd.DataFrame, method: str, nombre: str) -> None:
    out = relations.feature_target_correlations(features, method)
    if out.empty:
        st.info("Sin features para correlacionar con el target.")
        return
    pivot = out.pivot(index="serie", columns="feature", values="correlacion")
    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1.0,
        zmax=1.0,
        labels={"x": "Feature", "y": "Serie", "color": "Correlación"},
    )
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)
    pares = out.groupby("serie")["pares"].min()
    st.caption(f"{nombre}. Pares mínimos por serie: {int(pares.min())}.")


def _icap(sinca: pd.DataFrame, method: str, nombre: str) -> None:
    corr = relations.icap_vs_series(sinca, method)
    if corr.empty:
        st.info("Sin días suficientes para correlacionar el ICAP con las series.")
        return
    fig = px.imshow(
        corr,
        aspect="equal",
        color_continuous_scale="RdBu_r",
        zmin=-1.0,
        zmax=1.0,
        text_auto=".2f",
        labels={"x": "", "y": "", "color": "Correlación"},
    )
    fig.update_layout(height=480, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"{nombre} sobre promedios diarios (18 h mínimo). `ICAP_zona` es el máximo "
        "de las series, así que su correlación con ellas es alta por construcción."
    )


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Qué lags de MP y meteo conviene usar y cuánto se parecen las estaciones? "
        "Rango eda, resolución horaria."
    )

    sinca = load_sinca(RANGO)
    if sinca.empty:
        st.info("Sin datos validados en `data/`. Correr `scripts/pull_data.py`.")
        return

    rango_fechas = filters.date_range(sinca["timestamp"])
    sinca = _en_rango(sinca, rango_fechas)
    open_meteo = _en_rango(load_open_meteo(RANGO), rango_fechas)
    features = _en_rango(load_features(RANGO), rango_fechas)
    long = to_long(sinca)
    method = filters.correlation_select()
    nombre = method.title()

    st.subheader("Correlación entre series")
    _correlacion(long, method, nombre)

    st.subheader("ICAP_zona y las series (diario)")
    _icap(sinca, method, nombre)

    st.subheader("Autocorrelación (ACF) por serie")
    st.caption("Lag positivo: la serie se compara con su pasado. Máximo 168 h.")
    _lags(long, method, relations.acf, "ACF")
    st.subheader("Autocorrelación parcial (PACF) por serie")
    st.caption("Correlación del lag k descontando los lags 1 a k-1. Máximo 168 h.")
    _lags(long, method, relations.pacf, "PACF")

    st.subheader("MP vs meteo")
    st.caption("Lag positivo: MP(t) contra la variable `lag` horas antes.")
    _cruzada(relations.mp_vs_meteo(sinca, method=method), "Variable")

    st.subheader("MP vs altura de capa límite")
    _cruzada(relations.mp_vs_blh(sinca, open_meteo, method=method), "BLH")

    st.subheader("Features vs target")
    _features_target(features, method, nombre)
