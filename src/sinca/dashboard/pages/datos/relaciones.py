"""Página Relaciones (rango eda): lags y parecido entre series (design 6).

Correlación entre las 6 series e ICAP_zona, ACF y PACF, correlación cruzada MP vs
meteo y vs BLH, y correlación de cada feature con el target. Un selector elige el
análisis: Diario (granularidad horaria), Semanal o Mensual (granularidad diaria,
con horizonte de lags distinto). Solo grafica: los cálculos están en
`dashboard/calc/relations.py`.
"""
from __future__ import annotations

from functools import partial

import pandas as pd
import plotly.express as px
import streamlit as st

from ... import filters
from ...calc import relations, to_long
from ...data import load_features, load_open_meteo, load_sinca

TITLE = "Relaciones"
RANGO = "eda"

# Cada modo: granularidad de los datos y horizonte de lags (ACF/PACF y cruzadas).
MODOS = {
    "Diario": dict(freq="h", acf=168, cruzada=72, unidad="h", resolucion="horaria"),
    "Semanal": dict(freq="D", acf=56, cruzada=14, unidad="días", resolucion="diaria"),
    "Mensual": dict(freq="D", acf=365, cruzada=90, unidad="días", resolucion="diaria"),
}


def _en_rango(df: pd.DataFrame, rango_fechas) -> pd.DataFrame:
    if df is None or df.empty or rango_fechas is None:
        return df
    start, end = rango_fechas
    stamps = pd.to_datetime(df["timestamp"])
    return df[(stamps >= start) & (stamps < end)]


def _lags(long: pd.DataFrame, method: str, calcular, etiqueta: str, unidad: str) -> None:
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
        labels={"lag": f"Lag ({unidad})", "correlacion": etiqueta, "serie": "Serie"},
    )
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)


def _cruzada(out: pd.DataFrame, variable_label: str, unidad: str) -> None:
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
            "lag": f"Lag ({unidad})",
            "correlacion": "Correlación",
            "serie": "Serie",
            "variable": variable_label,
        },
    )
    altura = 320 if out["variable"].nunique() <= 3 else 560
    fig.update_layout(height=altura, margin=dict(l=0, r=0, t=30, b=0))
    st.plotly_chart(fig, use_container_width=True)


def _features_target(features: pd.DataFrame, method: str, nombre: str, resolucion: str) -> None:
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
    st.caption(f"{nombre}, resolución {resolucion}. Pares mínimos por serie: {int(pares.min())}.")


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
        "Rango eda."
    )

    sinca = load_sinca(RANGO)
    if sinca.empty:
        st.info("Sin datos validados en `data/`. Correr `scripts/pull_data.py`.")
        return

    rango_fechas = filters.date_range(sinca["timestamp"])
    sinca = _en_rango(sinca, rango_fechas)
    open_meteo = _en_rango(load_open_meteo(RANGO), rango_fechas)
    features = _en_rango(load_features(RANGO), rango_fechas)
    method = filters.correlation_select()
    # Bajo el tipo de correlación, en la barra lateral.
    modo = st.sidebar.radio(
        "Análisis",
        list(MODOS),
        key="relaciones_modo",
        help=(
            "Diario: granularidad horaria, lags en horas. Semanal y Mensual: granularidad "
            "diaria, con horizonte de lags en días."
        ),
    )
    cfg = MODOS[modo]
    nombre = method.title()

    # El ICAP es diario en todos los modos: se calcula siempre sobre el horario.
    if cfg["freq"] == "D":
        base = relations.daily_wide(sinca)
        base_meteo = base
        blh = relations.daily_open_meteo(open_meteo)
        feats = relations.daily_features(features)
    else:
        base = sinca
        base_meteo = sinca
        blh = open_meteo
        feats = features
    long = to_long(base)
    unidad, freq = cfg["unidad"], cfg["freq"]

    st.caption(f"Análisis {modo.lower()}: resolución {cfg['resolucion']}.")

    st.subheader("Correlación entre series e ICAP_zona (diario)")
    _icap(sinca, method, nombre)

    st.subheader("Autocorrelación (ACF) por serie")
    st.caption(f"Lag positivo: la serie se compara con su pasado. Máximo {cfg['acf']} {unidad}.")
    acf_fn = partial(relations.acf, max_lag=cfg["acf"], freq=freq)
    _lags(long, method, acf_fn, "ACF", unidad)

    st.subheader("Autocorrelación parcial (PACF) por serie")
    st.caption(f"Correlación del lag k descontando los lags 1 a k-1. Máximo {cfg['acf']} {unidad}.")
    pacf_fn = partial(relations.pacf, max_lag=cfg["acf"], freq=freq)
    _lags(long, method, pacf_fn, "PACF", unidad)

    st.subheader("MP vs meteo")
    st.caption(f"Lag positivo: MP(t) contra la variable `lag` {unidad} antes. Máximo {cfg['cruzada']} {unidad}.")
    _cruzada(
        relations.mp_vs_meteo(base_meteo, max_lag=cfg["cruzada"], method=method, freq=freq),
        "Variable",
        unidad,
    )

    st.subheader("MP vs altura de capa límite")
    _cruzada(
        relations.mp_vs_blh(base_meteo, blh, max_lag=cfg["cruzada"], method=method, freq=freq),
        "BLH",
        unidad,
    )

    st.subheader("Features vs target")
    _features_target(feats, method, nombre, cfg["resolucion"])
