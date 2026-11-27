"""Página Series (rango eda): estacionalidades y GEC vs resto (design 6).

Serie diaria con ventana GEC y umbral, perfiles por hora, día de semana y mes,
y distribución diaria por estación. Solo grafica: los cálculos están en
`dashboard/calc/series.py`.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ... import filters
from ...calc import THRESHOLDS, to_long
from ...calc import series as calc
from ...data import load_sinca

TITLE = "Series"
RANGO = "eda"

GROUP_COLORS = {"GEC": "#636EFA", "resto": "#EF553B"}
GROUP_FILLS = {"GEC": "rgba(99,110,250,0.18)", "resto": "rgba(239,85,59,0.18)"}


def _en_rango(df: pd.DataFrame, rango_fechas) -> pd.DataFrame:
    if df is None or df.empty or rango_fechas is None:
        return df
    start, end = rango_fechas
    stamps = pd.to_datetime(df["timestamp"])
    return df[(stamps >= start) & (stamps < end)]


def _diaria(long: pd.DataFrame, serie: str, pollutant: str, k: float) -> None:
    diaria = calc.daily_mean(long, serie)
    if diaria.empty:
        st.info("Sin días con 18 horas válidas para la serie elegida.")
        return
    fig = px.line(
        diaria,
        x="fecha",
        y="valor",
        labels={"fecha": "Fecha", "valor": "Concentración (ug/m3)"},
    )
    umbral = THRESHOLDS[pollutant]
    fig.add_hline(
        y=umbral,
        line_dash="dash",
        line_color="firebrick",
        annotation_text=f"Umbral {umbral:.0f}",
    )
    atipicos = calc.outliers(diaria, k)
    if not atipicos.empty:
        fig.add_scatter(
            x=atipicos["fecha"],
            y=atipicos["valor"],
            mode="markers",
            marker=dict(color="red", size=6),
            name="Outliers",
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.1f}<extra>Outlier</extra>",
        )
    for low, high in calc.gec_windows(diaria["fecha"].min(), diaria["fecha"].max()):
        fig.add_vrect(x0=low, x1=high, fillcolor="orange", opacity=0.12, line_width=0)
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Franjas naranjas: ventana GEC (1 de abril a 15 de septiembre). "
        f"Puntos rojos: días fuera de {k:.1f} veces el IQR."
    )


def _tema_oscuro() -> bool:
    """Tema activo de Streamlit (`st.context.theme`, desde 1.46); claro si no hay dato."""
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def _perfil(long: pd.DataFrame, serie: str, by: str, chart: str) -> None:
    out = calc.profile(long, serie, by)
    if out.empty:
        st.info("Sin datos para el perfil.")
        return
    label = {"hora": "Hora del día", "dia_semana": "Día", "mes": "Mes"}[by]
    error_color = "#FFFFFF" if _tema_oscuro() else "#000000"
    fig = go.Figure()
    for grupo, part in out.groupby("grupo", sort=True):
        color = GROUP_COLORS.get(str(grupo))
        if chart == "bar":
            fig.add_bar(
                x=part["eje"].astype(str),
                y=part["valor"],
                name=str(grupo),
                marker_color=color,
                error_y=dict(
                    type="data",
                    array=part["q3"] - part["valor"],
                    arrayminus=part["valor"] - part["q1"],
                    color=error_color,
                ),
            )
            continue
        # Banda intercuartil con opacidad baja y la media encima.
        eje = part["eje"] if by == "hora" else part["eje"].astype(str)
        fig.add_scatter(
            x=eje,
            y=part["q3"],
            mode="lines",
            line=dict(width=0),
            hoverinfo="skip",
            showlegend=False,
        )
        fig.add_scatter(
            x=eje,
            y=part["q1"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=GROUP_FILLS.get(str(grupo)),
            hoverinfo="skip",
            showlegend=False,
        )
        fig.add_scatter(
            x=eje,
            y=part["valor"],
            mode="lines",
            name=str(grupo),
            line=dict(color=color),
        )
    fig.update_layout(
        height=320,
        margin=dict(l=0, r=0, t=10, b=0),
        barmode="group",
        xaxis_title=label,
        yaxis_title="Concentración media (ug/m3)",
        legend_title_text="Ventana",
    )
    if by != "hora":
        # Orden fijo: lun-dom o ene-dic, no alfabético ni por aparición.
        orden = list(calc.DOW_LABELS if by == "dia_semana" else calc.MES_LABELS)
        fig.update_xaxes(categoryorder="array", categoryarray=orden)

    st.plotly_chart(fig, use_container_width=True)


def _distribucion(long: pd.DataFrame, pollutant: str) -> None:
    out = calc.daily_by_station(long, pollutant)
    if out.empty:
        st.info("Sin distribuciones para el contaminante elegido.")
        return
    fig = px.violin(
        out,
        x="estacion",
        y="valor",
        color="grupo",
        box=True,
        points=False,
        labels={
            "estacion": "Estación",
            "valor": "Promedio diario (ug/m3)",
            "grupo": "Ventana",
        },
    )
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Qué estacionalidades y diferencias GEC vs resto justifican calendario y "
        "Fourier? Rango eda (hasta 2025-12-31), resolución diaria y perfiles."
    )

    sinca = load_sinca(RANGO)
    if sinca.empty:
        st.info("Sin datos validados en `data/`. Correr `scripts/pull_data.py`.")
        return

    estacion = filters.station_select(key="series_estacion")
    pollutant = filters.pollutant_select(key="series_contaminante")
    rango_fechas = filters.date_range(sinca["timestamp"])

    long = to_long(_en_rango(sinca, rango_fechas))
    serie = f"{estacion}|{pollutant}"
    if serie not in set(long["serie"]):
        st.info(f"Sin datos de {estacion} para {filters.POLLUTANT_LABELS.get(pollutant, pollutant)}.")
        return

    st.subheader("Serie diaria")
    k = st.slider(
        "Outliers: k × IQR",
        min_value=1.0,
        max_value=3.0,
        value=1.5,
        step=0.1,
        key="series_iqr",
        help="Marca los días fuera de [q1 − k·IQR, q3 + k·IQR].",
    )
    _diaria(long, serie, pollutant, k)

    horario, semanal = st.columns(2)
    with horario:
        st.subheader("Perfil horario")
        _perfil(long, serie, "hora", "line")
    with semanal:
        st.subheader("Perfil semanal")
        _perfil(long, serie, "dia_semana", "bar")

    mensual, distribucion = st.columns(2)
    with mensual:
        st.subheader("Perfil mensual")
        _perfil(long, serie, "mes", "line")
        st.caption("La ventana GEC cubre abril a septiembre.")
    with distribucion:
        st.subheader("Distribución por estación")
        _distribucion(long, pollutant)
