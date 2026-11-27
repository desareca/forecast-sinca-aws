"""Página Series (rango eda): estacionalidades y GEC vs resto (design 6).

Serie diaria con ventana GEC y umbral, perfiles por hora, día de semana y mes,
y distribución diaria por estación. Solo grafica: los cálculos están en
`dashboard/calc/series.py`.
"""
from __future__ import annotations

import numpy as np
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
ERROR_COLOR = "#E040FB"  # magenta: se ve igual en tema claro y oscuro
IQR_COLOR = "#FF8C00"  # naranjo
MEDIAN_COLOR = "#E53935"  # rojo
ESCALAS = ("Original", "log1p")


def _en_rango(df: pd.DataFrame, rango_fechas) -> pd.DataFrame:
    if df is None or df.empty or rango_fechas is None:
        return df
    start, end = rango_fechas
    stamps = pd.to_datetime(df["timestamp"])
    return df[(stamps >= start) & (stamps < end)]


def _escala(long: pd.DataFrame, escala: str) -> pd.DataFrame:
    """Valores originales o log1p(valor); negativos se llevan a 0 antes del log."""
    if escala != "log1p":
        return long
    return long.assign(valor=np.log1p(long["valor"].clip(lower=0)))


def _ejes(by: str) -> list:
    """Eje completo del perfil: 0-23 h, lun-dom o ene-dic."""
    if by == "hora":
        return list(range(24))
    return list(calc.DOW_LABELS if by == "dia_semana" else calc.MES_LABELS)


def _completar(part: pd.DataFrame, by: str) -> pd.DataFrame:
    """Un grupo sobre el eje completo; los eje sin datos quedan NaN (corta la línea)."""
    eje = part["eje"].astype(int) if by == "hora" else part["eje"].astype(str)
    return part.assign(eje=eje).set_index("eje")[["valor", "q1", "q3"]].reindex(_ejes(by))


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


def _perfil(long: pd.DataFrame, serie: str, by: str, chart: str, ylabel: str) -> None:
    out = calc.profile(long, serie, by)
    if out.empty:
        st.info("Sin datos para el perfil.")
        return
    label = {"hora": "Hora del día", "dia_semana": "Día", "mes": "Mes"}[by]
    eje = _ejes(by)
    fig = go.Figure()
    for grupo, part in out.groupby("grupo", sort=True):
        color = GROUP_COLORS.get(str(grupo))
        datos = _completar(part, by)
        valor = datos["valor"].to_numpy()
        q1 = datos["q1"].to_numpy()
        q3 = datos["q3"].to_numpy()
        if chart == "bar":
            fig.add_bar(
                x=eje,
                y=valor,
                name=str(grupo),
                marker_color=color,
                error_y=dict(
                    type="data",
                    array=q3 - valor,
                    arrayminus=valor - q1,
                    color=ERROR_COLOR,
                ),
            )
            continue
        # Banda intercuartil con opacidad baja y la media encima.
        fig.add_scatter(x=eje, y=q3, mode="lines", line=dict(width=0), hoverinfo="skip", showlegend=False)
        fig.add_scatter(
            x=eje,
            y=q1,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=GROUP_FILLS.get(str(grupo)),
            hoverinfo="skip",
            showlegend=False,
        )
        fig.add_scatter(x=eje, y=valor, mode="lines", name=str(grupo), line=dict(color=color))
    fig.update_layout(
        height=320,
        margin=dict(l=0, r=0, t=10, b=0),
        barmode="group",
        xaxis_title=label,
        yaxis_title=ylabel,
        legend_title_text="Ventana",
    )
    if by != "hora":
        fig.update_xaxes(categoryorder="array", categoryarray=eje)
    st.plotly_chart(fig, use_container_width=True)


def _distribucion(long: pd.DataFrame, pollutant: str, ylabel: str) -> None:
    """Mediana y IQR por estación y ventana (sin cajas), con outliers como puntos."""
    out = calc.daily_by_station(long, pollutant)
    if out.empty:
        st.info("Sin distribuciones para el contaminante elegido.")
        return
    estaciones = sorted(out["estacion"].unique())
    pos = {estacion: i for i, estacion in enumerate(estaciones)}
    # GEC a la izquierda y resto a la derecha de cada estación.
    desplazar = {"GEC": -0.18, "resto": 0.18}
    stats = calc.distribution_stats(out)
    stats["x"] = stats["estacion"].map(pos) + stats["grupo"].map(desplazar)
    atipicos = calc.distribution_outliers(out)
    atipicos = atipicos.assign(x=atipicos["estacion"].map(pos) + atipicos["grupo"].map(desplazar))

    iqr_x, iqr_y, med_x, med_y = [], [], [], []
    for _, row in stats.iterrows():
        iqr_x += [row["x"], row["x"], None]
        iqr_y += [row["q1"], row["q3"], None]
        med_x += [row["x"] - 0.07, row["x"] + 0.07, None]
        med_y += [row["mediana"], row["mediana"], None]

    fig = go.Figure()
    fig.add_scatter(
        x=iqr_x, y=iqr_y, mode="lines", name="IQR",
        line=dict(color=IQR_COLOR, width=6), hoverinfo="skip",
    )
    fig.add_scatter(
        x=med_x, y=med_y, mode="lines", name="Mediana",
        line=dict(color=MEDIAN_COLOR, width=3), hoverinfo="skip",
    )
    if not atipicos.empty:
        fig.add_scatter(
            x=atipicos["x"],
            y=atipicos["valor"],
            mode="markers",
            name="Outlier",
            marker=dict(size=4, color=atipicos["grupo"].map(GROUP_COLORS).tolist()),
            hovertemplate="%{y:.2f}<extra>Outlier</extra>",
        )
    fig.update_layout(
        height=320,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(
            title="Estación",
            tickmode="array",
            tickvals=list(range(len(estaciones))),
            ticktext=estaciones,
        ),
        yaxis_title=ylabel,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Naranjo: IQR. Rojo: mediana. Puntos: días fuera de 1,5 × IQR de su estación "
        "y ventana. Izquierda GEC, derecha resto."
    )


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

    st.subheader("Perfiles y distribución")
    escala = st.radio(
        "Escala",
        list(ESCALAS),
        horizontal=True,
        key="series_escala",
        help="log1p(valor) aplica a los valores horarios antes de agregar.",
    )
    original = escala == "Original"
    ylabel = "Concentración media (ug/m3)" if original else "log1p(concentración) media"
    ylabel_diario = "Promedio diario (ug/m3)" if original else "log1p(promedio diario)"
    long_escala = _escala(long, escala)

    horario, semanal = st.columns(2)
    with horario:
        st.subheader("Perfil horario")
        _perfil(long_escala, serie, "hora", "line", ylabel)
    with semanal:
        st.subheader("Perfil semanal")
        _perfil(long_escala, serie, "dia_semana", "bar", ylabel)

    mensual, distribucion = st.columns(2)
    with mensual:
        st.subheader("Perfil mensual")
        _perfil(long_escala, serie, "mes", "line", ylabel)
        st.caption("La ventana GEC cubre abril a septiembre.")
    with distribucion:
        st.subheader("Distribución por estación")
        _distribucion(long_escala, pollutant, ylabel_diario)
