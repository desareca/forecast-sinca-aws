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
GROUP_VIOLIN = {"GEC": "rgba(99,110,250,0.35)", "resto": "rgba(239,85,59,0.35)"}
ERROR_COLOR = "#0891B2"  # cyan oscuro para las barras de error
LEGEND_GRAY = "#64748B"  # leyenda de estilo de línea (mediana, IQR)
SPLINE = dict(shape="spline", smoothing=0.8)
JITTER = 0.07  # semiancho del desplazamiento aleatorio de los outliers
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
    """Perfil horario o semanal (barras) por ventana GEC vs resto."""
    out = calc.profile(long, serie, by)
    if out.empty:
        st.info("Sin datos para el perfil.")
        return
    label = {"hora": "Hora del día", "dia_semana": "Día"}[by]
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


def _tramos(validos: np.ndarray, grupos: np.ndarray) -> list[tuple[str, list[int]]]:
    """Tramos de meses consecutivos con el mismo grupo y con dato."""
    tramos: list[tuple[str, list[int]]] = []
    for i, ok in enumerate(validos):
        if not ok:
            continue
        if tramos and tramos[-1][0] == grupos[i] and tramos[-1][1][-1] == i - 1:
            tramos[-1][1].append(i)
        else:
            tramos.append((str(grupos[i]), [i]))
    return tramos


def _perfil_mes(long: pd.DataFrame, serie: str, ylabel: str) -> None:
    """Perfil mensual: una sola curva suavizada, con el color del tramo GEC o resto.

    Cada mes tiene un único tramo (abril-septiembre GEC), así que las bandas
    IQR no se superponen. El mes anterior se suma a cada tramo para que la
    curva no se corte entre tramos.
    """
    out = calc.monthly_profile(long, serie)
    if out["valor"].isna().all():
        st.info("Sin datos para el perfil.")
        return
    validos = out["valor"].notna().to_numpy()
    grupos = out["grupo"].to_numpy()
    valor = out["valor"].to_numpy()
    q1 = out["q1"].to_numpy()
    q3 = out["q3"].to_numpy()
    fig = go.Figure()
    mostrados: set[str] = set()
    for grupo, idx in _tramos(validos, grupos):
        ini = idx[0] - 1 if idx[0] > 0 and validos[idx[0] - 1] else idx[0]
        pts = list(range(ini, idx[-1] + 1))
        x = [calc.MES_LABELS[i] for i in pts]
        fig.add_scatter(
            x=x, y=q3[pts], mode="lines", line=dict(width=0, **SPLINE),
            hoverinfo="skip", showlegend=False,
        )
        fig.add_scatter(
            x=x,
            y=q1[pts],
            mode="lines",
            line=dict(width=0, **SPLINE),
            fill="tonexty",
            fillcolor=GROUP_FILLS[grupo],
            hoverinfo="skip",
            showlegend=False,
        )
        fig.add_scatter(
            x=x,
            y=valor[pts],
            mode="lines",
            name=grupo,
            legendgroup=grupo,
            showlegend=grupo not in mostrados,
            line=dict(color=GROUP_COLORS[grupo], width=2.5, **SPLINE),
        )
        mostrados.add(grupo)
    fig.update_layout(
        height=320,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Mes",
        yaxis_title=ylabel,
        legend_title_text="Tramo",
    )
    fig.update_xaxes(categoryorder="array", categoryarray=calc.MES_LABELS)
    st.plotly_chart(fig, use_container_width=True)


def _distribucion(long: pd.DataFrame, pollutant: str, ylabel: str) -> None:
    """Violín por estación y ventana. Mediana continua y límites del IQR punteados,
    del color de cada violín; outliers con jitter fijo y el color del violín."""
    out = calc.daily_by_station(long, pollutant)
    if out.empty:
        st.info("Sin distribuciones para el contaminante elegido.")
        return
    estaciones = sorted(out["estacion"].unique())
    pos = {estacion: i for i, estacion in enumerate(estaciones)}
    # GEC a la izquierda y resto a la derecha de cada estación.
    desplazar = {"GEC": -0.2, "resto": 0.2}
    fig = go.Figure()
    mostrados: set[str] = set()
    for (estacion, grupo), part in out.groupby(["estacion", "grupo"], sort=True):
        grupo = str(grupo)
        x0 = pos[estacion] + desplazar[grupo]
        fig.add_violin(
            x=[x0] * len(part),
            y=part["valor"].to_numpy(),
            name=grupo,
            legendgroup=grupo,
            showlegend=grupo not in mostrados,
            line_color=GROUP_COLORS[grupo],
            fillcolor=GROUP_VIOLIN[grupo],
            width=0.36,
            points=False,
            hoverinfo="skip",
        )
        mostrados.add(grupo)

    # Mediana (continua) e IQR (punteada) por grupo, del color de su violín.
    stats = calc.distribution_stats(out)
    stats["x"] = stats["estacion"].map(pos) + stats["grupo"].map(desplazar)
    for grupo in ("GEC", "resto"):
        sub = stats[stats["grupo"] == grupo]
        if sub.empty:
            continue
        med_x, med_y, iqr_x, iqr_y = [], [], [], []
        for _, row in sub.iterrows():
            med_x += [row["x"] - 0.14, row["x"] + 0.14, None]
            med_y += [row["mediana"], row["mediana"], None]
            iqr_x += [row["x"] - 0.14, row["x"] + 0.14, None, row["x"] - 0.14, row["x"] + 0.14, None]
            iqr_y += [row["q1"], row["q1"], None, row["q3"], row["q3"], None]
        fig.add_scatter(
            x=iqr_x, y=iqr_y, mode="lines", showlegend=False, hoverinfo="skip",
            line=dict(color=GROUP_COLORS[grupo], width=1.5, dash="dash"),
        )
        fig.add_scatter(
            x=med_x, y=med_y, mode="lines", showlegend=False, hoverinfo="skip",
            line=dict(color=GROUP_COLORS[grupo], width=2.5),
        )
    # Entradas de leyenda en gris: solo explican el estilo de línea.
    fig.add_scatter(
        x=[None], y=[None], mode="lines", name="Mediana",
        line=dict(color=LEGEND_GRAY, width=2.5),
    )
    fig.add_scatter(
        x=[None], y=[None], mode="lines", name="IQR",
        line=dict(color=LEGEND_GRAY, width=1.5, dash="dash"),
    )

    atipicos = calc.distribution_outliers(out)
    if not atipicos.empty:
        rng = np.random.default_rng(0)  # jitter fijo: el gráfico no cambia al refrescar
        base = atipicos["estacion"].map(pos) + atipicos["grupo"].map(desplazar)
        atipicos = atipicos.assign(x=base + rng.uniform(-JITTER, JITTER, len(atipicos)))
        fig.add_scatter(
            x=atipicos["x"],
            y=atipicos["valor"],
            mode="markers",
            name="Outlier",
            showlegend=False,
            opacity=0.8,
            marker=dict(size=5.5, color=atipicos["grupo"].map(GROUP_COLORS).tolist()),
            hovertemplate="%{y:.2f}<extra>Outlier</extra>",
        )
    fig.update_layout(
        height=340,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(
            title="Estación",
            tickmode="array",
            tickvals=list(range(len(estaciones))),
            ticktext=estaciones,
            range=[-0.6, len(estaciones) - 0.4],
        ),
        yaxis_title=ylabel,
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Violín: distribución del promedio diario. Línea continua: mediana. Punteada: "
        "límites del IQR. Puntos: días fuera de 1,5 × IQR. Izquierda GEC, derecha resto."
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
        _perfil_mes(long_escala, serie, ylabel)
        st.caption("Tramo GEC: abril a septiembre, mes completo (la ventana formal termina el 15 de septiembre).")
    with distribucion:
        st.subheader("Distribución por estación")
        _distribucion(long_escala, pollutant, ylabel_diario)
