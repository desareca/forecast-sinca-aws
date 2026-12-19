"""Página Test de Modelos: real contra predicho y error por mes (design 5 y 7).

Solo grafica: los cálculos están en `dashboard/calc/test_series.py`.
"""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ... import filters, models
from ...calc import campaigns as calc_campaigns
from ...calc import test_series
from ....train import compare, config, metrics

TITLE = "Test"
RANGO = "completo"

REAL_COLOR = "#a855f7"

SERIE_LABEL = {
    serie: f"{estacion} {filters.POLLUTANT_LABELS.get(pollutant, pollutant)}"
    for serie, (estacion, pollutant) in config.SERIES.items()
}
SERIE_LABEL[test_series.ZONA] = "Zona (media de las 6)"
SERIE_DE = {label: serie for serie, label in SERIE_LABEL.items()}


def _filtros() -> tuple[str, str]:
    etiqueta = st.sidebar.selectbox("Serie", list(SERIE_DE), key="test_serie")
    metrica = st.sidebar.selectbox(
        "Métrica", list(test_series.METRICAS), key="test_metrica"
    )
    return SERIE_DE[etiqueta], metrica


def _horario(data: pd.DataFrame, umbral: float, yaxis: str, caption: str) -> None:
    if data.empty:
        st.info("Sin horas del tramo test para la serie elegida.")
        return
    fig = go.Figure()
    real = data.drop_duplicates("timestamp").sort_values("timestamp")
    fig.add_scatter(
        x=real["timestamp"],
        y=real["y_true"],
        mode="lines",
        name="real",
        line=dict(color=REAL_COLOR, width=2),
    )
    for campana, block in data.groupby("campana", sort=False):
        block = block.sort_values("timestamp")
        fig.add_scattergl(
            x=block["timestamp"],
            y=block["y_pred"],
            mode="lines",
            name=str(campana),
            opacity=0.85,
        )
    fig.add_hline(
        y=umbral,
        line_dash="dash",
        line_color="firebrick",
        annotation_text=f"Umbral {umbral:.0f}",
    )
    fig.update_layout(
        height=420,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Fecha",
        yaxis_title=yaxis,
        legend_title_text="Modelo",
    )
    fig.update_xaxes(rangeslider_visible=True)
    st.plotly_chart(fig, use_container_width=True)
    st.caption(caption)


def _celda_mensual(fila: pd.Series, metrica: str, serie: str) -> str:
    valor = fila["valor"]
    if metrica == "f1":
        texto = "–" if pd.isna(valor) else f"{valor:.2f}"
        return f"{texto} ({int(fila['episodios'])}/{int(fila['dias'])})"
    if pd.isna(valor):
        return "–"
    texto = f"{valor:.2f}"
    if serie == test_series.ZONA and int(fila["series"]) > 0:
        texto += f" ({int(fila['series'])}/6)"
    return texto


def _tabla_mensual(out: pd.DataFrame, metrica: str, serie: str) -> None:
    meses = sorted(out["mes"].unique())
    campanas = list(dict.fromkeys(out["campana"]))
    celdas = {}
    for campana in campanas:
        part = out[out["campana"] == campana].set_index("mes")
        celdas[campana] = [
            _celda_mensual(part.loc[mes], metrica, serie)
            if mes in part.index
            else "–"
            for mes in meses
        ]
    display = pd.DataFrame(celdas, index=meses).T
    display.index.name = "Modelo"
    display.columns.name = "Mes"
    epocas = pd.DataFrame(
        [[out[out["mes"] == mes]["epoca"].iloc[0] for mes in meses]],
        index=pd.Index(["época"], name="Modelo"),
        columns=display.columns,
    )
    st.dataframe(pd.concat([display, epocas]), use_container_width=True)


def _mensual(out: pd.DataFrame, metrica: str, serie: str) -> None:
    data = out.dropna(subset=["valor"])
    if data.empty:
        st.info("Sin meses del test con valor para comparar.")
        return
    fig = px.bar(
        data,
        x="mes",
        y="valor",
        color="campana",
        barmode="group",
        hover_data=["epoca"],
        labels={"mes": "Mes", "valor": metrica, "campana": "Modelo"},
    )
    fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0))
    st.plotly_chart(fig, use_container_width=True)
    epocas = out[["mes", "epoca"]].drop_duplicates().sort_values("mes")
    st.caption(
        "Época: "
        + ", ".join(f"{row.mes} {row.epoca}" for row in epocas.itertuples())
        + ". GEC = 1 abr a 15 sep; el resto queda fuera."
    )


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Sigue el modelo a los picos del test y en qué meses falla? Rango completo; "
        "horas comunes o todas."
    )

    seleccion = filters.models_sidebar()
    if seleccion is None or not seleccion.campanas:
        return
    filters.mostrar_notas_modelos(seleccion.campanas)

    predicciones = models.load_predictions(seleccion.campanas, seleccion.base)
    if predicciones.error:
        st.error(predicciones.error)
        return
    if seleccion.base == compare.COMUNES and len(seleccion.campanas) > 1:
        st.caption("Horas comunes: solo las horas presentes en todas las campañas.")

    cortos = calc_campaigns.etiquetas_tabla(seleccion.campanas, models.data_dir())
    por_campana = {
        cortos.get(str(nombre), str(nombre)): frame
        for nombre, frame in predicciones.por_campana.items()
    }

    serie, metrica = _filtros()

    st.subheader("Real contra predicho")
    if serie == test_series.ZONA:
        _horario(
            test_series.hourly_zona(por_campana),
            test_series.ZONA_UMBRAL,
            "ICAP_zona (índice)",
            "Línea violeta: `ICAP_zona` real (máximo de las 6 series por hora). "
            "Línea punteada: umbral 100. Desliza la barra para acercar.",
        )
    else:
        _horario(
            test_series.hourly(por_campana, serie),
            metrics.icap_threshold(config.SERIES[serie][1]),
            "Concentración (ug/m3)",
            "Línea violeta: valor real. Línea punteada: umbral del contaminante "
            "(concentración del ancla ICAP 100). Desliza la barra para acercar.",
        )

    st.subheader(f"{metrica} por mes")
    st.caption(
        "Por mes local del tramo test, con la métrica y el umbral de `compare`. "
        "`zona` promedia las series con valor y muestra (k/6); con `f1`, junto al "
        "valor van los días de episodio y los días totales."
    )
    out = test_series.mensual(por_campana, serie, metrica)
    if out.empty:
        st.info("Sin horas del tramo test para la selección.")
        return
    _tabla_mensual(out, metrica, serie)
    _mensual(out, metrica, serie)
