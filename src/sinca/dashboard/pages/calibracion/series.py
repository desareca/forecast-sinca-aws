"""Página Series de Calibración: observado, `@bc` y calibrado (P6)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ... import filters, models
from ...calc import campaigns as calc_campaigns
from ...calc import series_calibracion as calc_series

TITLE = "Series"
RANGO = "completo"

COLORES = {
    "observado": "#111827",
    "@bc (sin calibrar)": "#f59e0b",
    "calibrado": "#2563eb",
}


def figura(
    datos: pd.DataFrame, valor_umbral: float, franjas
) -> go.Figure:
    """Observado, `@bc` y calibrado, con umbral y franjas GEC."""
    fig = go.Figure()
    for columna, nombre in (
        ("y_true", "observado"),
        ("y_bc", "@bc (sin calibrar)"),
        ("y_calibrado", "calibrado"),
    ):
        fig.add_scatter(
            x=datos["timestamp"],
            y=datos[columna],
            mode="lines",
            name=nombre,
            line=dict(color=COLORES[nombre], width=2),
        )
    fig.add_hline(
        y=float(valor_umbral),
        line_dash="dash",
        line_color="firebrick",
        annotation_text=f"Umbral {float(valor_umbral):g}",
    )
    for inicio, fin in franjas:
        x1 = fin if fin > inicio else fin + pd.Timedelta(hours=1)
        fig.add_vrect(
            x0=inicio,
            x1=x1,
            fillcolor="orange",
            opacity=0.12,
            line_width=0,
        )
    fig.update_layout(
        height=420,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Fecha",
        yaxis_title="Concentración (ug/m3)",
        legend_title_text="Serie",
    )
    fig.update_xaxes(rangeslider_visible=True)
    return fig


def _union(opciones) -> list[str]:
    salida: list[str] = []
    for lista in opciones:
        for item in lista:
            if item not in salida:
                salida.append(item)
    return salida


def render() -> None:
    st.title(TITLE)
    st.caption(
        "Observado contra `@bc` (sin calibrar) y la campaña calibrada G1, en "
        "una ventana valid o el test. Línea punteada: umbral del contaminante. "
        "Franjas naranjas: GEC."
    )

    seleccion = filters.calibracion_sidebar()
    if seleccion is None or not seleccion.modelos:
        return

    series_por_modelo = {
        modelo_id: models.load_series_calibracion(modelo_id)
        for modelo_id in seleccion.modelos
    }
    no_vacios = [
        item.datos for item in series_por_modelo.values() if not item.datos.empty
    ]
    if not no_vacios:
        st.info("Sin predicciones de calibración en `data/training/`.")
        return
    todos = pd.concat(no_vacios, ignore_index=True)
    ventanas = calc_series.opciones_ventana(todos)
    opciones_serie = calc_series.opciones_serie(todos)
    ventana = filters.calibracion_ventana_select(ventanas)
    serie = filters.calibracion_serie_select(opciones_serie)
    if ventana is None or serie is None:
        st.info("Sin ventanas o series para graficar.")
        return
    valor_umbral = calc_series.umbral(serie)

    for modelo_id in seleccion.modelos:
        modelo = series_por_modelo[modelo_id]
        st.subheader(modelo.nombre)
        if modelo.campana_bc is None and modelo.campana_calibrada is None:
            st.caption("Sin `@bc` ni campaña calibrada G1.")
            continue
        datos = calc_series.recortar(modelo.datos, ventana, serie)
        if datos.empty:
            st.caption("Sin horas para la ventana y serie elegidas.")
            continue
        faltan = []
        if modelo.campana_bc is None or datos["y_bc"].isna().all():
            faltan.append("`@bc`")
        if modelo.campana_calibrada is None or datos["y_calibrado"].isna().all():
            faltan.append("calibrada G1")
        if faltan:
            st.caption(f"Sin filas de {' ni '.join(faltan)} en esta ventana.")
        franjas = calc_series.franjas_gec(datos["timestamp"])
        st.plotly_chart(
            figura(datos, valor_umbral, franjas),
            use_container_width=True,
            key=f"cal_series_{modelo_id}",
        )
        roles = []
        if modelo.campana_bc is not None:
            roles.append(f"@bc: {calc_campaigns.nombre_corto(modelo.campana_bc)}")
        if modelo.campana_calibrada is not None:
            roles.append(
                f"calibrada: {calc_campaigns.nombre_corto(modelo.campana_calibrada)}"
            )
        st.caption(
            f"{ventana} · {serie} · umbral {valor_umbral:g} · "
            + " · ".join(roles)
        )
