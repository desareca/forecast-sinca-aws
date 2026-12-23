"""Página Series de Calibración: observado, sin calibrar, V0 y V2+V4+V1."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ... import filters, models
from ...calc import series_calibracion as calc_series
from ...calc import visibles
from ...data import data_dir

TITLE = "Series"
RANGO = "completo"

# Observado claro para contrastar con el fondo oscuro del gráfico.
COLOR_FONDO = "#111827"
COLORES = {
    "observado": "#f9fafb",
    "sin calibrar": "#f59e0b",
    "V0": "#2563eb",
    "V2+V4+V1": "#16a34a",
}
TRAZAS = (
    ("y_true", "observado"),
    ("y_sin_calibrar", "sin calibrar"),
    ("y_v0", "V0"),
    ("y_v241", "V2+V4+V1"),
)


def figura(
    datos: pd.DataFrame, valor_umbral: float, franjas
) -> go.Figure:
    """Observado, sin calibrar, V0 y V2+V4+V1, con umbral y franjas GEC."""
    fig = go.Figure()
    for columna, nombre in TRAZAS:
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


def _opcion(clave: str, opciones: list, defecto=None):
    """Valor de un widget con memoria propia por modelo."""
    if st.session_state.get(clave) not in opciones:
        st.session_state[clave] = opciones[0] if defecto is None else defecto
    return st.session_state[clave]


def controles_modelo(
    modelo_id: str, datos: pd.DataFrame
) -> tuple[str | None, str | None]:
    """Controles propios del modelo: ventana y serie."""
    ventanas = calc_series.opciones_ventana(datos)
    series = calc_series.opciones_serie(datos)
    columnas = st.columns(2)
    with columnas[0]:
        ventana = None
        if ventanas:
            defecto = (
                "test" if "test" in ventanas else ventanas[-1]
            )
            clave = f"cal_series_{modelo_id}_ventana"
            _opcion(clave, ventanas, defecto)
            ventana = st.selectbox("Ventana", ventanas, key=clave)
    with columnas[1]:
        serie = None
        if series:
            clave = f"cal_series_{modelo_id}_serie"
            _opcion(clave, series)
            serie = st.selectbox("Serie", series, key=clave)
    return ventana, serie


def render() -> None:
    st.title(TITLE)
    st.caption(
        "Observado contra sin calibrar, V0 y V2+V4+V1 del modelo, en una "
        "ventana valid o el test. Línea punteada: umbral del contaminante. "
        "Franjas naranjas: GEC."
    )

    seleccion = filters.calibracion_sidebar()
    if seleccion is None or not seleccion.modelos:
        return

    series_por_modelo = {
        modelo_id: models.load_series_calibracion(modelo_id, data_dir())
        for modelo_id in seleccion.modelos
    }
    if not any(not item.datos.empty for item in series_por_modelo.values()):
        st.info("Sin predicciones de calibración en `data/training/`.")
        return

    for modelo_id in seleccion.modelos:
        modelo = series_por_modelo[modelo_id]
        st.subheader(modelo.nombre)
        if modelo.datos.empty:
            st.caption("Sin predicciones de calibración.")
            continue
        ventana, serie = controles_modelo(modelo_id, modelo.datos)
        if ventana is None or serie is None:
            st.caption("Sin ventanas o series para graficar.")
            continue
        datos = calc_series.recortar(modelo.datos, ventana, serie)
        if datos.empty:
            st.caption("Sin horas para la ventana y serie elegidas.")
            continue
        faltan = [
            visibles.CALIBRACIONES[indice]
            for indice, columna in enumerate(
                ("y_sin_calibrar", "y_v0", "y_v241")
            )
            if datos[columna].isna().all()
        ]
        if faltan:
            st.caption(f"Sin filas de {' ni '.join(faltan)} en esta ventana.")
        valor_umbral = calc_series.umbral(serie)
        franjas = calc_series.franjas_gec(datos["timestamp"])
        st.plotly_chart(
            figura(datos, valor_umbral, franjas),
            use_container_width=True,
            key=f"cal_series_{modelo_id}",
        )
        st.caption(
            f"{ventana} · {serie} · umbral {valor_umbral:g}"
        )
