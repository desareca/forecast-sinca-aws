"""Página Familias de DMD: cadenas de modos entre ventanas (design 10, D37).

Solo grafica: los cálculos están en `dashboard/calc/familias.py`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ... import filters, models
from ...calc import familias as calc
from ...calc import campaigns as calc_campaigns, precalc
from ...calc import cobertura as calc_cobertura
from ...data import data_dir
from ....train import config

TITLE = "Familias"
RANGO = "completo"

UMBRALES = (0.8, 0.9, 0.95)
PERSISTENCIAS = (3, 5, 10, 20, 30, 37)
COLORES = dict(zip(config.ALL_SERIES, px.colors.qualitative.Plotly))
COLORES_METEO = px.colors.qualitative.Set2
CLAVE_DETALLE = "familias_detalle"
CLAVE_FORMA = "familias_forma"
AVISO_SEMILLA = (
    "Solo semilla 0; en Dinámica no se promedian semillas (el orden de modos "
    "con |λ| parecidos y la fase/escala de los vectores propios lo hacen "
    "poco fiable)."
)
AVISO_AE = "Familias no aplica a AE: sin V_r, sin Φ por serie."


def _etiqueta_serie(slug: str) -> str:
    """Nombre legible de una serie: `MP2.5 · Padre Las Casas II`."""
    estacion, contaminante = config.SERIES.get(slug, (slug, ""))
    return f"{filters.POLLUTANT_LABELS.get(contaminante, contaminante)} · {estacion}"


def _valida(clave: str, opciones: list) -> None:
    """Borra el estado de un filtro si su valor ya no está en las opciones."""
    if st.session_state.get(clave) not in opciones:
        st.session_state.pop(clave, None)


def _filtros() -> tuple[float, int, float]:
    """Umbral, persistencia mínima y `|lambda|` medio mínimo (claves fijas)."""
    col1, col2, col3 = st.columns(3)
    with col1:
        umbral = st.radio(
            "Umbral de similitud",
            UMBRALES,
            index=UMBRALES.index(0.9),
            horizontal=True,
            key="familias_umbral",
            help="Un par con similitud menor empieza otra familia.",
        )
    with col2:
        persistencia = st.selectbox(
            "Persistencia mínima (ventanas)",
            PERSISTENCIAS,
            index=PERSISTENCIAS.index(30),
            key="familias_persistencia",
        )
    with col3:
        modulo = st.slider(
            "|λ| medio mínimo",
            min_value=0.50,
            max_value=1.00,
            value=0.85,
            step=0.01,
            key="familias_modulo",
        )
    return float(umbral), int(persistencia), float(modulo)


def _periodo(valor: float) -> str:
    return "tendencia" if not np.isfinite(valor) else f"{valor:.1f} h"


def _mapa(cadenas: list[calc.Cadena], nombres: list[str]) -> None:
    matriz = calc.mapa(cadenas, nombres)
    periodos = calc.mapa_periodo(cadenas, nombres)
    hover = np.array(
        [[_periodo(valor) for valor in fila] for fila in periodos.to_numpy()],
        dtype=object,
    )
    fig = go.Figure(
        go.Heatmap(
            z=matriz.to_numpy(),
            x=nombres,
            y=[cadena.etiqueta for cadena in cadenas],
            customdata=hover,
            colorscale="Viridis",
            colorbar=dict(title="|λ|"),
            hovertemplate=(
                "%{y}<br>%{x}<br>|λ| %{z:.3f}<br>"
                "período %{customdata}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        height=max(320, 40 * len(cadenas) + 140),
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(title="Ventana", tickangle=-45),
        yaxis_title=None,
    )
    st.plotly_chart(fig, use_container_width=True)


def _selector(cadenas: list[calc.Cadena]) -> calc.Cadena:
    etiquetas = [cadena.etiqueta for cadena in cadenas]
    _valida(CLAVE_DETALLE, etiquetas)
    etiqueta = st.selectbox("Familia", etiquetas, key=CLAVE_DETALLE)
    return cadenas[etiquetas.index(etiqueta)]


def _linea(tabla: pd.DataFrame, columna: str, eje: str) -> go.Figure:
    x = list(range(len(tabla)))
    valores = pd.to_numeric(tabla[columna], errors="coerce").to_numpy(dtype=float)
    if columna == "periodo":
        valores = np.where(np.isfinite(valores), valores, np.nan)
    fig = go.Figure(
        go.Scatter(
            x=x,
            y=valores,
            mode="lines+markers",
            customdata=list(tabla["ventana"]),
            hovertemplate="%{customdata}<br>%{y:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=320,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(
            title="Ventana",
            tickmode="array",
            tickvals=x[::3],
            ticktext=[str(nombre) for nombre in tabla["ventana"]][::3],
            tickangle=-45,
        ),
        yaxis_title=eje,
    )
    return fig


def _pesos(detalle: pd.DataFrame) -> go.Figure:
    nombres = list(dict.fromkeys(detalle["ventana"]))
    fig = go.Figure()
    for serie in config.ALL_SERIES:
        de_serie = detalle[detalle["serie"] == serie].set_index("ventana")
        fig.add_bar(
            x=nombres,
            y=[
                float(de_serie["peso"].get(nombre, 0.0)) * 100.0
                for nombre in nombres
            ],
            name=_etiqueta_serie(serie),
            marker_color=COLORES.get(serie),
            customdata=nombres,
            hovertemplate=(
                "%{customdata}<br>%{y:.1f} %<extra>"
                + _etiqueta_serie(serie)
                + "</extra>"
            ),
        )
    fig.update_layout(
        barmode="stack",
        height=360,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(title="Ventana", tickangle=-45),
        yaxis_title="% del modo",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    return fig


def _detalle(cadena: calc.Cadena) -> None:
    detalle = calc.detalle(cadena)
    tabla = detalle.drop_duplicates("ventana")[["ventana", "k", "modulo", "periodo"]]
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            _linea(tabla, "modulo", "|λ| de la familia"),
            use_container_width=True,
        )
    with col2:
        st.plotly_chart(
            _linea(tabla, "periodo", "Período (h)"),
            use_container_width=True,
        )
    st.plotly_chart(_pesos(detalle), use_container_width=True)
    st.caption(
        "Peso de cada serie en el modo de la familia por ventana (|Φ|² de las 6 "
        "filas de `t`). Cada ventana suma 100 %."
    )


def _forma(
    campana: str,
    cadena: calc.Cadena,
    info: calc_campaigns.ZonaInfo,
) -> None:
    ventanas = [miembro.ventana for miembro in cadena.miembros]
    _valida(CLAVE_FORMA, ventanas)
    st.session_state.setdefault(CLAVE_FORMA, ventanas[-1])
    nombre = st.selectbox("Ventana de la forma", ventanas, key=CLAVE_FORMA)
    if not models.avisar_precalc(campana, (precalc.FORMAS_FILE,)):
        return
    indice = ventanas.index(nombre)
    formas = models.load_forma(campana, nombre)
    n_meteo = len(info.meteo) if "meteo" in info.entradas else 0
    tabla = calc.forma(
        formas,
        cadena.miembros[indice].j,
        info.h,
        n_meteo,
        m=info.retardos_meteo,
    )
    fig = go.Figure()
    for serie in config.ALL_SERIES:
        de_serie = tabla[tabla["serie"] == serie]
        fig.add_scatter(
            x=-de_serie["retardo"],
            y=de_serie["valor"],
            mode="lines",
            name=_etiqueta_serie(serie),
            line=dict(color=COLORES.get(serie)),
            customdata=de_serie["retardo"],
            hovertemplate=(
                "hace %{customdata} h<br>%{y:.2f}<extra>"
                + _etiqueta_serie(serie)
                + "</extra>"
            ),
        )
    for k in range(n_meteo):
        clave = f"meteo{k + 1}"
        de_meteo = tabla[tabla["serie"] == clave]
        etiqueta = (
            filters.meteo_label(info.meteo[k])
            if k < len(info.meteo)
            else clave
        )
        fig.add_scatter(
            x=-de_meteo["retardo"],
            y=de_meteo["valor"],
            mode="lines",
            name=etiqueta,
            line=dict(
                color=COLORES_METEO[k % len(COLORES_METEO)], dash="dot"
            ),
            customdata=de_meteo["retardo"],
            hovertemplate=(
                "hace %{customdata} h<br>%{y:.2f}<extra>" + etiqueta + "</extra>"
            ),
        )
    fig.update_layout(
        height=380,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis_title="Horas antes de t (0 = t, a la derecha)",
        yaxis_title="Parte real de Φ (escala relativa)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Forma del modo en la ventana elegida: parte real de Φ con la fase "
        "alineada a su mayor componente, dividida por el máximo absoluto común. "
        "MP de h−1 a 0 h atrás; meteo (punteada) de 23 a 0 h atrás. 0 = t, "
        "a la derecha."
    )


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Qué modos se mantienen entre ventanas? Cada línea sigue un modo por la "
        "forma de Φ (no por su posición en |λ|): un par con similitud menor al "
        "umbral empieza otra familia."
    )

    seleccion = filters.dmd_sidebar(
        con_modo=False, seccion=calc_cobertura.FAMILIAS
    )
    if seleccion is None:
        return
    filters.aviso_log_dmd(seleccion.campana)
    carpeta = calc_campaigns.carpeta(data_dir(), seleccion.campana)
    if calc_campaigns.modelo(carpeta) == "ae_dmd":
        st.warning(AVISO_AE)
        return
    if models.es_redes(seleccion.campana):
        st.caption(AVISO_SEMILLA)

    if not models.avisar_precalc(
        seleccion.campana, (precalc.VENTANAS_FILE, precalc.PARES_FILE)
    ):
        return
    preparado = models.load_familias(seleccion.campana)
    nombres = [ventana.nombre for ventana in preparado.ventanas]
    if not nombres:
        st.info("Sin ventanas en el precálculo para comparar los modos.")
        return

    umbral, persistencia, modulo = _filtros()
    cadenas = calc.familias(
        preparado.ventanas,
        preparado.pares,
        umbral,
        persistencia_min=persistencia,
        modulo_min=modulo,
    )
    if not cadenas:
        con_umbral = calc.familias(
            preparado.ventanas, preparado.pares, umbral, persistencia_min=1
        )
        persistencia_max = max(
            (cadena.persistencia for cadena in con_umbral), default=0
        )
        st.info(
            f"Sin familias tras los filtros: la persistencia máxima con umbral "
            f"{umbral:g} es {persistencia_max}. Baja la persistencia mínima o "
            "el |λ| medio mínimo."
        )
        return

    st.subheader("Mapa")
    st.caption(
        f"{len(cadenas)} familias en {len(nombres)} ventanas, de la más lenta a "
        "la más rápida. Color: |λ|; vacío si la familia no está en esa ventana."
    )
    _mapa(cadenas, nombres)

    st.subheader("Detalle")
    cadena = _selector(cadenas)
    _detalle(cadena)

    st.subheader("Forma")
    _forma(
        seleccion.campana,
        cadena,
        calc_campaigns.zona_info(carpeta),
    )
