"""Página Diagnóstico de Modelos: importancia, excluidas y configuraciones.

Solo grafica: los cálculos están en `dashboard/calc/diagnostics.py`.
"""
from __future__ import annotations

import streamlit as st

from ... import filters, models
from ...calc import diagnostics
from ....train import config

TITLE = "Diagnóstico"
RANGO = "completo"

SERIE_LABEL = {
    serie: f"{estacion} {filters.POLLUTANT_LABELS.get(pollutant, pollutant)}"
    for serie, (estacion, pollutant) in config.SERIES.items()
}
SERIE_DE = {label: serie for serie, label in SERIE_LABEL.items()}


def _filtro(series) -> str:
    etiquetas = [SERIE_LABEL.get(serie, serie) for serie in series]
    etiqueta = st.sidebar.selectbox("Serie", etiquetas, key="diagnostico_serie")
    return SERIE_DE.get(etiqueta, etiqueta)


def _importancia(por_campana: dict, serie: str) -> None:
    out = diagnostics.importancia(por_campana, serie)
    if out.empty:
        return
    st.subheader("Importancia de variables")
    st.caption(
        "Ganancia normalizada a % dentro de cada campaña y serie (suma 100). "
        "Campañas lado a lado, de mayor a menor promedio."
    )
    st.dataframe(out.round(1), use_container_width=True)


def _excluidas(por_campana: dict, serie: str) -> None:
    out = diagnostics.excluidas(por_campana, serie)
    if out.empty:
        return
    st.subheader("Features excluidas")
    st.caption("Cobertura (%) de las variables que quedaron fuera del modelo.")
    st.dataframe((out * 100).round(1), use_container_width=True)


def _configuraciones(por_campana: dict, serie: str) -> None:
    out = diagnostics.configuraciones(por_campana, serie)
    if out.empty:
        return
    st.subheader("Configuraciones")
    st.caption(
        "Ordenadas por puntaje (menor = mejor); la elegida va marcada. Sin "
        "análisis DMD/Koopman."
    )
    st.dataframe(
        out.assign(puntaje=out["puntaje"].round(2)),
        use_container_width=True,
        hide_index=True,
    )


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿En qué se apoya el modelo y qué configuraciones probó? Solo campañas "
        "con `diagnostico.json` y solo los bloques que trae cada una. Rango completo."
    )

    seleccion = filters.models_sidebar()
    if seleccion is None or not seleccion.campanas:
        return

    por_campana = models.load_diagnostics(seleccion.campanas)
    campanas = diagnostics.campanas_con_diagnostico(por_campana)
    if not campanas:
        st.info(
            "Ninguna campaña seleccionada tiene `diagnostico.json` en algún run. "
            "La persistencia no lo genera."
        )
        return
    faltan = [name for name in seleccion.campanas if name not in campanas]
    if faltan:
        st.caption("Sin `diagnostico.json`: " + ", ".join(faltan))

    series = diagnostics.series(por_campana)
    if not series:
        st.info("Sin series con diagnóstico en las campañas seleccionadas.")
        return
    serie = _filtro(series)

    _importancia(por_campana, serie)
    _excluidas(por_campana, serie)
    _configuraciones(por_campana, serie)
