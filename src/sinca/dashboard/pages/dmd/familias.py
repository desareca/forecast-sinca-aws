"""Página Familias de DMD: cadenas de modos entre ventanas (design 10, D37).

Solo grafica: los cálculos están en `dashboard/calc/familias.py`.
"""
from __future__ import annotations

import streamlit as st

from ... import filters, models
from ...calc import familias as calc

TITLE = "Familias"
RANGO = "completo"

UMBRALES = (0.8, 0.9, 0.95)
PERSISTENCIAS = (10, 20, 30, 37)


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


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Qué modos se mantienen entre ventanas? Cada línea sigue un modo por la "
        "forma de Φ (no por su posición en |λ|): un par con similitud menor al "
        "umbral empieza otra familia."
    )

    seleccion = filters.dmd_sidebar(con_modo=False)
    if seleccion is None:
        return

    preparado = models.load_familias(seleccion.campana)
    nombres = [ventana.nombre for ventana in preparado.ventanas]
    if not nombres:
        st.info("Sin `zona/operadores.npz` para comparar la forma de los modos.")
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
        st.info(
            "Sin familias tras los filtros: baja la persistencia mínima o el "
            "|λ| medio mínimo."
        )
        return
