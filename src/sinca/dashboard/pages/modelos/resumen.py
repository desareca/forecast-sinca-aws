"""Página Resumen de Modelos (esqueleto; el contenido llega en el tramo 2)."""
from __future__ import annotations

import streamlit as st

from ... import filters

TITLE = "Resumen"
RANGO = "completo"


def render() -> None:
    st.title(TITLE)
    seleccion = filters.models_sidebar()
    if seleccion is None or not seleccion.campanas:
        return
    st.info("La comparación de modelos por serie llega en el tramo 2.")
