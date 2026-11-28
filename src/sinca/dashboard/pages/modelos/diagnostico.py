"""Página Diagnóstico de Modelos (esqueleto; el contenido llega en el tramo 4)."""
from __future__ import annotations

import streamlit as st

from ... import filters

TITLE = "Diagnóstico"
RANGO = "completo"


def render() -> None:
    st.title(TITLE)
    seleccion = filters.models_sidebar()
    if seleccion is None or not seleccion.campanas:
        return
    st.info("La importancia de variables y las configuraciones llegan en el tramo 4.")
