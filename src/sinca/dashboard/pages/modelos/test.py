"""Página Test de Modelos (esqueleto; el contenido llega en el tramo 3)."""
from __future__ import annotations

import streamlit as st

from ... import filters

TITLE = "Test"
RANGO = "completo"


def render() -> None:
    st.title(TITLE)
    seleccion = filters.models_sidebar()
    if seleccion is None or not seleccion.campanas:
        return
    st.info("El real contra el predicho del test llega en el tramo 3.")
