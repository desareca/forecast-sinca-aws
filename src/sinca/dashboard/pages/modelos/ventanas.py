"""Página Ventanas de Modelos (esqueleto; el contenido llega en el tramo 3)."""
from __future__ import annotations

import streamlit as st

from ... import filters

TITLE = "Ventanas"
RANGO = "completo"


def render() -> None:
    st.title(TITLE)
    seleccion = filters.models_sidebar()
    if seleccion is None or not seleccion.campanas:
        return
    st.info("El error por ventana de validación llega en el tramo 3.")
