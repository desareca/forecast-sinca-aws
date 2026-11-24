"""Página genérica para las secciones que todavía no existen."""
from __future__ import annotations

import streamlit as st

TITLE = "Próximamente"
RANGO = "completo"


def render() -> None:
    st.title(TITLE)
    st.info("Esta sección se agrega en un change posterior.")
