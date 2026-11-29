"""Página Estabilidad de DMD: `|lambda|` y período del modo por ventana.

Solo grafica: los cálculos están en `dashboard/calc/modes.py`.
"""
from __future__ import annotations

import streamlit as st

from ... import filters

TITLE = "Estabilidad"
RANGO = "completo"


def render() -> None:
    st.title(TITLE)
    filters.dmd_sidebar()
