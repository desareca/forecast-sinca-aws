"""Página Energía y método de DMD: energía del modo, condición y reparto.

Solo grafica: los cálculos están en `dashboard/calc/modes.py`.
"""
from __future__ import annotations

import streamlit as st

from ... import filters

TITLE = "Energía y método"
RANGO = "completo"


def render() -> None:
    st.title(TITLE)
    filters.dmd_sidebar()
