"""Página Resumen de DMD: una columna por campaña con las cifras del test.

Solo grafica: los cálculos están en `dashboard/calc/dmd_summary.py`.
"""
from __future__ import annotations

import streamlit as st

from ... import filters

TITLE = "Resumen"
RANGO = "completo"


def render() -> None:
    st.title(TITLE)
    filters.dmd_sidebar()
