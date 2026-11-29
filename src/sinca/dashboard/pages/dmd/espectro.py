"""Página Espectro de DMD: `lambda` en el plano complejo, por ventana.

Solo grafica: los cálculos están en `dashboard/calc/modes.py`.
"""
from __future__ import annotations

import streamlit as st

from ... import filters

TITLE = "Espectro"
RANGO = "completo"


def render() -> None:
    st.title(TITLE)
    filters.dmd_sidebar(con_ventana=True)
