"""Página Resumen de DMD: una columna por campaña con las cifras del test.

Solo grafica: los cálculos están en `dashboard/calc/dmd_summary.py`.
"""
from __future__ import annotations

import streamlit as st

from ... import filters, models
from ...calc import campaigns as calc_campaigns
from ...calc import dmd_summary
from ...data import data_dir

TITLE = "Resumen"
RANGO = "completo"


def _cifras(nombre: str) -> dmd_summary.Cifras:
    return dmd_summary.Cifras(
        modos=models.load_modos(nombre),
        temporada=models.load_temporada(nombre),
        configs=models.load_configs(nombre),
        condicion=models.load_condicion(nombre),
    )


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Cómo se comporta cada campaña DMD? Esta página compara: una columna "
        "por campaña con las cifras del test (el modelo final) y el rango de "
        "`|λ|` del modo 1 diario en las 36 ventanas valid."
    )

    filters.dmd_sidebar()

    aptas = [item.nombre for item in calc_campaigns.listar_dmd(data_dir()).campanas]
    if not aptas:
        st.info(
            "Sin campañas DMD en `data/training/`: falta `zona/modos.parquet`."
        )
        return

    tabla = dmd_summary.resumen({nombre: _cifras(nombre) for nombre in aptas})
    st.dataframe(tabla, use_container_width=True)
