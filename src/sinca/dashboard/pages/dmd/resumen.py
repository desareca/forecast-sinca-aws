"""Página Resumen de DMD: una fila por campaña con las cifras del test.

Solo grafica: los cálculos están en `dashboard/calc/dmd_summary.py`.
"""
from __future__ import annotations

import streamlit as st

from ... import filters, models
from ...calc import campaigns as calc_campaigns
from ...calc import cobertura as calc_cobertura
from ...calc import dmd_summary
from ...data import data_dir

TITLE = "Resumen"
RANGO = "completo"
CLAVE_CAMPANAS = "dmd_resumen_campanas"


def _cifras(nombre: str) -> dmd_summary.Cifras:
    return dmd_summary.Cifras(
        modos=models.load_modos(nombre),
        temporada=models.load_temporada(nombre),
        configs=models.load_configs(nombre),
        condicion=models.load_condicion(nombre),
        info=calc_campaigns.zona_info(
            data_dir() / calc_campaigns.TRAINING_DIR / nombre
        ),
    )


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Cómo se comporta cada campaña DMD? Una fila por campaña con las cifras "
        "del test (el modelo final) y el rango de `|λ|` del modo 1 diario en las "
        "36 ventanas valid."
    )

    filters.dmd_sidebar()

    incluidas, _ = calc_cobertura.seccion(calc_cobertura.DMD, data_dir())
    aptas = [item.nombre for item in incluidas]
    if not aptas:
        st.info(
            "Sin campañas DMD en `data/training/`: falta `zona/modos.parquet`."
        )
        return

    elegidas = st.multiselect(
        "Campañas a comparar",
        aptas,
        default=aptas,
        key=CLAVE_CAMPANAS,
    )
    if not elegidas:
        st.info("Elige al menos una campaña para comparar.")
        return

    tabla = dmd_summary.resumen({nombre: _cifras(nombre) for nombre in elegidas})
    st.dataframe(tabla, use_container_width=True)
