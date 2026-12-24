"""Página Resumen de DMD: una fila por campaña con las cifras del test.

Solo grafica: los cálculos están en `dashboard/calc/dmd_summary.py` y la página
lee las cifras ya formateadas del precálculo (`resumen.json`).
"""
from __future__ import annotations

import streamlit as st

from ... import filters, models
from ...calc import campaigns as calc_campaigns
from ...calc import cobertura as calc_cobertura
from ...calc import dmd_summary, precalc
from ...data import data_dir

TITLE = "Resumen"
RANGO = "completo"
CLAVE_CAMPANAS = "dmd_resumen_campanas"

# Alto de tabla por filas: encabezado y una línea por fila.
ALTO_ENCABEZADO = 38
ALTO_FILA = 35


def altura_tabla(filas: int) -> int:
    """Alto de una tabla según su número de filas, sin altura fija."""
    return ALTO_ENCABEZADO + ALTO_FILA * max(1, int(filas))


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Cómo se comporta cada campaña DMD? Una fila por campaña con las cifras "
        "del test (el modelo final) y el rango de `|λ|` del modo 1 diario en las "
        "36 ventanas valid."
    )

    seleccion = filters.dmd_sidebar()
    if seleccion is not None:
        filters.aviso_log_dmd(seleccion.campana)

    incluidas, _ = calc_cobertura.seccion(calc_cobertura.DMD, data_dir())
    aptas = list(dict.fromkeys(item.carpeta.name for item in incluidas))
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
        format_func=lambda nombre: calc_campaigns.descriptivo(
            data_dir() / calc_campaigns.TRAINING_DIR / nombre
        )
        or calc_campaigns.nombre_corto(nombre),
    )
    if not elegidas:
        st.info("Elige al menos una campaña para comparar.")
        return

    filas: dict[str, dict[str, str]] = {}
    for nombre in elegidas:
        if not models.avisar_precalc(nombre, (precalc.RESUMEN_FILE,)):
            continue
        filas[nombre] = models.load_resumen(nombre)
    if not filas:
        return
    etiquetas = calc_campaigns.etiquetas_tabla(list(filas), data_dir())
    tabla = dmd_summary.frame(filas)
    tabla.index = [etiquetas.get(str(nombre), str(nombre)) for nombre in tabla.index]
    st.dataframe(
        tabla,
        use_container_width=True,
        height=altura_tabla(len(tabla)),
    )
