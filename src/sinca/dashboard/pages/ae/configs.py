"""Página Configs de AE: tabla de `configs.json` de los relanzados (design 7).

Solo grafica: la tabla y los campos `elegida` / `sin_eleccion` salen de
`dashboard/calc/ae.py`.
"""
from __future__ import annotations

import streamlit as st

from ... import data, filters
from ...calc import ae as calc_ae
from ...calc import campaigns as calc_campaigns

TITLE = "Configs"
RANGO = "completo"


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Qué configuración eligió la campaña? Tabla de `configs.json` con "
        "`d`, `ridge` o combo, `corte`, `puntaje` y la elegida marcada. Rango "
        "completo."
    )

    seleccion = filters.ae_sidebar()
    if seleccion is None or not seleccion.campanas:
        return
    nombre = seleccion.campanas[0]
    folder = calc_campaigns.carpeta(data.data_dir(), nombre)
    etiqueta = calc_campaigns.nombre_corto(nombre)
    st.caption(f"Modelo: {etiqueta}")
    doc = calc_ae.leer_configs(folder)

    tabla = calc_ae.configs(doc)
    if tabla.empty:
        st.info("`configs.json` no trae configuraciones.")
        return
    st.dataframe(tabla, use_container_width=True, hide_index=True)
    st.caption(
        "Columnas según lo que traiga el archivo: `d` y `ridge` o `combo`, "
        "`corte`, `puntaje` y `elegida`."
    )
    if calc_ae.sin_eleccion(doc):
        st.caption("`sin_eleccion`: la campaña no eligió entre configuraciones.")
