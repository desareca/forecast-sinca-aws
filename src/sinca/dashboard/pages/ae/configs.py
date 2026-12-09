"""Página Configs de AE: tabla de la búsqueda y control del test (design 9).

Solo grafica: las tablas salen de `dashboard/calc/ae.py`.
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
        "¿Qué configuración eligió la búsqueda y cómo se compara con la mejor del "
        "test? Tabla de `configs.json` con la elegida marcada y `control_test`. "
        "Rango completo."
    )

    seleccion = filters.ae_sidebar()
    if seleccion is None or not seleccion.campanas:
        return
    nombre = seleccion.campanas[0]
    folder = calc_campaigns.carpeta(data.data_dir(), nombre)
    doc = calc_ae.leer_configs(folder)

    if calc_campaigns.es_log(folder):
        st.warning(
            "Campaña log1p: `rmse_rec` está en z-log y no se compara con el de su "
            "homóloga."
        )

    st.subheader("Búsqueda")
    tabla = calc_ae.configs(doc)
    if tabla.empty:
        st.info("`configs.json` no trae configuraciones.")
    else:
        st.dataframe(tabla, use_container_width=True, hide_index=True)
        st.caption(
            "d y ridge de la config, `puntaje`, F1 y episodios, `rmse_rec` (en "
            "z-log si la campaña es log1p), `lambda_max`, `en_tolerancia` y "
            "`elegida`. `mejor_epoca_mediana` solo aparece en las campañas GEC."
        )

    st.subheader("Control del test", divider=True)
    control = calc_ae.control_test(doc)
    if control.empty:
        st.info("`configs.json` no trae `control_test`.")
    else:
        st.dataframe(control, use_container_width=True, hide_index=True)
        st.caption(
            "La mejor por `rmse_pond` del test frente a la elegida, con su F1 y "
            "los días de episodio."
        )
