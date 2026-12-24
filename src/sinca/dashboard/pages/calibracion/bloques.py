"""Página Bloques: train apartado por ventana y días con episodio (design 5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ... import filters, models
from ...calc import calibracion as calc_calibracion
from ...data import data_dir
from ....train import config

TITLE = "Bloques"
RANGO = "completo"

# Alto de tabla por filas: encabezado y una línea por fila.
ALTO_ENCABEZADO = 38
ALTO_FILA = 35


def altura_tabla(filas: int) -> int:
    """Alto de una tabla según su número de filas, sin altura fija."""
    return ALTO_ENCABEZADO + ALTO_FILA * max(1, int(filas))


def tabla_porcentaje(bloques: calc_calibracion.BloquesModelo) -> pd.DataFrame:
    """Porcentaje de pares de train perdidos por ventana."""
    filas = {
        item.ventana: {
            "pares_train": item.pares_train,
            "pares_perdidos": item.pares_perdidos,
            "pares_perdidos_pct": item.pares_perdidos_pct,
        }
        for item in bloques.ventanas
    }
    indice = pd.Index(list(filas), name="Ventana")
    return pd.DataFrame(
        list(filas.values()),
        index=indice,
        columns=["pares_train", "pares_perdidos", "pares_perdidos_pct"],
    )


def tabla_dias(bloques: calc_calibracion.BloquesModelo) -> pd.DataFrame:
    """Días con episodio por serie dentro de los bloques, por ventana."""
    presentes = {
        serie
        for item in bloques.ventanas
        for serie in item.dias_episodio
    }
    columnas = [
        serie
        for serie in (*config.ALL_SERIES, *sorted(presentes))
        if serie in presentes
    ]
    columnas = list(dict.fromkeys(columnas))
    filas = {
        item.ventana: [
            item.dias_episodio.get(serie, np.nan) for serie in columnas
        ]
        for item in bloques.ventanas
    }
    indice = pd.Index(list(filas), name="Ventana")
    return pd.DataFrame(list(filas.values()), index=indice, columns=columnas)


def render() -> None:
    st.title(TITLE)
    st.caption(
        "Bloques apartados del train para calibrar: `pares_perdidos_pct` por "
        "ventana y `dias_episodio` por serie en los bloques. DMD y DMDc no "
        "traen `bloques.json`: calibran con todo el train."
    )

    seleccion = filters.calibracion_sidebar()
    if seleccion is None or not seleccion.modelos:
        return

    for indice, modelo_id in enumerate(seleccion.modelos):
        if not filters.toggle_modelo(
            "cal_bloques_abrir", modelo_id, indice == 0
        ):
            continue
        bloques = models.load_bloques_calibracion(modelo_id, data_dir())
        st.subheader(bloques.nombre)
        if bloques.campana is not None:
            st.caption(f"Campaña: {bloques.campana}")
        if not bloques.ventanas:
            st.info(f"No aplica: {bloques.texto_sin_bloques}.")
            continue
        porcentaje = tabla_porcentaje(bloques)
        dias = tabla_dias(bloques)
        st.markdown("**% de train perdido por ventana**")
        st.dataframe(
            porcentaje,
            use_container_width=True,
            height=altura_tabla(len(porcentaje)),
        )
        st.markdown("**Días con episodio por serie**")
        st.dataframe(
            dias,
            use_container_width=True,
            height=altura_tabla(len(dias)),
        )
