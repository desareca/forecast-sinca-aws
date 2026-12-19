"""Página Bloques: train apartado por ventana y días con episodio (P6)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ... import filters, models
from ...calc import calibracion as calc_calibracion
from ....train import config

TITLE = "Bloques"
RANGO = "completo"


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
        "ventana y `dias_episodio` por serie en los bloques. Una campaña sin "
        "`bloques` (DMDc) calibra con todo el train."
    )

    seleccion = filters.calibracion_sidebar()
    if seleccion is None or not seleccion.modelos:
        return

    for modelo_id in seleccion.modelos:
        bloques = models.load_bloques_calibracion(modelo_id)
        st.subheader(bloques.nombre)
        if bloques.campana is not None:
            st.caption(f"Campaña: {bloques.campana}")
        if not bloques.ventanas:
            if bloques.campana is None:
                st.caption("Sin campaña calibrada G1.")
            else:
                st.info(f"No aplica: {bloques.texto_sin_bloques}.")
            continue
        st.markdown("**% de train perdido por ventana**")
        st.dataframe(tabla_porcentaje(bloques), use_container_width=True)
        st.markdown("**Días con episodio por serie**")
        st.dataframe(tabla_dias(bloques), use_container_width=True)
