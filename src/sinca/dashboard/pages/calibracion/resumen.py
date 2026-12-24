"""Página Resumen de Calibración: tres versiones, cifras y Δ con IC (design 5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ... import filters, models
from ...calc import calibracion as calc_calibracion
from ...data import data_dir

TITLE = "Resumen"
RANGO = "completo"

METRICAS_PAGINA = (
    "rmse_pond",
    "F1",
    "fn",
    "fp",
    "rmse",
    "sesgo",
    "sesgo_picos",
    "rmse_picos",
    "recall",
    "precision",
)
COLUMNAS_METRICAS = tuple(
    f"{tramo} {metrica}"
    for tramo in calc_calibracion.TRAMOS
    for metrica in METRICAS_PAGINA
)
COLUMNAS_DIF = (
    "Δ rmse_pond",
    "IC 95 % rmse_pond",
    "Δ F1",
    "IC 95 % F1",
    "IC incluye 0",
)

_DECIMALES = {
    "rmse_pond": 2,
    "F1": 4,
    "rmse": 2,
    "sesgo": 2,
    "sesgo_picos": 2,
    "recall": 4,
    "precision": 4,
}
_ATRIBUTO = {"F1": "f1"}


def _num(valor, decimales: int = 2) -> str:
    if valor is None or not np.isfinite(float(valor)):
        return "-"
    return f"{float(valor):.{decimales}f}"


def _entero(valor) -> str:
    return "-" if valor is None else str(int(valor))


def _valor(metricas: calc_calibracion.Metricas, metrica: str) -> str:
    atributo = _ATRIBUTO.get(metrica, metrica)
    if atributo in ("fn", "fp"):
        return _entero(getattr(metricas, atributo))
    valor = getattr(metricas, atributo)
    return _num(valor, _DECIMALES.get(metrica, 2))


def _fila_metricas(version: calc_calibracion.VersionResumen) -> dict[str, str]:
    valores: dict[str, str] = {}
    for tramo in calc_calibracion.TRAMOS:
        metricas = version.metricas.get(tramo)
        for metrica in METRICAS_PAGINA:
            clave = f"{tramo} {metrica}"
            valores[clave] = "-" if metricas is None else _valor(metricas, metrica)
    return valores


def tabla_modelo(modelo: calc_calibracion.ModeloResumen) -> pd.DataFrame:
    """Tabla de las tres versiones con sus métricas en valid y test."""
    filas: dict[str, dict[str, str]] = {}
    for version in modelo.versiones:
        filas[version.version] = _fila_metricas(version)
    indice = pd.Index(list(filas), name="Versión")
    return pd.DataFrame(
        list(filas.values()),
        index=indice,
        columns=list(COLUMNAS_METRICAS),
    )


def _intervalo_texto(item: calc_calibracion.Intervalo) -> str:
    if not np.isfinite(item.lo) or not np.isfinite(item.hi):
        return "-"
    return f"[{item.lo:.2f}, {item.hi:.2f}]"


def _incluye_cero(diferencia: calc_calibracion.Diferencia) -> str:
    nombres = []
    if diferencia.rmse_pond.incluye_cero:
        nombres.append("rmse_pond")
    if diferencia.f1.incluye_cero:
        nombres.append("F1")
    return f"sí: {', '.join(nombres)}" if nombres else "no"


def tabla_diferencias(modelo: calc_calibracion.ModeloResumen) -> pd.DataFrame:
    """Δ de V0 y V2+V4+V1 contra sin calibrar, con IC 95 %."""
    filas: dict[tuple[str, str], dict[str, str]] = {}
    for version in modelo.versiones:
        for tramo in calc_calibracion.TRAMOS:
            diferencia = version.diferencias.get(tramo)
            if diferencia is None:
                continue
            filas[(version.version, tramo)] = {
                "Δ rmse_pond": _num(diferencia.rmse_pond.dif),
                "IC 95 % rmse_pond": _intervalo_texto(diferencia.rmse_pond),
                "Δ F1": _num(diferencia.f1.dif, 4),
                "IC 95 % F1": _intervalo_texto(diferencia.f1),
                "IC incluye 0": _incluye_cero(diferencia),
            }
    if not filas:
        return pd.DataFrame(columns=list(COLUMNAS_DIF))
    indice = pd.MultiIndex.from_tuples(list(filas), names=["Versión", "Tramo"])
    return pd.DataFrame(list(filas.values()), index=indice, columns=list(COLUMNAS_DIF))


def render() -> None:
    st.title(TITLE)
    st.caption(
        "Mismo modelo en sus tres versiones (sin calibrar, V0 y V2+V4+V1). "
        "Cifras de `compare` en las horas comunes de las tres versiones; "
        "diferencia de V0 y V2+V4+V1 contra sin calibrar con IC 95 % por "
        "bloques de semanas (1000 réplicas, semilla 0)."
    )

    seleccion = filters.calibracion_sidebar()
    if seleccion is None or not seleccion.modelos:
        return

    for indice, modelo_id in enumerate(seleccion.modelos):
        if not filters.toggle_modelo(
            "cal_resumen_abrir", modelo_id, indice == 0
        ):
            continue
        modelo = models.load_resumen_calibracion(modelo_id, data_dir())
        st.subheader(modelo.nombre)
        st.caption(f"Horas comunes de las tres versiones: {modelo.comunes}")
        st.dataframe(tabla_modelo(modelo), use_container_width=True)

        st.markdown("**Diferencia e IC 95 %**")
        diferencias = tabla_diferencias(modelo)
        if diferencias.empty:
            st.caption("Sin versión sin calibrar completa para comparar.")
            continue
        st.dataframe(diferencias, use_container_width=True)
        st.caption(
            "Δ = versión − sin calibrar; IC por semanas (1000 réplicas, "
            "semilla 0)."
        )
