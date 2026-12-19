"""Página Resumen de Calibración: roles, métricas, diferencia e IC (P6)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ... import filters, models
from ...calc import calibracion as calc_calibracion
from ...data import data_dir

TITLE = "Resumen"
RANGO = "completo"

COLUMNAS_METRICAS = (
    "valid rmse_pond",
    "valid F1",
    "valid fn",
    "valid fp",
    "test rmse_pond",
    "test F1",
    "test fn",
    "test fp",
)
COLUMNAS_DIF = (
    "Δ rmse_pond",
    "IC 95 % rmse_pond",
    "Δ F1",
    "IC 95 % F1",
    "Veredicto D65",
    "IC incluye 0",
)


def _num(valor, decimales: int = 2) -> str:
    if valor is None or not np.isfinite(float(valor)):
        return "-"
    return f"{float(valor):.{decimales}f}"


def _entero(valor) -> str:
    return "-" if valor is None else str(int(valor))


def _fila_metricas(rol: calc_calibracion.RolResumen) -> dict[str, str]:
    valores: dict[str, str] = {}
    for tramo in calc_calibracion.TRAMOS:
        metrica = rol.metricas.get(tramo)
        if metrica is None:
            valores[f"{tramo} rmse_pond"] = "-"
            valores[f"{tramo} F1"] = "-"
            valores[f"{tramo} fn"] = "-"
            valores[f"{tramo} fp"] = "-"
            continue
        valores[f"{tramo} rmse_pond"] = _num(metrica.rmse_pond)
        valores[f"{tramo} F1"] = _num(metrica.f1, 4)
        valores[f"{tramo} fn"] = _entero(metrica.fn)
        valores[f"{tramo} fp"] = _entero(metrica.fp)
    return valores


def tabla_modelo(modelo: calc_calibracion.ModeloResumen) -> pd.DataFrame:
    """Tabla de roles del modelo con sus métricas en valid y test."""
    filas: dict[str, dict[str, str]] = {}
    for clave, rol in modelo.roles.items():
        valores = _fila_metricas(rol)
        valores["nota"] = rol.nota or ""
        filas[rol.etiqueta] = valores
    indice = pd.Index(list(filas), name="Rol")
    return pd.DataFrame(
        list(filas.values()),
        index=indice,
        columns=[*COLUMNAS_METRICAS, "nota"],
    )


def _intervalo_texto(item: calc_calibracion.Intervalo) -> str:
    if not np.isfinite(item.lo) or not np.isfinite(item.hi):
        return "-"
    return f"[{item.lo:.2f}, {item.hi:.2f}]"


def _veredicto_texto(clave: str, tramo: str, rol: calc_calibracion.RolResumen) -> str:
    if clave == "original":
        return "informa"
    if tramo == "valid" and rol.veredicto is not None:
        return f"D65: {rol.veredicto.texto}"
    if tramo == "test":
        return "se lee en valid"
    return "—"


def _incluye_cero(diferencia: calc_calibracion.Diferencia) -> str:
    nombres = []
    if diferencia.rmse_pond.incluye_cero:
        nombres.append("rmse_pond")
    if diferencia.f1.incluye_cero:
        nombres.append("F1")
    return f"sí: {', '.join(nombres)}" if nombres else "no"


def tabla_diferencias(modelo: calc_calibracion.ModeloResumen) -> pd.DataFrame:
    """Diferencia e IC 95 % contra la referencia, por rol y tramo."""
    filas: dict[tuple[str, str], dict[str, str]] = {}
    for clave, rol in modelo.roles.items():
        for tramo in calc_calibracion.TRAMOS:
            diferencia = rol.diferencias.get(tramo)
            if diferencia is None:
                continue
            filas[(rol.etiqueta, tramo)] = {
                "Δ rmse_pond": _num(diferencia.rmse_pond.dif),
                "IC 95 % rmse_pond": _intervalo_texto(diferencia.rmse_pond),
                "Δ F1": _num(diferencia.f1.dif, 4),
                "IC 95 % F1": _intervalo_texto(diferencia.f1),
                "Veredicto D65": _veredicto_texto(clave, tramo, rol),
                "IC incluye 0": _incluye_cero(diferencia),
            }
    if not filas:
        return pd.DataFrame(columns=list(COLUMNAS_DIF))
    indice = pd.MultiIndex.from_tuples(list(filas), names=["Rol", "Tramo"])
    return pd.DataFrame(list(filas.values()), index=indice, columns=list(COLUMNAS_DIF))


def render() -> None:
    st.title(TITLE)
    st.caption(
        "Mismo modelo con y sin calibrar. Métricas sobre las horas comunes de "
        "los roles de cada modelo; diferencia contra la referencia (G1 → "
        "alternativa, G2 → control) con IC 95 % por bloques de semanas y regla "
        "D65 leída en valid."
    )

    seleccion = filters.calibracion_sidebar()
    if seleccion is None or not seleccion.modelos:
        return

    for modelo_id in seleccion.modelos:
        modelo = models.load_resumen_calibracion(modelo_id, data_dir())
        st.subheader(modelo.nombre)
        st.caption(f"Horas comunes de los roles disponibles: {modelo.comunes}")
        st.dataframe(tabla_modelo(modelo), use_container_width=True)

        st.markdown("**Diferencia e IC 95 %**")
        diferencias = tabla_diferencias(modelo)
        if diferencias.empty:
            st.caption("Sin roles con referencia disponible para comparar.")
            continue
        st.dataframe(diferencias, use_container_width=True)
        st.caption(
            "Δ = rol − referencia; IC por semanas (1000 réplicas, semilla 0). "
            "La regla D65 se lee en valid; las filas original y alternativa "
            "informan sin veredicto."
        )
