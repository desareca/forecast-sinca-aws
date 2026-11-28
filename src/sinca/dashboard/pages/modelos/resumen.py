"""Página Resumen de Modelos: rmse_pond y tarjetas por campaña (design 5).

Solo grafica: los cálculos están en `dashboard/calc/model_summary.py`.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ... import filters, models
from ...calc import campaigns as calc_campaigns
from ...calc import model_summary
from ...data import data_dir

TITLE = "Resumen"
RANGO = "completo"

RESALTADO = "background-color: #166534; color: #ffffff; font-weight: 600"
SERIE_LABEL = {model_summary.PROMEDIO: "promedio"}
SERIE_DE = {etiqueta: serie for serie, etiqueta in SERIE_LABEL.items()}


def _num(valor) -> str:
    return "-" if pd.isna(valor) else f"{valor:.2f}"


def _celda(valor, desvio, k: int, promedio: bool) -> str:
    if pd.isna(valor):
        return "-"
    texto = f"{valor:.2f}"
    if not pd.isna(desvio):
        texto += f" ± {desvio:.2f}"
    if promedio:
        texto += f" ({k}/6)"
    return texto


def _tabla(resumen: pd.DataFrame, metrica: str) -> pd.DataFrame:
    """Filas por (tramo, campaña), columnas las 6 series y el promedio.

    Primero todas las filas del test y después las de valid, para que la tabla
    se lea igual con más modelos.
    """
    campanas = list(pd.unique(resumen["campana"]))
    series = list(model_summary.SERIES)
    filas: dict[tuple[str, str], list[str]] = {}
    for tramo in ("test", "valid"):
        for campana in campanas:
            part = resumen[resumen["campana"] == campana].set_index("serie")
            valores = []
            for serie in series:
                if serie not in part.index:
                    valores.append("-")
                    continue
                fila = part.loc[serie]
                es_promedio = serie == model_summary.PROMEDIO
                desvio = fila["sd"] if tramo == "valid" else float("nan")
                cuenta = fila["k_valid"] if tramo == "valid" else fila["k_test"]
                valores.append(_celda(fila[tramo], desvio, int(cuenta), es_promedio))
            filas[(tramo, campana)] = valores
    return pd.DataFrame(
        list(filas.values()),
        index=pd.MultiIndex.from_tuples(filas, names=["Tramo", "Campaña"]),
        columns=[SERIE_LABEL.get(serie, serie) for serie in series],
    )


def _resaltar(mejores: dict[tuple[str, str], str]):
    def estilo(fila: pd.Series) -> list[str]:
        tramo, campana = fila.name
        marcas = []
        for etiqueta in fila.index:
            serie = SERIE_DE.get(etiqueta, etiqueta)
            mejor = mejores.get((str(serie), str(tramo))) == str(campana)
            marcas.append(RESALTADO if mejor else "")
        return marcas

    return estilo


def _muestra(resumen: pd.DataFrame, metrica: str) -> None:
    display = _tabla(resumen, metrica)
    mejores = model_summary.mejor(resumen, metrica)
    st.dataframe(
        display.style.apply(_resaltar(mejores), axis=1),
        use_container_width=True,
    )


def _fila(resumen: pd.DataFrame, campana: str, serie: str = model_summary.PROMEDIO) -> pd.Series:
    rows = resumen[(resumen["campana"] == campana) & (resumen["serie"] == serie)]
    return rows.iloc[0]


def _referencia(campanas) -> str | None:
    persistencia = calc_campaigns.BASELINE[0]
    return persistencia if persistencia in set(campanas) else None


def _tarjetas(resumen: pd.DataFrame, campanas, estados: dict[str, str]) -> None:
    referencia = _referencia(campanas)
    columnas = st.columns(len(campanas))
    for columna, campana in zip(columnas, campanas):
        fila = _fila(resumen, campana)
        delta = (
            None
            if referencia is None or referencia == campana
            else model_summary.diferencia(resumen, campana, referencia)
        )
        columna.metric(
            campana,
            _num(fila["test"]),
            delta=None if delta is None else f"{delta:+.2f}",
            delta_color="inverse",
            help="`rmse_pond` del test (promedio de las series). La diferencia es contra la persistencia; negativo es mejor.",
        )
        columna.caption(
            f"{estados.get(campana, '-')} · valid {_num(fila['valid'])} ± {_num(fila['sd'])}"
        )


AYUDAS = {
    "rmse": "Raíz del error cuadrático medio; media de las 36 ventanas valid.",
    "mae": "Error absoluto medio; media de las ventanas.",
    "sesgo": "Media de (predicho − real); más cerca de 0 es mejor.",
    "rmse_picos": "`rmse` solo en las horas con real sobre el umbral ICAP 100.",
    "sesgo_picos": "Sesgo solo en las horas con pico; más cerca de 0 es mejor.",
}


def _grilla(tabla: pd.DataFrame) -> None:
    for metrica in ("rmse", "mae", "sesgo", "rmse_picos", "sesgo_picos"):
        titulo, ayuda = st.columns([0.96, 0.04], vertical_alignment="center")
        with titulo:
            with st.expander(metrica):
                _muestra(model_summary.resumen(tabla, metrica), metrica)
        with ayuda:
            st.markdown(":material/info:", help=AYUDAS[metrica])


def _icap(tabla: pd.DataFrame) -> None:
    out = model_summary.icap_resumen(tabla)
    campanas = list(pd.unique(out["campana"]))
    filas: dict[tuple[str, str], list[str]] = {}
    for campana in campanas:
        part = out[out["campana"] == campana].set_index("metrica")
        for tramo in model_summary.TRAMOS:
            valores = []
            for metrica in model_summary.ICAP_METRICAS:
                if metrica not in part.index:
                    valores.append("-")
                    continue
                fila = part.loc[metrica]
                desvio = fila["sd"] if metrica == "rmse" and tramo == "valid" else float("nan")
                valores.append(_celda(fila[tramo], desvio, 0, False))
            filas[(campana, tramo)] = valores
    if all(valor == "-" for valores in filas.values() for valor in valores):
        st.info("Sin `icap_zona`: falta alguna de las 6 series en la campaña.")
        return
    display = pd.DataFrame(filas, index=list(model_summary.ICAP_METRICAS))
    display.columns = pd.MultiIndex.from_tuples(display.columns, names=["Campaña", "Tramo"])
    st.dataframe(display, use_container_width=True)


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Qué modelo gana, en qué series y con qué estabilidad? Rango completo; "
        "horas comunes o todas las de cada campaña."
    )

    seleccion = filters.models_sidebar()
    if seleccion is None or not seleccion.campanas:
        return

    cargada = models.load_table(seleccion.campanas, seleccion.base)
    if cargada.error:
        st.error(cargada.error)
        return
    tabla = cargada.tabla
    estados = {item.nombre: item.estado for item in calc_campaigns.listar(data_dir()).campanas}

    st.subheader("Campañas")
    resumen_pond = model_summary.resumen(tabla, "rmse_pond")
    _tarjetas(resumen_pond, seleccion.campanas, estados)

    st.subheader("rmse_pond")
    st.caption(
        "Primero el test y después valid. Valid: media de las ventanas ± desviación "
        "muestral (ddof=1). En negrita, el mejor por columna y tramo."
    )
    _muestra(resumen_pond, "rmse_pond")

    st.subheader("Otras métricas")
    st.caption(
        "Mismo formato; en `sesgo` gana el más cercano a 0. En las métricas de "
        "picos, el paréntesis (k/6) cuenta las series con picos."
    )
    _grilla(tabla)

    st.subheader("ICAP_zona")
    st.caption(
        "`rmse` horario de la zona y episodios por día (`recall` y `precision`)."
    )
    _icap(tabla)
