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
    """Filas por campaña, columnas (tramo, serie).

    Primero el test y después valid en las columnas, para que la tabla se lea
    igual con más modelos.
    """
    campanas = list(pd.unique(resumen["campana"]))
    series = list(model_summary.SERIES)
    filas: dict[str, dict[tuple[str, str], str]] = {}
    columnas: list[tuple[str, str]] = []
    for campana in campanas:
        part = resumen[resumen["campana"] == campana].set_index("serie")
        valores: dict[tuple[str, str], str] = {}
        for tramo in ("test", "valid"):
            for serie in series:
                columna = (tramo, SERIE_LABEL.get(serie, serie))
                if columna not in columnas:
                    columnas.append(columna)
                if serie not in part.index:
                    valores[columna] = "-"
                    continue
                fila = part.loc[serie]
                es_promedio = serie == model_summary.PROMEDIO
                desvio = fila["sd"] if tramo == "valid" else float("nan")
                cuenta = fila["k_valid"] if tramo == "valid" else fila["k_test"]
                valores[columna] = _celda(fila[tramo], desvio, int(cuenta), es_promedio)
        filas[campana] = valores
    return pd.DataFrame(
        list(filas.values()),
        index=pd.Index(filas, name="Campaña"),
        columns=pd.MultiIndex.from_tuples(columnas, names=["Tramo", "Serie"]),
    )


def _resaltar(mejores: dict[tuple[str, str], str]):
    def estilo(fila: pd.Series) -> list[str]:
        campana = fila.name
        marcas = []
        for tramo, etiqueta in fila.index:
            serie = SERIE_DE.get(etiqueta, etiqueta)
            mejor = mejores.get((str(serie), str(tramo))) == str(campana)
            marcas.append(RESALTADO if mejor else "")
        return marcas

    return estilo


# Ancho fijo de la columna de campaña: el nombre entra completo.
ANCHO_CAMPANA = 280


def _muestra(resumen: pd.DataFrame, metrica: str) -> None:
    display = _tabla(resumen, metrica)
    mejores = model_summary.mejor(resumen, metrica)
    st.dataframe(
        display.style.apply(_resaltar(mejores), axis=1),
        use_container_width=True,
        column_config={
            "_index": st.column_config.TextColumn(
                "Campaña", width=ANCHO_CAMPANA
            )
        },
    )


def _fila(resumen: pd.DataFrame, campana: str, serie: str = model_summary.PROMEDIO) -> pd.Series:
    rows = resumen[(resumen["campana"] == campana) & (resumen["serie"] == serie)]
    return rows.iloc[0]


def _referencia(campanas, cortos) -> str | None:
    persistencia = cortos.get(calc_campaigns.BASELINE[0], calc_campaigns.BASELINE[0])
    return persistencia if persistencia in set(campanas) else None


# Ancho máximo de una tarjeta: las que no caben pasan a la fila siguiente (I11).
TARJETAS_POR_FILA = 4


def _bloques(items, tamano: int = TARJETAS_POR_FILA) -> list[list]:
    """Parte `items` en filas de hasta `tamano` elementos."""
    return [list(items[pos : pos + tamano]) for pos in range(0, len(items), tamano)]


def _tarjeta(
    columna, resumen: pd.DataFrame, campana: str, referencia: str | None, estados: dict[str, str]
) -> None:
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


def _tarjetas(resumen: pd.DataFrame, campanas, estados: dict[str, str], cortos) -> None:
    referencia = _referencia(campanas, cortos)
    for bloque in _bloques(campanas):
        # Ancho fijo: la última fila queda alineada a la izquierda (I11).
        columnas = st.columns(TARJETAS_POR_FILA)
        for columna, campana in zip(columnas, bloque):
            _tarjeta(columna, resumen, campana, referencia, estados)


def _grilla(tabla: pd.DataFrame) -> None:
    for metrica in ("rmse", "mae", "sesgo", "rmse_picos", "sesgo_picos"):
        with st.expander(metrica):
            _muestra(model_summary.resumen(tabla, metrica), metrica)


def _celda_icap(metrica: str, valor, desvio) -> str:
    if pd.isna(valor):
        return "-"
    if metrica in ("fn", "fp"):
        return str(int(round(float(valor))))
    texto = f"{float(valor):.2f}"
    if not pd.isna(desvio):
        texto += f" ± {float(desvio):.2f}"
    return texto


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
                valores.append(_celda_icap(metrica, fila[tramo], desvio))
            filas[(campana, tramo)] = valores
    if all(valor == "-" for valores in filas.values() for valor in valores):
        st.info("Sin `icap_zona`: falta alguna de las 6 series en la campaña.")
        return
    display = pd.DataFrame(
        list(filas.values()),
        index=pd.MultiIndex.from_tuples(filas, names=["Campaña", "Tramo"]),
        columns=list(model_summary.ICAP_METRICAS),
    ).reset_index()
    st.dataframe(display, use_container_width=True, hide_index=True)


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
    cortos = calc_campaigns.etiquetas_tabla(seleccion.campanas, models.data_dir())
    tabla = calc_campaigns.renombrar(cargada.tabla, cortos)
    campanas = [cortos.get(nombre, nombre) for nombre in seleccion.campanas]
    estados_base = {
        item.nombre: item.estado
        for item in calc_campaigns.listar(data_dir()).campanas
    }
    estados = {
        cortos.get(nombre, nombre): estados_base.get(
            calc_campaigns.base_campana(nombre), "-"
        )
        for nombre in seleccion.campanas
    }

    st.subheader("Campañas")
    resumen_pond = model_summary.resumen(tabla, "rmse_pond")
    _tarjetas(resumen_pond, campanas, estados, cortos)

    st.subheader("rmse_pond")
    st.caption(
        "Campañas en las filas; primero el test y después valid en las columnas. "
        "Valid: media de las ventanas ± desviación muestral (ddof=1). En negrita, "
        "el mejor por columna y tramo."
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
