"""Página Época y nivel de Modelos: GEC, niveles y combinación (design 4-6).

Solo grafica: el reparto GEC sale de `models.load_gec`, y los niveles y la
combinación de `dashboard/calc/nivel.py` y `dashboard/calc/combinacion.py`.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ... import filters, models
from ...calc import campaigns as calc_campaigns
from ...calc import combinacion, nivel
from ....train import aggregate, compare, config, gec

TITLE = "Época y nivel"
RANGO = "completo"

UNIDADES = {"µg/m³": "sesgo", "% del real": "sesgo_pct"}
EPISODIOS = ("tp", "fp", "fn", "tn", "dias")


def _num(valor, decimales: int = 2) -> str:
    return "–" if pd.isna(valor) else f"{valor:.{decimales}f}"


def _gec_metrica(metrica: str, valor) -> str:
    return _num(valor, 0 if metrica in EPISODIOS else 2)


def _tabla_zonas(tabla: pd.DataFrame, tramo: str) -> pd.DataFrame:
    """Campañas en las filas; zona y métrica en las columnas, para un tramo."""
    block = tabla[tabla["tramo"] == tramo]
    if block.empty:
        return pd.DataFrame()
    display = block.pivot(index="campana", columns=["zona", "metrica"], values="valor")
    columnas = [
        (zona, metrica)
        for zona in gec.ZONAS
        for metrica in (*gec.METRICAS_SERIE, *gec.METRICAS_EPISODIO)
        if (zona, metrica) in display.columns
    ]
    display = display.reindex(columns=pd.MultiIndex.from_tuples(columnas, names=["Zona", "Métrica"]))
    for columna in display.columns:
        display[columna] = display[columna].map(
            lambda valor, m=columna[1]: _gec_metrica(m, valor)
        )
    display.index.name = "Campaña"
    return display


def _gec(cargada: models.Gec, cortos: dict[str, str]) -> None:
    st.subheader("GEC y fuera de GEC")
    st.caption(
        "Por campaña, zona y tramo: métricas de las series (media de las 6 con "
        "valor) y la clasificación del `ICAP_zona` por día. Sobre las horas comunes "
        "de la selección (con una sola campaña, todas sus horas). GEC = 1 abr a 15 "
        "sep por hora local."
    )
    if cargada.error:
        st.error(cargada.error)
        return
    for aviso in cargada.avisos:
        st.caption(aviso)
    if cargada.tabla.empty:
        st.info("Sin horas para repartir entre GEC y fuera de GEC.")
        return
    tabla = calc_campaigns.renombrar(cargada.tabla, cortos)
    for tramo in gec.TRAMOS:
        display = _tabla_zonas(tabla, tramo)
        if display.empty:
            continue
        st.subheader(tramo, divider=True)
        st.dataframe(display, use_container_width=True)
    st.caption(
        "El `n` de las métricas de serie es la cantidad de series y el de las de "
        "episodio, los días del tramo."
    )


def _celda_nivel(fila: pd.Series, unidad: str) -> str:
    if pd.isna(fila["valor"]):
        return "–"
    texto = f"{fila['valor']:.2f}"
    if unidad == "% del real":
        texto += " %"
    return f"{texto} ({int(fila['series'])}/6 · n {int(fila['n'])})"


def _tabla_nivel(
    tabla: pd.DataFrame, tramo: str, metrica: str, unidad: str
) -> pd.DataFrame:
    """Campañas en las filas y niveles en las columnas, para un tramo."""
    block = tabla[(tabla["tramo"] == tramo) & (tabla["metrica"] == metrica)]
    if block.empty:
        return pd.DataFrame()
    campanas = list(dict.fromkeys(block["campana"]))
    part = block.set_index(["campana", "nivel"])
    datos = {
        campana: [
            _celda_nivel(part.loc[(campana, nombre)], unidad)
            if (campana, nombre) in part.index
            else "–"
            for nombre in nivel.NIVELES
        ]
        for campana in campanas
    }
    display = pd.DataFrame.from_dict(
        datos, orient="index", columns=list(nivel.NIVELES)
    )
    display.index.name = "Campaña"
    return display


def _nivel(por_campana: dict[str, pd.DataFrame], unidad: str) -> None:
    st.subheader("Nivel de concentración")
    st.warning(
        "El nivel se asigna con el valor real, no con el predicho: en los niveles "
        "altos el sesgo sale negativo aun sin sesgo del modelo (regresión a la "
        "media). Sirve para comparar modelos entre sí, no como medida absoluta."
    )
    st.caption(
        "Sesgo (ŷ − y) por nivel = 100 × y / umbral (MP2.5 50, MP10 150). El valor "
        "es la media de las series con valor; `(k/6 · n horas)`."
    )
    metrica = UNIDADES[unidad]
    tabla = nivel.tabla(por_campana)
    if tabla.empty:
        st.info("Sin horas del tramo test para repartir por nivel.")
        return
    for tramo in nivel.TRAMOS:
        display = _tabla_nivel(tabla, tramo, metrica, unidad)
        if display.empty:
            continue
        st.subheader(tramo, divider=True)
        st.dataframe(display, use_container_width=True)
    st.caption(
        "`valid` junta las 36 ventanas; `ref` recorta el test al período de "
        "referencia (2026-07-01 a 2026-10-04)."
    )


def _tabla_compare(tabla: pd.DataFrame, tramo: str) -> pd.DataFrame:
    """Campañas en las filas; media de las series con valor por métrica."""
    ventana = aggregate.MEDIA if tramo == "valid" else aggregate.TEST_WINDOW
    block = tabla[
        (tabla["tramo"] == tramo)
        & (tabla["ventana"] == ventana)
        & tabla["serie"].isin(config.ALL_SERIES)
    ]
    if block.empty:
        return pd.DataFrame()
    display = block.groupby(["campana", "metrica"])["valor"].mean().unstack()
    display = display.reindex(columns=list(compare.METRICAS_MD))
    for metrica in compare.METRICAS_MD:
        if metrica in display.columns:
            display[metrica] = display[metrica].map(_num)
    display.index.name = "Modelo"
    display.columns.name = "Métrica"
    return display


def _combinacion(seleccion: filters.Seleccion) -> None:
    st.subheader("Combinación por época")
    st.warning(
        "Elegir el par mirando el test contamina la comparación: la regla por época "
        "(GEC por fecha) se fija antes y se concluye con el test (D50/D52)."
    )
    nombres = list(seleccion.campanas)
    for clave in ("epoca_combinacion_a", "epoca_combinacion_b"):
        if st.session_state.get(clave) not in nombres:
            st.session_state.pop(clave, None)
    col_a, col_b = st.columns(2)
    a = col_a.selectbox(
        "A (en GEC)",
        nombres,
        index=0,
        key="epoca_combinacion_a",
        format_func=lambda nombre: filters.opcion_campana(models.data_dir(), nombre),
    )
    b = col_b.selectbox(
        "B (fuera de GEC)",
        nombres,
        index=len(nombres) - 1,
        key="epoca_combinacion_b",
        format_func=lambda nombre: filters.opcion_campana(models.data_dir(), nombre),
    )

    cargadas = models.load_predictions((a, b), compare.TODAS)
    if cargadas.error:
        st.error(cargadas.error)
        return
    out = combinacion.tabla(cargadas.por_campana[a], cargadas.por_campana[b])
    if out.error:
        st.error(out.error)
        return
    st.caption(
        f"Combinada: `y_pred` de A en GEC (1 abr–15 sep, hora local) y de B fuera, "
        f"sobre las {out.comunes} horas comunes de A y B. A y B solas se evalúan "
        "sobre esas mismas horas."
    )
    for tramo in gec.TRAMOS:
        series = _tabla_compare(out.tabla, tramo)
        zonas = _tabla_zonas(out.gec, tramo)
        if series.empty and zonas.empty:
            continue
        st.subheader(tramo, divider=True)
        col_series, col_zonas = st.columns(2)
        with col_series:
            st.caption("Métricas (media de las series con valor)")
            if series.empty:
                st.info("Sin horas en el tramo.")
            else:
                st.dataframe(series, use_container_width=True)
        with col_zonas:
            st.caption("GEC / fuera de GEC")
            if zonas.empty:
                st.info("Sin horas en el tramo.")
            else:
                st.dataframe(zonas, use_container_width=True)


def render() -> None:
    st.title(TITLE)
    st.caption(
        "¿Conviene otro modelo según la época o el nivel de contaminación? ¿Y si se "
        "combinan dos? Rango completo; horas comunes o todas."
    )

    seleccion = filters.models_sidebar()
    if seleccion is None or not seleccion.campanas:
        return
    filters.mostrar_notas_modelos(seleccion.campanas)

    cargadas = models.load_predictions(seleccion.campanas, seleccion.base)
    if cargadas.error:
        st.error(cargadas.error)
        return
    if seleccion.base == compare.COMUNES and len(seleccion.campanas) > 1:
        st.caption("Horas comunes: solo las horas presentes en todas las campañas.")

    cortos = calc_campaigns.etiquetas_tabla(seleccion.campanas, models.data_dir())
    por_campana = {
        cortos.get(str(nombre), str(nombre)): frame
        for nombre, frame in cargadas.por_campana.items()
    }

    tab_gec, tab_nivel, tab_combinacion = st.tabs(
        ["GEC y fuera de GEC", "Nivel de concentración", "Combinación"]
    )
    with tab_gec:
        _gec(models.load_gec(seleccion.campanas), cortos)
    with tab_nivel:
        unidad = st.radio(
            "Sesgo",
            list(UNIDADES),
            horizontal=True,
            key="epoca_nivel_unidad",
            help="En µg/m³ por defecto; el % es Σ(ŷ − y) / Σy × 100.",
        )
        _nivel(por_campana, unidad)
    with tab_combinacion:
        _combinacion(seleccion)
