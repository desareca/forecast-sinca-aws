"""Página Diagnóstico de Modelos: importancia, excluidas y configuraciones.

Solo grafica: los cálculos están en `dashboard/calc/diagnostics.py`.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ... import filters, models
from ...calc import atribucion
from ...calc import campaigns as calc_campaigns
from ...calc import cobertura as calc_cobertura
from ...calc import diagnostics, dmd_shap, precalc
from ...calc import visibles as calc_visibles
from ...data import data_dir
from ....train import config

TITLE = "Diagnóstico"
RANGO = "completo"

CLAVE_DMD = "diagnostico_dmd_campana"
SIN_DMD = "Sin campañas DMD con `zona/operadores.npz` en `data/training/`."
SIN_REDES = "La pestaña Redes aplica a los modelos `rl-khp-*` y `rl-ae-*`."

# Etiquetas de las series de MP; las de meteo salen de `filters.meteo_label`.
SERIE_LABEL = {
    serie: f"{estacion} {filters.POLLUTANT_LABELS.get(pollutant, pollutant)}"
    for serie, (estacion, pollutant) in config.SERIES.items()
}
SERIE_DE = {label: serie for serie, label in SERIE_LABEL.items()}


def _filtro(series) -> str:
    etiquetas = [SERIE_LABEL.get(serie, serie) for serie in series]
    etiqueta = st.sidebar.selectbox("Serie", etiquetas, key="diagnostico_serie")
    return SERIE_DE.get(etiqueta, etiqueta)


def _importancia(por_campana: dict, serie: str) -> None:
    out = diagnostics.importancia(por_campana, serie)
    if out.empty:
        return
    st.subheader("Importancia de variables")
    st.caption(
        "Ganancia normalizada a % dentro de cada campaña y serie (suma 100). "
        "Campañas lado a lado, de mayor a menor promedio."
    )
    st.dataframe(out.round(1), use_container_width=True)


def _excluidas(por_campana: dict, serie: str) -> None:
    out = diagnostics.excluidas(por_campana, serie)
    if out.empty:
        return
    st.subheader("Features excluidas")
    st.caption("Cobertura (%) de las variables que quedaron fuera del modelo.")
    st.dataframe((out * 100).round(1), use_container_width=True)


def _configuraciones(por_campana: dict, serie: str) -> None:
    out = diagnostics.configuraciones(por_campana, serie)
    if out.empty:
        return
    st.subheader("Configuraciones")
    st.caption(
        "Ordenadas por puntaje (menor = mejor); la elegida va marcada."
    )
    st.dataframe(
        out.assign(puntaje=out["puntaje"].round(2)),
        use_container_width=True,
        hide_index=True,
    )


def _lightgbm(modelo) -> None:
    st.caption(
        "En qué se apoya el modelo y qué configuraciones probó? Solo campañas "
        "con `diagnostico.json` y solo los bloques que trae cada una. Rango completo."
    )
    if modelo is None:
        return

    nombre = modelo.carpeta.name
    cargados = models.load_diagnostics([nombre])
    por_campana = (
        {modelo.id: cargados[nombre]} if nombre in cargados else {}
    )
    campanas = diagnostics.campanas_con_diagnostico(por_campana)
    if not campanas:
        st.info(
            "La campaña elegida no tiene `diagnostico.json` en algún run. "
            "La persistencia no lo genera."
        )
        return

    series = diagnostics.series(por_campana)
    if not series:
        st.info("Sin series con diagnóstico en la campaña elegida.")
        return
    serie = _filtro(series)

    _importancia(por_campana, serie)
    _excluidas(por_campana, serie)
    _configuraciones(por_campana, serie)


def _label(serie: str) -> str:
    if "|" in serie:
        return filters.meteo_label(serie)
    return SERIE_LABEL.get(serie, serie)


def _lista(items) -> str:
    """Enumeración en castellano: `a, b y c`."""
    items = [str(item) for item in items]
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + " y " + items[-1]


def _heatmap(tabla: pd.DataFrame, entradas: list[str]) -> None:
    salidas = list(dict.fromkeys(tabla["salida"]))
    matriz = (
        tabla.pivot(index="salida", columns="entrada", values="pct")
        .reindex(index=salidas, columns=entradas)
        .fillna(0.0)
    )
    fig = go.Figure(
        go.Heatmap(
            z=matriz.to_numpy(dtype=float),
            x=[_label(entrada) for entrada in entradas],
            y=[_label(salida) for salida in salidas],
            colorscale="Blues",
            colorbar=dict(title="%"),
            hovertemplate=(
                "Salida %{y}<br>Entrada %{x}<br>%{z:.1f} %<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        height=420,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(title="Serie de entrada", tickangle=-30),
        yaxis=dict(title="Salida"),
    )
    st.plotly_chart(fig, use_container_width=True)


def _retardos(tabla: pd.DataFrame) -> None:
    retardos = list(dict.fromkeys(tabla["retardo"]))
    fig = go.Figure()
    for salida in dict.fromkeys(tabla["salida"]):
        de_salida = tabla[tabla["salida"] == salida].set_index("retardo")
        fig.add_bar(
            x=retardos,
            y=[float(de_salida["pct"].get(retardo, 0.0)) for retardo in retardos],
            name=_label(salida),
        )
    fig.update_layout(
        barmode="group",
        height=420,
        margin=dict(l=0, r=0, t=10, b=0),
        xaxis=dict(title="Retardo (h)"),
        yaxis=dict(title="% del aporte de la salida"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)


PROPIA_ETIQUETAS = {
    "salida": "Salida",
    "propia": "µg/m³ propia",
    "otras": "µg/m³ otras",
    "pct_propia": "% propia",
    "pct_otras": "% otras",
}


def _propias(tabla: pd.DataFrame) -> None:
    out = dmd_shap.propia_vs_otras(tabla)
    out = out.assign(salida=[_label(salida) for salida in out["salida"]])
    out = out.rename(columns=PROPIA_ETIQUETAS)[list(PROPIA_ETIQUETAS.values())]
    st.dataframe(out.round(1), use_container_width=True, hide_index=True)


TIPO_LABEL = {
    dmd_shap.TIPO_MP: "MP",
    dmd_shap.TIPO_METEO: "meteo",
    dmd_shap.TIPO_CALENDARIO: "calendario",
}


def _reparto(tabla: pd.DataFrame) -> str:
    """Caption con el reparto del aporte por tipo de entrada y la base `c` = 0."""
    partes = dmd_shap.reparto(tabla)
    detalle = ", ".join(
        f"{TIPO_LABEL.get(tipo, tipo)} {partes[tipo]:.0f} %" for tipo in partes.index
    )
    return (
        f"Reparto del aporte absoluto medio: {detalle}. "
        "El calendario es relativo a `c` = 0 (media del train de la ventana)."
    )


def _dmd(modelo) -> None:
    if modelo is None:
        return
    if modelo.familia not in ("DMD", "DMDc"):
        st.info(f"{modelo.id}: {calc_cobertura.MOTIVO_NO_DMD}.")
        return
    razon = calc_cobertura.motivo(calc_cobertura.DIAGNOSTICO, modelo)
    if razon is not None:
        st.info(f"{modelo.id}: {razon}.")
        return
    campana = modelo.carpeta.name

    if not models.avisar_precalc(campana, (precalc.SHAP_FILE,)):
        return
    try:
        shap = models.load_shap(campana)
    except ValueError as exc:
        st.error(f"Sin SHAP del test: {exc}")
        return
    if shap.shap.size == 0:
        st.info("La ventana `test` no tiene horas usables para el SHAP.")
        return
    tabla = dmd_shap.aportes(shap)
    entradas = list(dict.fromkeys(tabla["entrada"]))
    retardos_mp = list(dict.fromkeys(dmd_shap.por_retardo(tabla)["retardo"]))

    st.subheader("Aporte por salida y serie de entrada")
    _heatmap(dmd_shap.por_entrada(tabla), entradas)
    st.caption(
        "Aporte absoluto medio (% dentro de cada salida, sumando los retardos), "
        "sobre las horas del test. Las series de MP van primero; después, las "
        "de meteo y las columnas de calendario."
    )

    st.subheader("Aporte por grupo de retardo")
    _retardos(dmd_shap.por_retardo(tabla))
    st.caption(
        "Solo MP. Cada salida reparte su aporte entre "
        + _lista(retardos_mp)
        + "; el % es sobre el total de la salida (con meteo o calendario, MP "
        "suma menos de 100)."
    )

    st.subheader("Serie propia frente a las otras cinco")
    _propias(tabla)
    st.caption(
        f"Solo MP: SHAP exacto por grupo serie × retardo sobre el test "
        f"({len(shap.horas)} horas); LightGBM mide ganancia por variable y por serie."
    )
    st.caption(_reparto(tabla))


def _horas_texto(horas: int) -> str:
    """Horas con punto de miles: `6482` → `6.482`."""
    return f"{int(horas):,}".replace(",", ".")


def _caption_redes(meta: dict) -> str:
    """Caption del método de la atribución de redes."""
    pasos = int(meta.get("pasos", atribucion.PASOS))
    semillas = meta.get("semillas") or atribucion.SEMILLAS
    horas = _horas_texto(int(meta.get("horas", 0)))
    return (
        f"{atribucion.METODO.capitalize()}, {pasos} pasos, base "
        "`x = 0, c = 0` (media del train); "
        f"media de {len(semillas)} semillas; test ({horas} h)."
    )


def _tabla_atribucion(tabla: pd.DataFrame) -> None:
    """Tabla de `atribucion.parquet` con las columnas de `dmd_shap`."""
    st.subheader("Tabla de aportes por salida, entrada y retardo")
    redondeada = tabla.copy()
    if "valor" in redondeada.columns:
        redondeada["valor"] = redondeada["valor"].astype(float).round(3)
    if "pct" in redondeada.columns:
        redondeada["pct"] = redondeada["pct"].astype(float).round(1)
    st.dataframe(redondeada, use_container_width=True, hide_index=True)


def _redes(modelo) -> None:
    if modelo is None:
        return
    if modelo.familia not in ("Koopman", "AE"):
        st.info(f"{modelo.id}: {SIN_REDES}")
        return
    razon = calc_cobertura.motivo(calc_cobertura.DIAGNOSTICO, modelo)
    if razon is not None:
        st.info(f"{modelo.id}: {razon}.")
        return
    clave = calc_visibles.clave(modelo, calc_visibles.SIN_CALIBRAR)

    if not models.avisar_precalc(clave, atribucion.ARCHIVOS):
        return
    tabla = models.load_atribucion(clave)
    meta = models.load_atribucion_meta(clave)
    if tabla.empty:
        st.info("La ventana `test` no tiene horas usables para la atribución.")
        return

    st.caption(_caption_redes(meta))
    entradas = list(dict.fromkeys(tabla["entrada"]))
    retardos_mp = list(dict.fromkeys(dmd_shap.por_retardo(tabla)["retardo"]))
    horas = int(meta.get("horas", 0))

    st.subheader("Aporte por salida y serie de entrada")
    _heatmap(dmd_shap.por_entrada(tabla), entradas)
    st.caption(
        "Aporte absoluto medio (% dentro de cada salida, sumando los retardos), "
        "sobre las horas del test. Las series de MP van primero; después, las "
        "de meteo y las columnas de calendario."
    )

    st.subheader("Aporte por grupo de retardo")
    _retardos(dmd_shap.por_retardo(tabla))
    st.caption(
        "Solo MP. Cada salida reparte su aporte entre "
        + _lista(retardos_mp)
        + "; el % es sobre el total de la salida (con meteo o calendario, MP "
        "suma menos de 100)."
    )

    st.subheader("Serie propia frente a las otras cinco")
    _propias(tabla)
    st.caption(
        f"Solo MP: gradientes integrados por grupo serie × retardo sobre el "
        f"test ({horas} horas); LightGBM mide ganancia por variable y por serie."
    )
    st.caption(_reparto(tabla))
    _tabla_atribucion(tabla)


def render() -> None:
    st.title(TITLE)
    modelo = filters.diagnostico_sidebar()
    lightgbm, dmd, redes = st.tabs(["LightGBM", "DMD", "Redes"])
    with lightgbm:
        _lightgbm(modelo)
    with dmd:
        _dmd(modelo)
    with redes:
        _redes(modelo)
