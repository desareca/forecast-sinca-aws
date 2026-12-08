"""Filtros del menú lateral del dashboard (design 4).

Cada página muestra los filtros que necesita: estación, contaminante y fechas
dentro del rango de la página. La barra lateral siempre muestra la fecha del
pull.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import streamlit as st

from ..ingest.config import STATIONS, TARGET_VARS, TIMEZONE
from ..train import partition
from . import models
from .calc import campaigns as calc_campaigns
from .calc import cobertura as calc_cobertura
from .calc import modes
from .data import data_dir, pull_info

POLLUTANT_LABELS = {"pm25": "MP2.5", "pm10": "MP10"}

# Etiquetas de las series de meteo del estado del DMD (`Nielol|pres`).
ESTACION_LABEL = {"Nielol": "Ñielol"}
VARIABLE_LABEL = {
    "pres": "presión",
    "temp": "temperatura",
    "wspd": "viento",
    "rhum": "humedad",
    "glob": "radiación",
}


def meteo_label(serie: str) -> str:
    """Nombre legible de una serie del estado: `Nielol|pres` → `Ñielol · presión`."""
    if "|" not in serie:
        return serie
    estacion, variable = serie.split("|", 1)
    estacion = ESTACION_LABEL.get(estacion, estacion)
    return f"{estacion} · {VARIABLE_LABEL.get(variable, variable)}"

# Base de horas de la sección Modelos (design 3).
HORAS = {"Comunes (horas comunes)": "comunes", "Todas las horas": "todas"}

# Filtros de Modelos y sus copias de memoria (iteración I4). Streamlit borra el
# estado de un widget que no se dibuja: al cambiar de página se pierde la
# selección. La copia vive en una clave propia, que sí sobrevive.
CLAVE_GRUPO = "modelos_grupo"
CLAVE_CAMPANAS = "modelos_campanas"
MEMORIA_GRUPO = "modelos_grupo_memoria"
MEMORIA_CAMPANAS = "modelos_campanas_memoria"


@dataclass(frozen=True)
class Seleccion:
    """Campañas y base elegidas en la barra lateral de Modelos."""

    campanas: tuple[str, ...]
    base: str


# Bandas que se ofrecen para elegir el modo; "otras" solo se ve en gráficos.
BANDAS_DMD: tuple[str, ...] = (modes.DIARIO, modes.SEMIDIARIO, modes.LENTO)


@dataclass(frozen=True)
class DmdSeleccion:
    """Campaña, banda y modo elegidos en la barra lateral de DMD.

    `familia` y `semilla` son `None` si `modos.parquet` trae un solo valor;
    `ventana` solo la pide Espectro.
    """

    campana: str
    banda: str
    modo: int
    familia: str | None = None
    semilla: int | None = None
    ventana: str | None = None

    def filtrar(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Modos de la familia y semilla elegidas (todas si son únicas)."""
        out = frame
        if self.familia is not None:
            out = out[out["familia"] == self.familia]
        if self.semilla is not None:
            out = out[out["semilla"] == int(self.semilla)]
        return out


# Sin scipy no hay Kendall; ver `calc/relations.py`.
CORRELATION_METHODS = {"Pearson": "pearson", "Spearman": "spearman"}


def sidebar_header() -> None:
    """Título y marca del pull en la barra lateral."""
    with st.sidebar:
        st.title("SINCA Temuco")
        info = pull_info()
        if info.get("pulled_at"):
            fecha = str(info["pulled_at"])[:10]
            st.caption(f"Datos: pull {fecha} · {info.get('files', 0)} archivos")
        else:
            st.caption("Datos: sin pull local (.pull.json)")


def station_select(options: list[str] | None = None, key: str = "estacion") -> str:
    return st.sidebar.selectbox(
        "Estación", list(options or STATIONS), key=key
    )


def pollutant_select(options: list[str] | None = None, key: str = "contaminante") -> str:
    return st.sidebar.selectbox(
        "Contaminante",
        list(options or TARGET_VARS),
        format_func=lambda pollutant: POLLUTANT_LABELS.get(pollutant, pollutant),
        key=key,
    )


def correlation_select(key: str = "correlacion") -> str:
    """Tipo de correlación para la página (`pearson` o `spearman`)."""
    label = st.sidebar.selectbox(
        "Correlación",
        list(CORRELATION_METHODS),
        key=key,
        help="Spearman es el rango: menos sensible a valores extremos.",
    )
    return CORRELATION_METHODS[label]


def _etiquetas_grupo(directory, nombres) -> dict[str, str]:
    """Opción corta de cada grupo: la fecha y cuántas campañas trae (I6).

    El detalle por familia va en un texto bajo el selector.
    """
    return {
        grupo: (
            grupo
            if grupo == calc_campaigns.TODOS
            else f"{grupo} · {len(calc_campaigns.en_grupo(nombres, grupo))}"
        )
        for grupo in calc_campaigns.grupos(nombres)
    }


def opcion_campana(directory, nombre: str) -> str:
    """Texto de una campaña en el selector, con su descriptivo."""
    return calc_campaigns.opcion(
        nombre, calc_campaigns.carpeta(directory, nombre)
    )


def fuera_sidebar(fuera) -> None:
    """Expander con las campañas excluidas de la sección y su motivo."""
    if not fuera:
        return
    with st.sidebar.expander(f"Fuera de esta sección ({len(fuera)})"):
        for campana, motivo in fuera:
            st.caption(f"{calc_campaigns.nombre_corto(campana.nombre)} — {motivo}")


def _estado(state=None):
    """Estado de sesión de Streamlit, o el mapa que pase el test."""
    return st.session_state if state is None else state


def recordado(clave: str, memoria: str, opciones, state=None) -> None:
    """Repone un filtro de Modelos que el cambio de página dejó sin valor.

    Si el widget ya tiene valor, no toca nada. Si no, lo trae de `memoria`: el
    grupo si sigue en `opciones` y las campañas recortadas a las de `opciones`.
    """
    state = _estado(state)
    if clave in state:
        return
    guardado = state.get(memoria)
    if guardado is None:
        return
    if clave == CLAVE_CAMPANAS:
        state[clave] = [nombre for nombre in guardado if nombre in opciones]
    elif guardado in opciones:
        state[clave] = guardado


def memorizar(clave: str, memoria: str, state=None) -> None:
    """Guarda el valor del filtro en su copia, para la página siguiente."""
    state = _estado(state)
    if clave not in state:
        return
    valor = state[clave]
    state[memoria] = valor if clave == CLAVE_GRUPO else list(valor)


def models_sidebar() -> Seleccion | None:
    """Selector global de Modelos: grupo, campañas y horas comunes o todas.

    Sin campañas importadas devuelve `None`; sin ninguna seleccionada,
    devuelve la `Seleccion` vacía para que la página se detenga.
    """
    inventario = calc_campaigns.listar(data_dir())
    nombres = [item.nombre for item in inventario.campanas]
    with st.sidebar:
        st.subheader("Modelos")
        if not nombres:
            st.info(
                "Sin campañas importadas en `data/training/`. "
                "Corre `scripts/import_run.py <campaña>`."
            )
            return None
        etiquetas = _etiquetas_grupo(data_dir(), nombres)
        recordado(CLAVE_GRUPO, MEMORIA_GRUPO, list(etiquetas))
        grupo = st.selectbox(
            "Grupo",
            list(etiquetas),
            format_func=etiquetas.get,
            key=CLAVE_GRUPO,
            help="Fecha de creación de la campaña; hoy coincide con el change.",
        )
        detalle = calc_campaigns.familias(data_dir(), nombres, grupo)
        if detalle:
            st.caption(detalle)
        visibles = calc_campaigns.en_grupo(nombres, grupo)
        if st.session_state.get("modelos_grupo_previo") != grupo:
            st.session_state[CLAVE_CAMPANAS] = (
                calc_campaigns.baseline_existentes(visibles)
                if grupo == calc_campaigns.TODOS
                else visibles
            )
            st.session_state["modelos_grupo_previo"] = grupo
        recordado(CLAVE_CAMPANAS, MEMORIA_CAMPANAS, visibles)
        campanas = st.multiselect(
            "Campañas",
            visibles,
            key=CLAVE_CAMPANAS,
            format_func=lambda nombre: opcion_campana(data_dir(), nombre),
        )
        memorizar(CLAVE_GRUPO, MEMORIA_GRUPO)
        memorizar(CLAVE_CAMPANAS, MEMORIA_CAMPANAS)
        etiqueta = st.radio(
            "Horas",
            list(HORAS),
            key="modelos_horas",
            help="Comunes compara solo las horas presentes en todas las campañas (D23).",
        )
        for aviso in inventario.avisos:
            st.caption(aviso)
    seleccion = Seleccion(tuple(campanas), HORAS[etiqueta])
    if not seleccion.campanas:
        st.info("Elige al menos una campaña en la barra lateral.")
    return seleccion


def _ventanas(frame: pd.DataFrame) -> list[str]:
    """Ventanas del frame, en el orden de la partición (las valid y después test)."""
    presentes = {str(name) for name in pd.unique(frame["ventana"])}
    orden = [*partition.windows(), partition.TEST_WINDOW]
    return [name for name in orden if name in presentes]


def _modos_maximos(frame: pd.DataFrame, banda: str) -> int:
    """Cuántos modos trae la banda, como máximo, en las ventanas del ajuste."""
    ajuste = frame[frame["replica"] == 0]
    cuenta = 0
    for ventana in _ventanas(ajuste):
        fila = ajuste[ajuste["ventana"] == ventana]
        cuenta = max(cuenta, len(modes.modos_banda(fila, banda)))
    return max(cuenta, 1)


def _opcionvalida(clave: str, opciones: list) -> None:
    """Borra el estado de un filtro si su valor ya no está en las opciones."""
    if st.session_state.get(clave) not in opciones:
        st.session_state.pop(clave, None)


def dmd_sidebar(
    con_ventana: bool = False, con_modo: bool = True
) -> DmdSeleccion | None:
    """Selector de DMD: una campaña, banda, modo y (opcional) ventana.

    Familia y semilla solo se ofrecen si `modos.parquet` trae más de un valor.
    Sin campañas aptas devuelve `None` y muestra un aviso. `con_modo=False`
    deja solo la campaña (página Familias) y devuelve la banda y el modo por
    defecto, que esa página no usa.
    """
    incluidas, fuera = calc_cobertura.seccion(calc_cobertura.DMD, data_dir())
    aptas = [item.nombre for item in incluidas]
    with st.sidebar:
        st.subheader("DMD")
        if not aptas:
            st.info(
                "Sin campañas DMD en `data/training/`: falta `zona/modos.parquet`."
            )
            fuera_sidebar(fuera)
            return None
        _opcionvalida("dmd_campana", aptas)
        etiquetas = _etiquetas_grupo(data_dir(), aptas)
        grupo = st.selectbox(
            "Grupo",
            list(etiquetas),
            format_func=etiquetas.get,
            key="dmd_grupo",
            help="Fecha de creación de la campaña; hoy coincide con el change.",
        )
        detalle = calc_campaigns.familias(data_dir(), aptas, grupo)
        if detalle:
            st.caption(detalle)
        visibles = calc_campaigns.en_grupo(aptas, grupo)
        _opcionvalida("dmd_campana", visibles)
        campana = st.selectbox(
            "Campaña",
            visibles,
            key="dmd_campana",
            format_func=lambda nombre: opcion_campana(data_dir(), nombre),
        )
        fuera_sidebar(fuera)
        if calc_campaigns.es_log(
            data_dir() / calc_campaigns.TRAINING_DIR / campana
        ):
            st.warning(
                "Campaña log1p: los modos y operadores están en espacio log1p "
                "y no se comparan con los de su homóloga."
            )
        frame = models.load_modos(campana)
        if not con_modo:
            return DmdSeleccion(campana, BANDAS_DMD[0], 1)

        familias = sorted(str(value) for value in pd.unique(frame["familia"]))
        if len(familias) > 1:
            _opcionvalida("dmd_familia", familias)
            familia = st.selectbox("Familia", familias, key="dmd_familia")
        else:
            familia = familias[0] if familias else None
        semillas = sorted(int(value) for value in pd.unique(frame["semilla"]))
        if len(semillas) > 1:
            _opcionvalida("dmd_semilla", semillas)
            semilla = st.selectbox("Semilla", semillas, key="dmd_semilla")
        else:
            semilla = semillas[0] if semillas else None

        seleccion = DmdSeleccion(campana, BANDAS_DMD[0], 1, familia, semilla)
        frame = seleccion.filtrar(frame)

        _opcionvalida("dmd_banda", list(BANDAS_DMD))
        banda = st.selectbox("Banda", list(BANDAS_DMD), key="dmd_banda")
        posiciones = list(range(1, _modos_maximos(frame, banda) + 1))
        _opcionvalida("dmd_modo", posiciones)
        modo = st.selectbox("Modo de la banda", posiciones, key="dmd_modo")
        if len(posiciones) == 1:
            st.caption("La banda trae un solo modo.")

        ventana = None
        if con_ventana:
            ventanas = _ventanas(frame)
            if ventanas:
                defecto = (
                    ventanas.index(partition.TEST_WINDOW)
                    if partition.TEST_WINDOW in ventanas
                    else len(ventanas) - 1
                )
                _opcionvalida("dmd_ventana", ventanas)
                st.session_state.setdefault("dmd_ventana", ventanas[defecto])
                ventana = st.selectbox("Ventana", ventanas, key="dmd_ventana")
    return DmdSeleccion(campana, banda, int(modo), familia, semilla, ventana)


def date_range(timestamps: pd.Series, key: str = "fechas"):
    """Rango de fechas del menú, acotado a los datos de la página.

    Devuelve `(inicio, fin)` como timestamps de Santiago con el fin exclusivo,
    o `None` si no hay datos.
    """
    values = pd.to_datetime(pd.Series(timestamps)).dropna()
    if values.empty:
        return None
    low, high = values.min().date(), values.max().date()
    selection = st.sidebar.date_input(
        "Fechas",
        value=(low, high),
        min_value=low,
        max_value=high,
        key=key,
    )
    if isinstance(selection, (tuple, list)) and len(selection) == 2:
        start, end = selection
    else:
        start = end = selection
    return (
        pd.Timestamp(start, tz=TIMEZONE),
        pd.Timestamp(end, tz=TIMEZONE) + pd.Timedelta(days=1),
    )
