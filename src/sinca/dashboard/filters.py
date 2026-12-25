"""Filtros del menú lateral del dashboard (design 4).

Cada página muestra los filtros que necesita: estación, contaminante y fechas
dentro del rango de la página. La barra lateral siempre muestra la fecha del
pull.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import streamlit as st

from ..ingest.config import STATIONS, TARGET_VARS, TIMEZONE
from ..train import partition
from . import models
from .calc import campaigns as calc_campaigns
from .calc import cobertura as calc_cobertura
from .calc import hp_modos
from .calc import linealidad as calc_linealidad
from .calc import modes
from .calc import visibles as calc_visibles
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

# Memoria de la selección de Modelos. Streamlit pierde el estado de los widgets
# al cambiar de página: grupo, modelos y calibración por modelo se dibujan con
# su valor tomado de estas claves, que sí sobreviven.
MEMORIA_GRUPO = "modelos_grupo_memoria"
MEMORIA_CAMPANAS = "modelos_campanas_memoria"
MEMORIA_CALIBRACION = "modelos_calibracion_memoria"

# Memoria de la selección de modelos de Calibración (entre sus 4 páginas).
MEMORIA_MODELOS_CAL = "calibracion_modelos_memoria"

# Memoria de la sección AE (iteración I16): el grupo y la campaña se recuerdan
# entre páginas; la Reconstrucción recuerda además sus campañas (I12).
MEMORIA_GRUPO_AE = "ae_grupo_memoria"
MEMORIA_CAMPANAS_AE = "ae_campanas_memoria"
MEMORIA_CAMPANA_AE = "ae_campana_memoria"


@dataclass(frozen=True)
class Seleccion:
    """Campañas y base elegidas en la barra lateral de Modelos."""

    campanas: tuple[str, ...]
    base: str


# Bandas que se ofrecen para elegir el modo; "otras" solo se ve en gráficos.
BANDAS_DMD: tuple[str, ...] = (modes.DIARIO, modes.SEMIDIARIO, modes.LENTO)


@dataclass(frozen=True)
class AeSeleccion:
    """Campañas AE elegidas en la barra lateral (design 9)."""

    campanas: tuple[str, ...]


@dataclass(frozen=True)
class CalibracionSeleccion:
    """Modelos elegidos en la barra lateral de Calibración."""

    modelos: tuple[str, ...]


@dataclass(frozen=True)
class DmdSeleccion:
    """Campaña, banda y modo elegidos en la barra lateral de Dinámica.

    `familia` y `semilla` son `None` si `modos.parquet` trae un solo valor;
    `ventana` solo la pide Espectro. En Koopman HP no hay familia y se suman
    `corte` y `momento`.
    """

    campana: str
    banda: str
    modo: int
    familia: str | None = None
    semilla: int | None = None
    ventana: str | None = None
    corte: int | None = None
    momento: str | None = None

    def filtrar(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Modos de la familia, semilla, corte y momento elegidos."""
        out = frame
        if self.familia is not None:
            out = out[out["familia"] == self.familia]
        if self.semilla is not None:
            out = out[out["semilla"] == int(self.semilla)]
        if self.corte is not None and "corte" in out.columns:
            out = out[out["corte"].astype(int) == int(self.corte)]
        if self.momento is not None and "momento" in out.columns:
            out = out[out["momento"].astype(str) == str(self.momento)]
        return out


@dataclass(frozen=True)
class LinealidadSeleccion:
    """Modelos, tramo, zona, variantes/versiones y semilla/corte."""

    campanas: tuple[str, ...]
    tramo: str
    zona: str
    variantes: tuple[str, ...] = ()
    versiones: tuple[str, ...] = ()
    semilla: int | None = None
    corte: int | None = None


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
    """Opción de cada grupo: su familia, sin fecha ni calibración."""
    return {
        grupo: calc_campaigns.etiqueta_grupo(directory, nombres, grupo)
        for grupo in calc_campaigns.grupos(directory, nombres)
    }


def opcion_campana(directory, nombre: str) -> str:
    """Texto de una campaña en el selector, con su descriptivo."""
    return calc_campaigns.opcion(
        nombre, calc_campaigns.carpeta(directory, nombre)
    )


def opcion_modelo(directory, modelo, calibracion: str | None = None) -> str:
    """Opción de un modelo visible: etiqueta y descriptivo."""
    etiqueta = (
        calc_visibles.etiqueta(modelo, calibracion)
        if modelo.con_selector
        else modelo.id
    )
    descripcion = calc_campaigns.descriptivo(modelo.carpeta)
    return " — ".join(part for part in (etiqueta, descripcion) if part)


def opcion_sin_calibracion(directory, nombre: str) -> str:
    """Opción solo con el nombre (`@x5` incluido) y el descriptivo."""
    etiqueta = calc_campaigns.nombre_corto(nombre)
    descripcion = calc_campaigns.descriptivo(
        calc_campaigns.carpeta(directory, nombre)
    )
    return " — ".join(part for part in (etiqueta, descripcion) if part)


def opcion_ae(directory, nombre: str) -> str:
    """Opción de AE o Koopman HP: nombre visible (`@x5`) y descriptivo."""
    return opcion_sin_calibracion(directory, nombre)


def fuera_sidebar(fuera) -> None:
    """Expander con las campañas excluidas de la sección y su motivo."""
    if not fuera:
        return
    with st.sidebar.expander(f"Fuera de esta sección ({len(fuera)})"):
        for item, motivo in fuera:
            nombre = item.id if hasattr(item, "id") else calc_campaigns.nombre_corto(
                item.nombre
            )
            st.caption(f"{nombre} — {motivo}")


AVISO_LOG_DMD = (
    "Campaña log1p: los modos y operadores están en espacio log1p y no se "
    "comparan con los de su homóloga."
)


def aviso_log_dmd(campana: str) -> None:
    """Aviso en la página (no solo en la barra) si la campaña es log1p (I14)."""
    if calc_campaigns.es_log(calc_campaigns.carpeta(data_dir(), campana)):
        st.warning(AVISO_LOG_DMD)


AVISO_KOOPMAN_SIN_PESO = (
    "Koopman HP no trae peso por serie ni Φ: sus campañas se ven en "
    "Espectro y Estabilidad."
)


def hay_koopman_hp(directory=None) -> bool:
    """Hay alguna campaña con `zona/hp_modos.parquet` en `data/training/`."""
    base = data_dir() if directory is None else directory
    training = Path(base) / calc_campaigns.TRAINING_DIR
    try:
        return any(
            (folder / calc_campaigns.ZONA_DIR / calc_campaigns.HP_MODOS_FILE).is_file()
            for folder in training.iterdir()
            if folder.is_dir()
        )
    except OSError:
        return False


def aviso_koopman_sin_peso() -> None:
    """Aviso de Energía y Familias: Koopman HP no trae peso ni Φ."""
    if hay_koopman_hp():
        st.caption(AVISO_KOOPMAN_SIN_PESO)


def _estado(state=None):
    """Estado de sesión de Streamlit, o el mapa que pase el test."""
    return st.session_state if state is None else state


def _default_grupo(grupo: str, visibles) -> list[str]:
    """Modelos con los que abre un grupo: el baseline en `Todos`, el grupo entero si no."""
    if grupo == calc_campaigns.TODOS:
        baseline = [
            calc_campaigns.nombre_corto(nombre)
            for nombre in calc_campaigns.BASELINE
        ]
        return [nombre for nombre in baseline if nombre in visibles]
    return list(visibles)


def toggle_modelo(clave: str, modelo_id: str, primero: bool = False) -> bool:
    """Desplegable de un modelo: abierto solo si el toggle está activo."""
    return bool(
        st.toggle(modelo_id, value=primero, key=f"{clave}_{modelo_id}")
    )


def campanas_previas(state, grupo: str, visibles) -> list[str]:
    """Campañas con las que se dibuja el multiselect (iteración I4).

    Si es el mismo grupo que la página anterior, vuelven las de la memoria
    recortadas a `visibles`; si el grupo es nuevo (o no hay memoria), el
    default del grupo.
    """
    state = _estado(state)
    if state.get(MEMORIA_GRUPO) != grupo:
        return _default_grupo(grupo, visibles)
    guardadas = state.get(MEMORIA_CAMPANAS)
    if guardadas is None:
        return _default_grupo(grupo, visibles)
    return [nombre for nombre in guardadas if nombre in visibles]


def memorizar(grupo: str, campanas) -> None:
    """Guarda la selección de Modelos, para la página siguiente."""
    state = _estado()
    state[MEMORIA_GRUPO] = grupo
    state[MEMORIA_CAMPANAS] = list(campanas)


def calibracion_previa(state, modelo_id: str) -> str:
    """Calibración guardada de un modelo (`sin calibrar` por defecto)."""
    state = _estado(state)
    guardadas = state.get(MEMORIA_CALIBRACION) or {}
    valor = guardadas.get(modelo_id)
    return (
        valor
        if valor in calc_visibles.CALIBRACIONES
        else calc_visibles.SIN_CALIBRAR
    )


def memorizar_calibracion(modelo_id: str, calibracion: str) -> None:
    """Guarda la calibración de un modelo para la página siguiente."""
    state = _estado()
    guardadas = dict(state.get(MEMORIA_CALIBRACION) or {})
    guardadas[modelo_id] = calibracion
    state[MEMORIA_CALIBRACION] = guardadas


def models_sidebar() -> Seleccion | None:
    """Selector global de Modelos: familia, visibles, calibración y horas.

    Sin modelos visibles devuelve `None`; sin ninguno elegido, devuelve la
    `Seleccion` vacía para que la página se detenga. Grupo, modelos y
    calibración por modelo se leen de la memoria, que sobrevive al cambio de
    página. Devuelve campañas `<carpeta>[@sufijo]`.
    """
    directory = data_dir()
    catalogo = calc_visibles.cargar(directory)
    modelos = list(catalogo.modelos)
    por_id = {modelo.id: modelo for modelo in modelos}
    with st.sidebar:
        st.subheader("Modelos")
        for aviso in catalogo.avisos:
            st.caption(aviso)
        if not modelos:
            st.info(
                "Sin modelos visibles en `data/training/`: revisa "
                "`config/dashboard-modelos.json`."
            )
            return None
        familias = [
            calc_campaigns.TODOS,
            *[
                familia
                for familia in calc_visibles.FAMILIAS_ORDEN
                if any(modelo.familia == familia for modelo in modelos)
            ],
        ]
        anterior = st.session_state.get(MEMORIA_GRUPO)
        indice = familias.index(anterior) if anterior in familias else 0
        grupo = st.selectbox(
            "Grupo",
            familias,
            index=indice,
            help="Familia del modelo.",
        )
        visibles = [
            modelo.id
            for modelo in modelos
            if grupo == calc_campaigns.TODOS or modelo.familia == grupo
        ]
        etiquetas = {
            modelo.id: opcion_modelo(
                directory,
                modelo,
                calibracion_previa(st.session_state, modelo.id),
            )
            for modelo in modelos
        }
        elegidos = st.multiselect(
            "Modelos",
            visibles,
            default=campanas_previas(st.session_state, grupo, visibles),
            format_func=etiquetas.get,
        )
        memorizar(grupo, elegidos)
        calibraciones: dict[str, str] = {}
        for modelo in (por_id[nombre] for nombre in elegidos if nombre in por_id):
            if not modelo.con_selector:
                continue
            previa = calibracion_previa(st.session_state, modelo.id)
            opciones = list(calc_visibles.CALIBRACIONES)
            calibracion = st.selectbox(
                f"Calibración · {modelo.id}",
                opciones,
                index=opciones.index(previa),
            )
            if calibracion != previa:
                memorizar_calibracion(modelo.id, calibracion)
                st.rerun()
            calibraciones[modelo.id] = calibracion
        etiqueta = st.radio(
            "Horas",
            list(HORAS),
            index=0,
            key="modelos_horas",
            help="Comunes compara solo las horas presentes en todas las campañas (D23).",
        )
    campanas = tuple(
        calc_visibles.clave(
            por_id[nombre], calibraciones.get(nombre, calc_visibles.SIN_CALIBRAR)
        )
        for nombre in elegidos
        if nombre in por_id
    )
    seleccion = Seleccion(campanas, HORAS[etiqueta])
    if not seleccion.campanas:
        st.info("Elige al menos un modelo en la barra lateral.")
    return seleccion


def modelos_calibracion_previos(state=None, disponibles=()) -> list[str]:
    """Modelos de Calibración recordados entre páginas; por defecto, todos."""
    state = _estado(state)
    guardados = state.get(MEMORIA_MODELOS_CAL)
    if guardados is None:
        return list(disponibles)
    return [modelo for modelo in guardados if modelo in set(disponibles)]


def calibracion_sidebar() -> CalibracionSeleccion | None:
    """Selector de Calibración: multiselect de los visibles con selector."""
    directory = data_dir()
    catalogo = calc_visibles.cargar(directory)
    disponibles = [
        modelo.id for modelo in catalogo.modelos if modelo.con_selector
    ]
    with st.sidebar:
        st.subheader("Calibración")
        for aviso in catalogo.avisos:
            st.caption(aviso)
        if not disponibles:
            st.info(
                "Sin modelos con selector en `config/dashboard-modelos.json`: "
                "revisa el archivo de visibles."
            )
            return None
        previos = modelos_calibracion_previos(st.session_state, disponibles)
        modelos = st.multiselect("Modelos", disponibles, default=previos)
        st.session_state[MEMORIA_MODELOS_CAL] = list(modelos)
    if not modelos:
        st.info("Elige al menos un modelo en la barra lateral.")
    return CalibracionSeleccion(tuple(modelos))


def _ventanas(frame: pd.DataFrame) -> list[str]:
    """Ventanas del frame, en el orden de la partición (las valid y después test)."""
    presentes = {str(name) for name in pd.unique(frame["ventana"])}
    orden = [*partition.windows(), partition.TEST_WINDOW]
    return [name for name in orden if name in presentes]


def _modos_maximos(frame: pd.DataFrame, banda: str) -> int:
    """Cuántos modos trae la banda, como máximo, en las ventanas del ajuste."""
    return modes.cuantos_modos(frame, banda)


def _opcionvalida(clave: str, opciones: list) -> None:
    """Borra el estado de un filtro si su valor ya no está en las opciones."""
    if st.session_state.get(clave) not in opciones:
        st.session_state.pop(clave, None)


def _dmd_sidebar_seleccion(
    campana: str,
    frame: pd.DataFrame,
    con_ventana: bool,
    *,
    prefijo: str,
    familia: str | None = None,
    semilla: int | None = None,
    corte: int | None = None,
    momento: str | None = None,
) -> DmdSeleccion:
    """Banda, modo y ventana de la campaña; claves propias del prefijo."""
    seleccion = DmdSeleccion(
        campana,
        BANDAS_DMD[0],
        1,
        familia,
        semilla,
        None,
        corte,
        momento,
    )
    frame = seleccion.filtrar(frame)
    _opcionvalida(f"{prefijo}_banda", list(BANDAS_DMD))
    banda = st.selectbox("Banda", list(BANDAS_DMD), key=f"{prefijo}_banda")
    posiciones = list(range(1, _modos_maximos(frame, banda) + 1))
    _opcionvalida(f"{prefijo}_modo", posiciones)
    modo = st.selectbox("Modo de la banda", posiciones, key=f"{prefijo}_modo")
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
            _opcionvalida(f"{prefijo}_ventana", ventanas)
            st.session_state.setdefault(f"{prefijo}_ventana", ventanas[defecto])
            ventana = st.selectbox("Ventana", ventanas, key=f"{prefijo}_ventana")
    return DmdSeleccion(
        campana,
        banda,
        int(modo),
        familia,
        semilla,
        ventana,
        corte,
        momento,
    )


def _redes_sidebar_seleccion(campana: str, frame: pd.DataFrame) -> DmdSeleccion:
    """Banda y modo leídos de `energia.parquet` (redes, semilla 0)."""
    presentes = set(frame["banda"].astype(str))
    bandas = [banda for banda in BANDAS_DMD if banda in presentes]
    if not bandas:
        bandas = [BANDAS_DMD[0]]
    _opcionvalida("redes_banda", bandas)
    if st.session_state.get("redes_banda") not in bandas:
        st.session_state["redes_banda"] = bandas[0]
    banda = st.selectbox("Banda", bandas, key="redes_banda")
    de_banda = frame[frame["banda"].astype(str) == banda]
    modos = sorted(int(valor) for valor in pd.unique(de_banda["modo"]))
    if not modos:
        modos = [1]
    _opcionvalida("redes_modo", modos)
    if st.session_state.get("redes_modo") not in modos:
        st.session_state["redes_modo"] = modos[0]
    modo = int(st.selectbox("Modo de la banda", modos, key="redes_modo"))
    if len(modos) == 1:
        st.caption("La banda trae un solo modo.")
    return DmdSeleccion(campana, banda, modo)


def dmd_sidebar(
    con_ventana: bool = False,
    con_modo: bool = True,
    seccion: str = calc_cobertura.DMD,
) -> DmdSeleccion | None:
    """Selector de Dinámica: una campaña, banda, modo y (opcional) ventana.

    La campaña sale de los modelos visibles (`@x5` es entrada propia, con el
    combo fijo de la campaña). Familia y semilla solo se ofrecen si
    `modos.parquet` trae más de un valor. Con `hp_modos.parquet` no hay familia
    y se ofrecen semilla, corte y momento (estos dos últimos solo si hay más
    de uno), abriendo en el corte final y su momento. Con `operadores.npz` de
    AE no hay familia, corte ni momento y sí semilla. Sin campañas aptas
    devuelve `None` y muestra un aviso. `con_modo=False` deja solo la campaña
    (página Familias) y devuelve la banda y el modo por defecto, que esa
    página no usa.
    """
    incluidas, fuera = calc_cobertura.seccion(seccion, data_dir())
    aptas = list(dict.fromkeys(calc_visibles.clave(item) for item in incluidas))
    with st.sidebar:
        st.subheader("Dinámica")
        if not aptas:
            if seccion == calc_cobertura.DINAMICA:
                mensaje = (
                    "Sin campañas de Dinámica en `data/training/`: faltan "
                    "`zona/modos.parquet`, `zona/hp_modos.parquet` y "
                    "`zona/operadores.npz` de AE."
                )
            else:
                mensaje = (
                    "Sin campañas DMD en `data/training/`: falta "
                    "`zona/modos.parquet`."
                )
            st.info(mensaje)
            fuera_sidebar(fuera)
            return None
        _opcionvalida("dmd_campana", aptas)
        etiquetas = _etiquetas_grupo(data_dir(), aptas)
        grupo = st.selectbox(
            "Grupo",
            list(etiquetas),
            format_func=etiquetas.get,
            key="dmd_grupo",
            help="Familia del modelo.",
        )
        visibles = calc_campaigns.en_grupo(data_dir(), aptas, grupo)
        _opcionvalida("dmd_campana", visibles)
        if visibles and st.session_state.get("dmd_campana") not in visibles:
            st.session_state["dmd_campana"] = visibles[0]
        campana = st.selectbox(
            "Campaña",
            visibles,
            key="dmd_campana",
            format_func=lambda nombre: opcion_sin_calibracion(
                data_dir(), nombre
            ),
        )
        fuera_sidebar(fuera)
        if seccion in (calc_cobertura.FAMILIAS, calc_cobertura.ENERGIA) and (
            models.es_redes(campana)
        ):
            if not con_modo:
                return DmdSeleccion(campana, BANDAS_DMD[0], 1)
            return _redes_sidebar_seleccion(
                campana, models.load_energia(campana)
            )
        if models.usa_hp_modos(campana):
            if not con_modo:
                return DmdSeleccion(campana, BANDAS_DMD[0], 1)
            raw = models.load_hp_modos(campana)
            semillas = sorted(int(value) for value in pd.unique(raw["semilla"]))
            _opcionvalida("hp_semilla", semillas)
            if semillas and st.session_state.get("hp_semilla") not in semillas:
                st.session_state["hp_semilla"] = semillas[0]
            semilla = int(st.selectbox("Semilla", semillas, key="hp_semilla"))
            cortes = (
                sorted(int(value) for value in pd.unique(raw["corte"]))
                if "corte" in raw.columns
                else []
            )
            if len(cortes) > 1:
                _opcionvalida("hp_corte", cortes)
                if st.session_state.get("hp_corte") not in cortes:
                    st.session_state["hp_corte"] = cortes[-1]
                corte = int(st.selectbox("Corte", cortes, key="hp_corte"))
            else:
                corte = cortes[0] if cortes else None
            base = (
                raw[raw["corte"].astype(int) == int(corte)]
                if corte is not None and "corte" in raw.columns
                else raw
            )
            momentos = (
                sorted(str(value) for value in pd.unique(raw["momento"]))
                if "momento" in raw.columns
                else []
            )
            if len(momentos) > 1:
                _opcionvalida("hp_momento", momentos)
                validos = (
                    sorted(str(value) for value in pd.unique(base["momento"]))
                    if "momento" in base.columns
                    else []
                )
                if validos and st.session_state.get("hp_momento") not in validos:
                    preferido = (
                        str(corte)
                        if corte is not None and str(corte) in validos
                        else validos[0]
                    )
                    st.session_state["hp_momento"] = preferido
                momento = st.selectbox("Momento", momentos, key="hp_momento")
            else:
                momento = momentos[0] if momentos else None
            frame = hp_modos.preparar(raw)
            return _dmd_sidebar_seleccion(
                campana,
                frame,
                con_ventana,
                prefijo="hp",
                semilla=semilla,
                corte=corte,
                momento=momento,
            )

        if models.usa_ae_operadores(campana):
            if not con_modo:
                return DmdSeleccion(campana, BANDAS_DMD[0], 1)
            frame = models.load_ae_modos(campana)
            semillas = (
                sorted(int(value) for value in pd.unique(frame["semilla"]))
                if "semilla" in frame.columns
                else []
            )
            _opcionvalida("ae_semilla", semillas)
            if semillas and st.session_state.get("ae_semilla") not in semillas:
                st.session_state["ae_semilla"] = semillas[0]
            semilla = (
                int(st.selectbox("Semilla", semillas, key="ae_semilla"))
                if semillas
                else None
            )
            return _dmd_sidebar_seleccion(
                campana,
                frame,
                con_ventana,
                prefijo="ae",
                semilla=semilla,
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
        return _dmd_sidebar_seleccion(
            campana,
            frame,
            con_ventana,
            prefijo="dmd",
            familia=familia,
            semilla=semilla,
        )


def linealidad_sidebar() -> LinealidadSeleccion | None:
    """Selector de Linealidad: modelos, tramo, zona, variante/versión y semilla.

    Modelos visibles con `hp_linealidad.parquet` (Koopman HP y AE; `@x5` es
    entrada propia con el combo fijo) o, en DMD/DMDc, presentes en
    `comparacion/rho-dmd-offline.parquet`. Admite varios modelos para
    superponer sus curvas ρ(k). Semilla y corte se ofrecen solo si hay más de
    un valor. Claves propias para no mezclarse con el resto de Dinámica.
    """
    incluidas, fuera = calc_cobertura.seccion(
        calc_cobertura.LINEALIDAD, data_dir()
    )
    aptas = list(dict.fromkeys(calc_visibles.clave(item) for item in incluidas))
    with st.sidebar:
        st.subheader("Dinámica")
        if not aptas:
            st.info(
                "Sin campañas de Linealidad en `data/training/`: falta "
                "`zona/hp_linealidad.parquet` o `rho-dmd-offline.parquet`."
            )
            fuera_sidebar(fuera)
            return None
        etiquetas = _etiquetas_grupo(data_dir(), aptas)
        _opcionvalida("lin_grupo", list(etiquetas))
        grupo = st.selectbox(
            "Grupo",
            list(etiquetas),
            format_func=etiquetas.get,
            key="lin_grupo",
            help="Familia del modelo.",
        )
        visibles = calc_campaigns.en_grupo(data_dir(), aptas, grupo)
        previos = st.session_state.get("lin_modelos")
        if previos is None:
            previos = list(visibles[:1])
        else:
            previos = [nombre for nombre in previos if nombre in visibles]
            if not previos:
                previos = list(visibles[:1])
        st.session_state["lin_modelos"] = previos
        modelos_sel = list(
            st.multiselect(
                "Modelos",
                visibles,
                key="lin_modelos",
                format_func=lambda nombre: opcion_sin_calibracion(
                    data_dir(), nombre
                ),
            )
        )
        fuera_sidebar(fuera)
        frames: dict[str, pd.DataFrame] = {}
        hp_frames: list[pd.DataFrame] = []
        dmd_frames: list[pd.DataFrame] = []
        for nombre in modelos_sel:
            if models.hay_hp_linealidad(nombre):
                frame = models.load_hp_linealidad(nombre)
                hp_frames.append(frame)
            else:
                frame = models.load_rho_dmd(nombre)
                dmd_frames.append(frame)
            frames[nombre] = frame
        todos = pd.concat(
            [frame for frame in frames.values() if frame is not None],
            ignore_index=True,
        ) if frames else pd.DataFrame()
        opciones_variante = (
            calc_linealidad.opciones_variante(pd.concat(hp_frames, ignore_index=True))
            if hp_frames
            else []
        )
        opciones_version = (
            calc_linealidad.opciones_version(pd.concat(dmd_frames, ignore_index=True))
            if dmd_frames
            else []
        )

        tramos = calc_linealidad.opciones_tramo(todos) or ["valid"]
        if st.session_state.get("lin_tramo") not in tramos:
            st.session_state["lin_tramo"] = (
                "valid" if "valid" in tramos else tramos[0]
            )
        tramo = st.selectbox("Tramo", tramos, key="lin_tramo")

        zonas = calc_linealidad.opciones_zona(todos) or ["gec"]
        if st.session_state.get("lin_zona") not in zonas:
            st.session_state["lin_zona"] = "gec" if "gec" in zonas else zonas[0]
        zona = st.selectbox("Zona", zonas, key="lin_zona")

        variantes: tuple[str, ...] = ()
        if opciones_variante:
            previas = st.session_state.get("lin_variantes")
            if previas is None:
                st.session_state["lin_variantes"] = list(opciones_variante)
            else:
                validas = [
                    item for item in previas if item in opciones_variante
                ]
                if validas != list(previas):
                    st.session_state["lin_variantes"] = validas or list(
                        opciones_variante
                    )
            variantes = tuple(
                st.multiselect(
                    "Variante", opciones_variante, key="lin_variantes"
                )
            )
        versiones: tuple[str, ...] = ()
        if opciones_version:
            previas = st.session_state.get("lin_versiones")
            if previas is None:
                st.session_state["lin_versiones"] = list(opciones_version)
            else:
                validas = [
                    item for item in previas if item in opciones_version
                ]
                if validas != list(previas):
                    st.session_state["lin_versiones"] = validas or list(
                        opciones_version
                    )
            versiones = tuple(
                st.multiselect(
                    "Versión", opciones_version, key="lin_versiones"
                )
            )

        hp_todos = (
            pd.concat(hp_frames, ignore_index=True) if hp_frames else pd.DataFrame()
        )
        semillas = calc_linealidad.opciones_semilla(hp_todos)
        semilla = None
        if len(semillas) > 1:
            if st.session_state.get("lin_semilla") not in semillas:
                st.session_state["lin_semilla"] = semillas[0]
            semilla = int(st.selectbox("Semilla", semillas, key="lin_semilla"))
        elif semillas:
            semilla = semillas[0]

        cortes = calc_linealidad.opciones_corte(hp_todos)
        corte = None
        if len(cortes) > 1:
            if st.session_state.get("lin_corte") not in cortes:
                st.session_state["lin_corte"] = cortes[-1]
            corte = int(st.selectbox("Corte", cortes, key="lin_corte"))
        elif cortes:
            corte = cortes[0]
    return LinealidadSeleccion(
        campanas=tuple(modelos_sel),
        tramo=tramo,
        zona=zona,
        variantes=variantes,
        versiones=versiones,
        semilla=semilla,
        corte=corte,
    )


def ae_sidebar(multiple: bool = False) -> AeSeleccion | None:
    """Selector de AE: grupo y campaña(s) con su descriptivo (design 7).

    Ofrece los visibles con `zona/hp_curvas.json` (AE y Koopman HP; `@x5` es
    entrada propia). Los demás quedan en "Fuera de esta sección" con
    `sin hp_curvas`. Reconstrucción pide varias (`multiple=True`) y abre con
    todas las del grupo; Entrenamiento y Configs, una.
    """
    incluidas, fuera = calc_cobertura.seccion(calc_cobertura.AE, data_dir())
    nombres = list(
        dict.fromkeys(calc_visibles.clave(item) for item in incluidas)
    )
    with st.sidebar:
        st.subheader("AE")
        if not nombres:
            st.info(
                "Sin campañas AE en `data/training/`: falta `zona/hp_curvas.json`."
            )
            fuera_sidebar(fuera)
            return None
        etiquetas = _etiquetas_grupo(data_dir(), nombres)
        opciones = list(etiquetas)
        anterior = st.session_state.get(MEMORIA_GRUPO_AE)
        indice = opciones.index(anterior) if anterior in opciones else 0
        grupo = st.selectbox(
            "Grupo",
            opciones,
            index=indice,
            format_func=etiquetas.get,
            help="Familia del modelo.",
        )
        cambio = st.session_state.get(MEMORIA_GRUPO_AE) != grupo
        st.session_state[MEMORIA_GRUPO_AE] = grupo
        visibles = calc_campaigns.en_grupo(data_dir(), nombres, grupo)
        if multiple:
            if cambio or st.session_state.get("ae_campanas") is None:
                guardadas = (
                    None
                    if cambio
                    else st.session_state.get(MEMORIA_CAMPANAS_AE)
                )
                if guardadas is None:
                    previas = list(visibles)
                else:
                    previas = [
                        nombre for nombre in guardadas if nombre in visibles
                    ]
                st.session_state["ae_campanas"] = previas
            campanas = st.multiselect(
                "Campañas",
                visibles,
                key="ae_campanas",
                format_func=lambda nombre: opcion_ae(data_dir(), nombre),
            )
            st.session_state[MEMORIA_CAMPANAS_AE] = list(campanas)
        else:
            if st.session_state.get("ae_campana") not in visibles:
                anterior_campana = st.session_state.get(MEMORIA_CAMPANA_AE)
                if anterior_campana not in visibles:
                    anterior_campana = visibles[0]
                st.session_state["ae_campana"] = anterior_campana
            campanas = [
                st.selectbox(
                    "Campaña",
                    visibles,
                    key="ae_campana",
                    format_func=lambda nombre: opcion_ae(data_dir(), nombre),
                )
            ]
            st.session_state[MEMORIA_CAMPANA_AE] = campanas[0]
        fuera_sidebar(fuera)
    return AeSeleccion(tuple(campanas))


def _tiene_diagnostico(directory, nombre: str) -> bool:
    """La campaña trae algún `diagnostico.json` en sus runs."""
    folder = calc_campaigns.carpeta(directory, nombre)
    try:
        return any(
            (path / "diagnostico.json").is_file()
            for path in folder.iterdir()
            if path.is_dir()
        )
    except OSError:
        return False


def diagnostico_sidebar():
    """Selector de Diagnóstico: grupo y una campaña visible.

    Oculta el selector global de modelos (multiselect, calibración y horas);
    queda un solo selector de campaña. Al cambiar de grupo, la campaña abre
    en una del grupo elegido (la primera con `diagnostico.json` si existe).
    """
    directory = data_dir()
    catalogo = calc_visibles.cargar(directory)
    modelos = list(catalogo.modelos)
    por_id = {modelo.id: modelo for modelo in modelos}
    with st.sidebar:
        st.subheader("Diagnóstico")
        for aviso in catalogo.avisos:
            st.caption(aviso)
        if not modelos:
            st.info(
                "Sin campañas visibles en `data/training/`: revisa "
                "`config/dashboard-modelos.json`."
            )
            return None
        familias = [
            calc_campaigns.TODOS,
            *[
                familia
                for familia in calc_visibles.FAMILIAS_ORDEN
                if any(modelo.familia == familia for modelo in modelos)
            ],
        ]
        anterior = st.session_state.get("diagnostico_grupo")
        indice = familias.index(anterior) if anterior in familias else 0
        grupo = st.selectbox(
            "Grupo",
            familias,
            index=indice,
            key="diagnostico_grupo",
            help="Familia del modelo.",
        )
        visibles = [
            modelo.id
            for modelo in modelos
            if grupo == calc_campaigns.TODOS or modelo.familia == grupo
        ]
        _opcionvalida("diagnostico_campana", visibles)
        if st.session_state.get("diagnostico_campana") not in visibles:
            con_diag = [
                modelo_id
                for modelo_id in visibles
                if _tiene_diagnostico(
                    directory, calc_visibles.clave(por_id[modelo_id])
                )
            ]
            st.session_state["diagnostico_campana"] = (
                con_diag[0] if con_diag else visibles[0]
            )
        modelo_id = st.selectbox(
            "Campaña",
            visibles,
            key="diagnostico_campana",
            format_func=lambda item: opcion_sin_calibracion(
                directory, calc_visibles.clave(por_id[item])
            ),
        )
        _, fuera = calc_cobertura.seccion(calc_cobertura.DIAGNOSTICO, directory)
        fuera_sidebar(fuera)
    return por_id[modelo_id]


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
