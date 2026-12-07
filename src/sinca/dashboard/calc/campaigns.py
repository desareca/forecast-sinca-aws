"""Campañas disponibles para la sección Modelos (design 2).

Puro y sin streamlit: recibe la carpeta de datos y devuelve las campañas que
pueden mostrarse. Entra una carpeta de `training/` si tiene `metricas.parquet`
y `resumen.json`, no está descartada (campaña o algún run, D24) y su estado no
es `FALLIDA`.

El estado se lee de `resumen.json` o, si falta, se deriva de `corridas`.
`resumen.json` está doble codificado en las campañas reales: se decodifica
mientras el resultado sea un string (el origen no se corrige en este change).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from ...train import descartes

TRAINING_DIR = "training"
METRICAS_FILE = "metricas.parquet"
RESUMEN_FILE = "resumen.json"

# Artefactos del run multiserie `zona` que necesita la sección DMD.
ZONA_DIR = "zona"
PARAMS_FILE = "params.json"
MODOS_FILE = "modos.parquet"
TEMPORADA_FILE = "modos_temporada.parquet"
CONFIGS_FILE = "configs.json"
OPERADORES_FILE = "operadores.npz"
METEO_TEST_FILE = "meteo_test.parquet"

# Ventana del modelo final; su `U` da la dimensión del estado.
VENTANA_TEST = "test"
# Retardos de la meteo en el estado de 011 (D38).
METEO_RETARDOS = 24

COMPLETA = "COMPLETA"
PARCIAL = "PARCIAL"
FALLIDA = "FALLIDA"
ESTADOS: tuple[str, ...] = (COMPLETA, PARCIAL, FALLIDA)

# Grupos de campañas: la fecha de creación que va en el nombre (`-AAAAMMDD-HHMM`),
# que hoy coincide con el change que las lanzó. `TODOS` es la opción sin filtro.
TODOS = "Todos"
SIN_FECHA = "sin fecha"
_FECHA = re.compile(r"-(\d{8})-\d{4}$")

# Descripción legible de cada grupo, escrita a mano: hoy cada fecha corresponde
# a un change. Sin descripción, el selector muestra solo la fecha.
DESCRIPCIONES: dict[str, str] = {
    "2026-11-27": "006 baseline · persistencia",
    "2026-11-28": "006 baseline · LightGBM",
    "2026-11-29": "009 DMD",
    "2026-12-02": "011 DMD con entradas",
}

# Campañas del baseline (D8), preseleccionadas si existen.
BASELINE: tuple[str, ...] = (
    "persistencia-20261127-2352",
    "lightgbm-a-20261128-1127",
    "lightgbm-b-20261128-1128",
)

SUCCEEDED = "SUCCEEDED"


@dataclass(frozen=True)
class Campana:
    """Campaña que puede aparecer en el selector."""

    nombre: str
    estado: str
    corridas: tuple[dict, ...] = ()


@dataclass(frozen=True)
class Inventario:
    """Campañas disponibles y avisos de las que quedaron fuera."""

    campanas: tuple[Campana, ...] = ()
    avisos: tuple[str, ...] = ()


@dataclass(frozen=True)
class ZonaInfo:
    """Entradas, `h` y dimensión del estado de una campaña DMD.

    Lo que `zona/params.json` dejó de 011; las campañas de 009 no traen
    `entradas` y equivalen a `entradas = ()`. Las de 011 no traen `espacio` ni
    `retardos_meteo` (`base` y 24).
    """

    entradas: tuple[str, ...] = ()
    h: int = 0
    dim_estado: int = 0
    meteo: tuple[str, ...] = ()
    control: tuple[str, ...] = ()
    espacio: str = "base"
    retardos_meteo: int = METEO_RETARDOS


def resumen_doc(folder: str | Path) -> dict | None:
    """Documento de `resumen.json`, o `None` si falta o no es legible.

    Acepta el doble codificado (un string JSON que contiene el documento).
    """
    path = Path(folder) / RESUMEN_FILE
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        while isinstance(doc, str):
            doc = json.loads(doc)
    except (OSError, json.JSONDecodeError):
        return None
    return doc if isinstance(doc, dict) else None


def estado(doc: dict) -> str:
    """`estado` del resumen o, si falta, derivado de las corridas."""
    value = str(doc.get("estado") or "").upper()
    if value in ESTADOS:
        return value

    corridas = doc.get("corridas") or []
    states = [
        str(item.get("estado") or "").upper()
        for item in corridas
        if isinstance(item, dict)
    ]
    if states and all(state == SUCCEEDED for state in states):
        return COMPLETA
    if not any(state == SUCCEEDED for state in states):
        return FALLIDA
    return PARCIAL


def _descartada(folder: Path) -> bool:
    """Descartada la campaña o algún run (D24): queda fuera del selector."""
    try:
        doc = descartes.load(folder)
    except (OSError, json.JSONDecodeError):
        return False
    return descartes.campana_descartada(doc) or bool(descartes.runs_descartados(doc))


def _params_doc(folder: Path) -> dict:
    """Documento de `zona/params.json`; `{}` si falta o no es legible."""
    path = Path(folder) / ZONA_DIR / PARAMS_FILE
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _lista(doc: dict, campo: str) -> tuple[str, ...]:
    """Campo de `params.json` como tupla de strings; vacío si no es lista."""
    valor = doc.get(campo)
    if not isinstance(valor, list):
        return ()
    return tuple(str(item) for item in valor)


def _dimension_u(folder: Path) -> int:
    """Filas de `U` de la ventana `test`; 0 si `operadores.npz` no está."""
    import numpy as np

    path = Path(folder) / ZONA_DIR / OPERADORES_FILE
    try:
        with np.load(path) as data:
            return int(data[f"{VENTANA_TEST}_U"].shape[0])
    except (OSError, KeyError, ValueError):
        return 0


def zona_info(folder: str | Path) -> ZonaInfo:
    """Entradas, `h` y dimensión del estado desde `zona/params.json`.

    Sin `entradas` (009) vale `()`. Sin `h` en `elegida`, se deduce de `U`: el
    bloque de MP es `6·h` y, con meteo, `24` retardos por serie. Archivo ausente
    o ilegible: los valores de 009. `dim_estado` ausente, `6·h`.
    """
    folder = Path(folder)
    doc = _params_doc(folder)
    entradas = _lista(doc, "entradas")
    meteo = _lista(doc, "meteo")
    control = _lista(doc, "control")
    espacio = str(doc.get("espacio") or "base")
    retardos = doc.get("retardos_meteo")
    retardos = int(retardos) if isinstance(retardos, (int, float)) else METEO_RETARDOS
    elegida = doc.get("elegida") if isinstance(doc.get("elegida"), dict) else {}
    h = elegida.get("h") if isinstance(elegida, dict) else None
    if h is None:
        dimension = _dimension_u(folder)
        if dimension:
            retardos_h = retardos * len(meteo) if "meteo" in entradas else 0
            h = (dimension - retardos_h) // 6
    h = int(h) if h is not None else 0
    dim_estado = doc.get("dim_estado")
    dim_estado = int(dim_estado) if isinstance(dim_estado, (int, float)) else 6 * h
    return ZonaInfo(
        entradas=entradas,
        h=h,
        dim_estado=dim_estado,
        meteo=meteo,
        control=control,
        espacio=espacio,
        retardos_meteo=retardos,
    )


def listar(directory: str | Path) -> Inventario:
    """Campañas de `<directory>/training/` que pueden mostrarse."""
    root = Path(directory) / TRAINING_DIR
    if not root.is_dir():
        return Inventario()

    campanas: list[Campana] = []
    avisos: list[str] = []
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        if not (folder / METRICAS_FILE).is_file():
            continue
        if not (folder / RESUMEN_FILE).is_file():
            continue
        doc = resumen_doc(folder)
        if doc is None:
            avisos.append(f"{folder.name}: {RESUMEN_FILE} ilegible; queda fuera")
            continue
        if _descartada(folder):
            continue
        state = estado(doc)
        if state == FALLIDA:
            continue
        campanas.append(
            Campana(
                nombre=folder.name,
                estado=state,
                corridas=tuple(doc.get("corridas") or ()),
            )
        )
    return Inventario(tuple(campanas), tuple(avisos))


def _es_log(folder: Path) -> bool:
    """`zona/params.json` con `params.transformacion = "log1p"` (design 9)."""
    params = _params_doc(folder).get("params")
    return isinstance(params, dict) and params.get("transformacion") == "log1p"


def listar_dmd(directory: str | Path, archivo: str = MODOS_FILE) -> Inventario:
    """Campañas de `listar` que además traen `zona/<archivo>`.

    Las páginas DMD piden `modos.parquet`; la pestaña DMD de Diagnóstico,
    `operadores.npz`. `listar` (Modelos) no filtra. Una campaña con
    `params.transformacion = "log1p"` queda fuera: Σ SHAP + media ya no es
    `y_pred` con `expm1`.
    """
    inventario = listar(directory)
    root = Path(directory) / TRAINING_DIR
    aptas = tuple(
        campana
        for campana in inventario.campanas
        if (root / campana.nombre / ZONA_DIR / archivo).is_file()
        and not _es_log(root / campana.nombre)
    )
    return Inventario(aptas, inventario.avisos)


def baseline_existentes(nombres) -> list[str]:
    """Las campañas del baseline presentes en `nombres`, en su orden."""
    disponibles = set(nombres)
    return [nombre for nombre in BASELINE if nombre in disponibles]


def grupo(nombre: str) -> str:
    """Grupo de una campaña: la fecha del nombre (`2026-12-02`).

    Sin sufijo `-AAAAMMDD-HHMM` queda en `sin fecha`.
    """
    match = _FECHA.search(str(nombre))
    if match is None:
        return SIN_FECHA
    fecha = match.group(1)
    return f"{fecha[:4]}-{fecha[4:6]}-{fecha[6:]}"


def grupos(nombres) -> list[str]:
    """Grupos presentes, para el selector: `Todos`, las fechas y `sin fecha`."""
    presentes = {grupo(nombre) for nombre in nombres}
    return [
        TODOS,
        *sorted(presentes - {SIN_FECHA}),
        *([SIN_FECHA] if SIN_FECHA in presentes else []),
    ]


def en_grupo(nombres, seleccion: str) -> list[str]:
    """Campañas del grupo elegido, en su orden; `Todos` no filtra."""
    if seleccion == TODOS:
        return list(nombres)
    return [nombre for nombre in nombres if grupo(nombre) == seleccion]


def etiqueta(seleccion: str) -> str:
    """Texto del selector: `2026-12-02 · 011 DMD con entradas`."""
    descripcion = DESCRIPCIONES.get(seleccion)
    return f"{seleccion} · {descripcion}" if descripcion else seleccion
