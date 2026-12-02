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
from dataclasses import dataclass
from pathlib import Path

from ...train import descartes

TRAINING_DIR = "training"
METRICAS_FILE = "metricas.parquet"
RESUMEN_FILE = "resumen.json"

# Artefactos del run multiserie `zona` que necesita la sección DMD.
ZONA_DIR = "zona"
MODOS_FILE = "modos.parquet"
TEMPORADA_FILE = "modos_temporada.parquet"
CONFIGS_FILE = "configs.json"
OPERADORES_FILE = "operadores.npz"

COMPLETA = "COMPLETA"
PARCIAL = "PARCIAL"
FALLIDA = "FALLIDA"
ESTADOS: tuple[str, ...] = (COMPLETA, PARCIAL, FALLIDA)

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


def _usa_meteo(folder: Path) -> bool:
    """`True` si `zona/params.json` trae `meteo` en `entradas` (D38, design 9).

    Sin `entradas`, sin archivo o ilegible la campaña se mantiene.
    """
    path = Path(folder) / ZONA_DIR / "params.json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(doc, dict):
        return False
    entradas = doc.get("entradas")
    return isinstance(entradas, list) and "meteo" in entradas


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


def listar_dmd(directory: str | Path, archivo: str = MODOS_FILE) -> Inventario:
    """Campañas de `listar` que además traen `zona/<archivo>` y no usan meteo.

    Las páginas DMD piden `modos.parquet`; la pestaña DMD de Diagnóstico,
    `operadores.npz`. Las campañas con meteo en el estado quedan fuera (design
    9): el estado no es de 6·h y `B` no se lee todavía. `listar` (Modelos) no
    filtra.
    """
    inventario = listar(directory)
    root = Path(directory) / TRAINING_DIR
    aptas = tuple(
        campana
        for campana in inventario.campanas
        if (root / campana.nombre / ZONA_DIR / archivo).is_file()
        and not _usa_meteo(root / campana.nombre)
    )
    return Inventario(aptas, inventario.avisos)


def baseline_existentes(nombres) -> list[str]:
    """Las campañas del baseline presentes en `nombres`, en su orden."""
    disponibles = set(nombres)
    return [nombre for nombre in BASELINE if nombre in disponibles]
