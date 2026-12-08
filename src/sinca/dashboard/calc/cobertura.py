"""Cobertura de cada sección del dashboard (design 2).

Cada sección tiene una regla que dice si una campaña le corresponde (`None`) o
el motivo de exclusión en una línea. La partición es completa: toda campaña no
descartada y no `FALLIDA` (lo que ya filtra `campaigns.listar`) cae en las
incluidas o en las excluidas.
"""
from __future__ import annotations

from pathlib import Path

from . import campaigns as calc_campaigns

MODELOS = "modelos"
DMD = "dmd"
DIAGNOSTICO = "diagnostico"
AE = "ae"

SECCIONES: tuple[str, ...] = (MODELOS, DMD, DIAGNOSTICO, AE)

MOTIVO_LOG = "log1p: Σ SHAP + media ≠ y_pred (expm1)"
MOTIVO_SIN_MODOS = "sin modos DMD: modelo {modelo}"
MOTIVO_SIN_OPERADORES = "sin operadores"
MOTIVO_NO_AE = "no es AE"


def motivo(seccion: str, folder: str | Path) -> str | None:
    """Motivo de exclusión de `folder` en `seccion`, o `None` si le toca."""
    if seccion not in SECCIONES:
        raise ValueError(f"sección desconocida: {seccion!r}")
    folder = Path(folder)
    zona = folder / calc_campaigns.ZONA_DIR
    modelo = calc_campaigns.modelo(folder) or "desconocido"

    if seccion == MODELOS:
        return None
    if seccion == DMD:
        if (zona / calc_campaigns.MODOS_FILE).is_file():
            return None
        return MOTIVO_SIN_MODOS.format(modelo=modelo)
    if seccion == DIAGNOSTICO:
        if calc_campaigns.es_log(folder):
            return MOTIVO_LOG
        if not (zona / calc_campaigns.OPERADORES_FILE).is_file():
            return MOTIVO_SIN_OPERADORES
        return None
    # AE
    if modelo == "ae_dmd" and (zona / "reconstruccion.parquet").is_file():
        return None
    return MOTIVO_NO_AE


def cobertura(
    seccion: str, folders
) -> tuple[tuple[Path, ...], tuple[tuple[Path, str], ...]]:
    """Reparte `folders` en incluidas y excluidas (con motivo), sin repetidas."""
    incluidas: list[Path] = []
    excluidas: list[tuple[Path, str]] = []
    vistas: set[Path] = set()
    for folder in folders:
        path = Path(folder)
        clave = path.resolve() if path.exists() else path
        if clave in vistas:
            continue
        vistas.add(clave)
        razon = motivo(seccion, path)
        if razon is None:
            incluidas.append(path)
        else:
            excluidas.append((path, razon))
    return tuple(incluidas), tuple(excluidas)


def seccion(nombre: str, directory: str | Path):
    """Campañas incluidas y excluidas de una sección, como `Campana`."""
    from .campaigns import TRAINING_DIR, listar

    inventario = listar(directory)
    root = Path(directory) / TRAINING_DIR
    folders = [root / item.nombre for item in inventario.campanas]
    incluidas, excluidas = cobertura(nombre, folders)
    incluidas_set = set(incluidas)
    motivos = dict(excluidas)
    campanas = tuple(
        item for item in inventario.campanas if root / item.nombre in incluidas_set
    )
    fuera = tuple(
        (item, motivos[root / item.nombre])
        for item in inventario.campanas
        if root / item.nombre in motivos
    )
    return campanas, fuera
