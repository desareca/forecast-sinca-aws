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
DINAMICA = "dinamica"
LINEALIDAD = "linealidad"
DIAGNOSTICO = "diagnostico"
AE = "ae"

SECCIONES: tuple[str, ...] = (
    MODELOS,
    DMD,
    DINAMICA,
    LINEALIDAD,
    DIAGNOSTICO,
    AE,
)

MOTIVO_LOG = "log1p: Σ SHAP + media ≠ y_pred (expm1)"
MOTIVO_SIN_MODOS = "sin modos DMD: modelo {modelo}"
MOTIVO_SIN_MODOS_HP = "sin modos Koopman HP: modelo {modelo}"
MOTIVO_SIN_HP_LINEALIDAD = "sin hp_linealidad: modelo {modelo}"
MOTIVO_SIN_OPERADORES = "sin operadores"
MOTIVO_NO_AE = "no es AE"
MOTIVO_ALTERNA = "variante @bc: entra solo en Modelos"
MOTIVO_CONTROL = "control de calibración"
MOTIVO_ALTERNA_CALIBRADA = "alternativa @bc de calibrada: va en Calibración"


def motivo(
    seccion: str,
    folder: str | Path,
    alterna: bool | None = None,
    sufijo: str | None = None,
) -> str | None:
    """Motivo de exclusión de `folder` en `seccion`, o `None` si le toca."""
    if seccion not in SECCIONES:
        raise ValueError(f"sección desconocida: {seccion!r}")
    folder = Path(folder)
    if sufijo is None and alterna:
        sufijo = calc_campaigns.sufijo_alterna(folder.name) or "bc"
    if alterna is None:
        sufijo = sufijo or calc_campaigns.sufijo_alterna(folder.name)
        alterna = sufijo is not None
    zona = folder / calc_campaigns.ZONA_DIR
    modelo = calc_campaigns.modelo(folder) or "desconocido"

    if seccion == MODELOS:
        if calc_campaigns.es_control(folder):
            return MOTIVO_CONTROL
        if sufijo == "bc" and calc_campaigns.es_de_calibracion(folder):
            return MOTIVO_ALTERNA_CALIBRADA
        return None
    if alterna:
        return MOTIVO_ALTERNA
    if seccion == DMD:
        if (zona / calc_campaigns.MODOS_FILE).is_file():
            return None
        return MOTIVO_SIN_MODOS.format(modelo=modelo)
    if seccion == DINAMICA:
        if (
            (zona / calc_campaigns.MODOS_FILE).is_file()
            or (zona / calc_campaigns.HP_MODOS_FILE).is_file()
        ):
            return None
        if modelo == "koopman_hp":
            return MOTIVO_SIN_MODOS_HP.format(modelo=modelo)
        return MOTIVO_SIN_MODOS.format(modelo=modelo)
    if seccion == LINEALIDAD:
        if (zona / calc_campaigns.HP_LINEALIDAD_FILE).is_file():
            return None
        return MOTIVO_SIN_HP_LINEALIDAD.format(modelo=modelo)
    if seccion == DIAGNOSTICO:
        if not (zona / calc_campaigns.OPERADORES_FILE).is_file():
            return MOTIVO_SIN_OPERADORES
        if calc_campaigns.es_log(folder):
            return MOTIVO_LOG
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
    from .campaigns import (
        TRAINING_DIR,
        base_campana,
        es_alterna,
        listar,
        sufijo_alterna,
    )

    inventario = listar(directory)
    root = Path(directory) / TRAINING_DIR
    incluidas = []
    fuera = []
    for item in inventario.campanas:
        folder = root / base_campana(item.nombre)
        razon = motivo(
            nombre,
            folder,
            es_alterna(item.nombre),
            sufijo_alterna(item.nombre),
        )
        if razon is None:
            incluidas.append(item)
        else:
            fuera.append((item, razon))
    return tuple(incluidas), tuple(fuera)
