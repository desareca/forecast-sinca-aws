"""Cobertura de cada sección del dashboard (design 4).

Cada sección tiene una regla sobre un `Modelo` visible que dice si le
corresponde (`None`) o el motivo de exclusión en una línea. Los modelos ocultos
y las campañas descartadas no se listan.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

from . import campaigns as calc_campaigns
from . import precalc
from . import visibles
from .visibles import Modelo

MODELOS = "modelos"
DMD = "dmd"
DINAMICA = "dinamica"
FAMILIAS = "familias"
ENERGIA = "energia"
LINEALIDAD = "linealidad"
DIAGNOSTICO = "diagnostico"
AE = "ae"

SECCIONES: tuple[str, ...] = (
    MODELOS,
    DMD,
    DINAMICA,
    FAMILIAS,
    ENERGIA,
    LINEALIDAD,
    DIAGNOSTICO,
    AE,
)

MOTIVO_LOG = "log1p: Σ SHAP + media ≠ y_pred (expm1)"
MOTIVO_SIN_MODOS = "sin modos DMD: modelo {modelo}"
MOTIVO_SIN_MODOS_HP = "sin modos Koopman HP: modelo {modelo}"
MOTIVO_SIN_HP_LINEALIDAD = "sin hp_linealidad: modelo {modelo}"
MOTIVO_SIN_OPERADORES = "sin operadores"
MOTIVO_NO_DMD = "no es DMD"
MOTIVO_SIN_HP_CURVAS = "sin hp_curvas"
MOTIVO_AE_SIN_PHI = "AE: sin V_r, sin Φ por serie"
REDES_DIR = "redes"

HP_CURVAS_FILE = "hp_curvas.json"
RHO_DMD_FILE = "rho-dmd-offline.parquet"
COMPARACION_DIR = "comparacion"


@lru_cache(maxsize=8)
def _campanas_rho(path: str, mtime_ns: int) -> frozenset[str]:
    """Campañas presentes en `rho-dmd-offline.parquet`."""
    try:
        frame = pd.read_parquet(path, columns=["campana"])
    except (OSError, ValueError, KeyError):
        return frozenset()
    return frozenset(str(value) for value in pd.unique(frame["campana"]))


def _tiene_rho_dmd(folder: Path) -> bool:
    """La campaña está en `comparacion/rho-dmd-offline.parquet`."""
    data = folder.parent.parent
    path = data / COMPARACION_DIR / RHO_DMD_FILE
    if not path.is_file():
        return False
    try:
        mtime = path.stat().st_mtime_ns
    except OSError:
        return False
    return folder.name in _campanas_rho(str(path), int(mtime))


def _precalc(folder: Path, clave: str, archivo: str) -> bool:
    """El precálculo de `clave` trae `archivo` en `data/precalc/`."""
    return precalc.existe(folder.parent.parent, clave, archivo)


def _tiene_redes(zona: Path) -> bool:
    """La campaña trae redes del corte final (`zona/redes/test_*.pt`)."""
    redes = zona / REDES_DIR
    return redes.is_dir() and any(redes.glob("test_*.pt"))


def _motivo_sin_modos(modelo: Modelo, nombre_modelo: str) -> str:
    if nombre_modelo == "koopman_hp":
        return MOTIVO_SIN_MODOS_HP.format(modelo=nombre_modelo)
    return MOTIVO_SIN_MODOS.format(modelo=nombre_modelo)


def motivo(seccion: str, modelo: Modelo) -> str | None:
    """Motivo de exclusión de `modelo` en `seccion`, o `None` si le toca."""
    if seccion not in SECCIONES:
        raise ValueError(f"sección desconocida: {seccion!r}")
    folder = Path(modelo.carpeta)
    zona = folder / calc_campaigns.ZONA_DIR
    nombre_modelo = calc_campaigns.modelo(folder) or "desconocido"
    clave = visibles.clave(modelo, visibles.SIN_CALIBRAR)

    if seccion == MODELOS:
        return None
    if seccion == DMD:
        if (zona / calc_campaigns.MODOS_FILE).is_file():
            return None
        return MOTIVO_SIN_MODOS.format(modelo=nombre_modelo)
    if seccion == FAMILIAS:
        if modelo.familia == "AE":
            return MOTIVO_AE_SIN_PHI
        if modelo.familia in ("DMD", "DMDc"):
            if (zona / calc_campaigns.MODOS_FILE).is_file():
                return None
            return MOTIVO_SIN_MODOS.format(modelo=nombre_modelo)
        if modelo.familia == "Koopman" and _precalc(
            folder, clave, precalc.VENTANAS_FILE
        ):
            return None
        return _motivo_sin_modos(modelo, nombre_modelo)
    if seccion == ENERGIA:
        if modelo.familia in ("DMD", "DMDc"):
            if (zona / calc_campaigns.MODOS_FILE).is_file():
                return None
            return MOTIVO_SIN_MODOS.format(modelo=nombre_modelo)
        if modelo.familia in ("Koopman", "AE") and _precalc(
            folder, clave, precalc.ENERGIA_FILE
        ):
            return None
        return _motivo_sin_modos(modelo, nombre_modelo)
    if seccion == DINAMICA:
        if (
            (zona / calc_campaigns.MODOS_FILE).is_file()
            or (zona / calc_campaigns.HP_MODOS_FILE).is_file()
        ):
            return None
        if (
            modelo.familia == "AE"
            and (zona / calc_campaigns.OPERADORES_FILE).is_file()
        ):
            return None
        if nombre_modelo == "koopman_hp":
            return MOTIVO_SIN_MODOS_HP.format(modelo=nombre_modelo)
        return MOTIVO_SIN_MODOS.format(modelo=nombre_modelo)
    if seccion == LINEALIDAD:
        if (zona / calc_campaigns.HP_LINEALIDAD_FILE).is_file():
            return None
        if modelo.familia in ("DMD", "DMDc") and _tiene_rho_dmd(folder):
            return None
        return MOTIVO_SIN_HP_LINEALIDAD.format(modelo=nombre_modelo)
    if seccion == DIAGNOSTICO:
        if modelo.familia in ("Koopman", "AE") and _tiene_redes(zona):
            return None
        if modelo.familia not in ("DMD", "DMDc"):
            return MOTIVO_NO_DMD
        if not (zona / calc_campaigns.OPERADORES_FILE).is_file():
            return MOTIVO_SIN_OPERADORES
        if calc_campaigns.es_log(folder):
            return MOTIVO_LOG
        return None
    if (zona / HP_CURVAS_FILE).is_file():
        return None
    return MOTIVO_SIN_HP_CURVAS


def cobertura(
    seccion: str, modelos
) -> tuple[tuple[Modelo, ...], tuple[tuple[Modelo, str], ...]]:
    """Reparte `modelos` en incluidos y excluidos (con motivo), sin repetidos."""
    incluidas: list[Modelo] = []
    excluidas: list[tuple[Modelo, str]] = []
    vistas: set[str] = set()
    for modelo in modelos:
        if modelo.id in vistas:
            continue
        vistas.add(modelo.id)
        razon = motivo(seccion, modelo)
        if razon is None:
            incluidas.append(modelo)
        else:
            excluidas.append((modelo, razon))
    return tuple(incluidas), tuple(excluidas)


def seccion(
    nombre: str, directory: str | Path
) -> tuple[tuple[Modelo, ...], tuple[tuple[Modelo, str], ...]]:
    """Modelos visibles incluidos y excluidos de una sección, con motivo."""
    if nombre not in SECCIONES:
        raise ValueError(f"sección desconocida: {nombre!r}")
    return cobertura(nombre, visibles.cargar(directory).modelos)
