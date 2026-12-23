"""Lista de modelos visibles del dashboard (design 1 y 2).

El archivo versionado `config/dashboard-modelos.json` trae `visibles` (nombres
de `campaign.json.nombre`, con `@x5` donde corresponde) y `sin_selector`. Cada
nombre se resuelve a la carpeta más nueva no descartada de `data/training/`.

Un `Modelo` lleva su clave visible (`id`, con `@x5` si es combo), el nombre base
de la campaña (`nombre`), la carpeta resuelta, los indicadores de `@x5` y
selector, y la familia (`AE`, `Koopman`, `DMD`, `DMDc` o `Referencias`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ...train import descartes
from . import campaigns as calc_campaigns

SIN_CALIBRAR = "sin calibrar"
V0 = "V0"
V241 = "V2+V4+V1"
CALIBRACIONES: tuple[str, ...] = (SIN_CALIBRAR, V0, V241)

# Tabla selector → sufijo de la salida (`<carpeta>[@sufijo]`).
SUFIJOS: dict[tuple[str, bool], str] = {
    (SIN_CALIBRAR, False): "",
    (V0, False): "v0",
    (V241, False): "v241",
    (SIN_CALIBRAR, True): "x5",
    (V0, True): "x5v0",
    (V241, True): "x5v241",
}

# Sufijo de la salida → calibración que representa.
CALIBRACION_SUFIJO: dict[str, str] = {
    "": SIN_CALIBRAR,
    "x5": SIN_CALIBRAR,
    "v0": V0,
    "v241": V241,
    "x5v0": V0,
    "x5v241": V241,
}
SUFIJOS_X5: tuple[str, ...] = ("x5", "x5v0", "x5v241")

FAMILIAS: dict[str, str] = {
    "ae_dmd": "AE",
    "koopman_hp": "Koopman",
    "dmd": "DMD",
    "dmd_entradas": "DMDc",
}
FAMILIA_OTRAS = "Referencias"
FAMILIAS_ORDEN: tuple[str, ...] = ("AE", "Koopman", "DMD", "DMDc", FAMILIA_OTRAS)

ARCHIVO = "dashboard-modelos.json"
RUTA = Path(__file__).resolve().parents[4] / "config" / ARCHIVO


@dataclass(frozen=True)
class Modelo:
    """Modelo visible resuelto a su carpeta de campaña."""

    id: str
    nombre: str
    carpeta: Path
    x5: bool
    con_selector: bool
    familia: str


@dataclass(frozen=True)
class Catalogo:
    """Modelos visibles resueltos y avisos de los que no tienen carpeta."""

    modelos: tuple[Modelo, ...] = ()
    avisos: tuple[str, ...] = ()


def ruta_config(directory: str | Path | None = None) -> Path:
    """`dashboard-modelos.json` del directorio de datos o el del repo."""
    if directory is not None:
        local = Path(directory) / ARCHIVO
        if local.is_file():
            return local
    return RUTA


def campanas_por_nombre(directory: str | Path) -> dict[str, Path]:
    """Última carpeta por `campaign.json.nombre` (las descartadas quedan fuera)."""
    root = Path(directory) / calc_campaigns.TRAINING_DIR
    if not root.is_dir():
        return {}
    salida: dict[str, Path] = {}
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        doc = calc_campaigns.campaign_doc(folder)
        nombre = str(doc.get("nombre") or "").strip()
        if not nombre:
            continue
        try:
            desc = descartes.load(folder)
        except (OSError, ValueError):
            desc = descartes.empty()
        if descartes.campana_descartada(desc):
            continue
        salida[nombre] = folder
    return salida


def familia(folder: str | Path) -> str:
    """Familia según `campaign.json.modelo` (default `Referencias`)."""
    return FAMILIAS.get(calc_campaigns.modelo(folder), FAMILIA_OTRAS)


def sufijo(modelo: Modelo, calibracion: str = SIN_CALIBRAR) -> str:
    """Sufijo de la salida de `modelo` para la calibración elegida."""
    clave = (str(calibracion), bool(modelo.x5))
    if clave not in SUFIJOS:
        raise ValueError(f"calibración desconocida: {calibracion!r}")
    return SUFIJOS[clave]


def clave(modelo: Modelo, calibracion: str = SIN_CALIBRAR) -> str:
    """Nombre de campaña `<carpeta>[@sufijo]` para la calibración elegida."""
    nombre = Path(modelo.carpeta).name
    valor = sufijo(modelo, calibracion) if modelo.con_selector else sufijo(
        modelo, SIN_CALIBRAR
    )
    return f"{nombre}@{valor}" if valor else nombre


def etiqueta(modelo: Modelo, calibracion: str | None = None) -> str:
    """Etiqueta del modelo: nombre visible y calibración si lleva selector."""
    if not modelo.con_selector or calibracion is None:
        return modelo.id
    return f"{modelo.id} · {calibracion}"


def resolver_campana(
    directory: str | Path,
    nombre: str,
    catalogo: Catalogo | None = None,
) -> tuple[Modelo, str] | None:
    """Resuelve `<carpeta>[@sufijo]` a su `Modelo` y calibración.

    Devuelve `None` si la campaña no está en la lista de visibles o su sufijo
    no corresponde al selector (`v0`, `v241`, `x5`, `x5v0`, `x5v241`).
    """
    catalogo = cargar(directory) if catalogo is None else catalogo
    sufijo = calc_campaigns.sufijo_alterna(nombre)
    clave = "" if sufijo is None else str(sufijo)
    if clave not in CALIBRACION_SUFIJO:
        return None
    folder_name = calc_campaigns.base_campana(nombre)
    x5 = clave in SUFIJOS_X5
    for modelo in catalogo.modelos:
        if Path(modelo.carpeta).name == folder_name and modelo.x5 == x5:
            return modelo, CALIBRACION_SUFIJO[clave]
    return None


def buscar(directory: str | Path, modelo_id: str) -> Modelo | None:
    """Modelo visible por su id, o `None` si no está en la lista."""
    for modelo in cargar(directory).modelos:
        if modelo.id == modelo_id:
            return modelo
    return None


def _leer_documento(path: Path) -> dict:
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return doc if isinstance(doc, dict) else {}


def cargar(
    directory: str | Path | None = None, ruta: str | Path | None = None
) -> Catalogo:
    """Lee el archivo de visibles y resuelve cada nombre a su carpeta."""
    path = Path(ruta) if ruta is not None else ruta_config(directory)
    doc = _leer_documento(path)
    visibles = [str(item) for item in (doc.get("visibles") or [])]
    sin_selector = {str(item) for item in (doc.get("sin_selector") or [])}
    por_nombre = campanas_por_nombre(directory) if directory is not None else {}
    modelos: list[Modelo] = []
    avisos: list[str] = []
    for nombre in visibles:
        x5 = nombre.endswith("@x5")
        base = nombre[:-3] if x5 else nombre
        folder = por_nombre.get(base)
        if folder is None:
            avisos.append(f"{nombre}: sin carpeta en data/training/")
            continue
        modelos.append(
            Modelo(
                id=nombre,
                nombre=base,
                carpeta=folder,
                x5=x5,
                con_selector=nombre not in sin_selector,
                familia=familia(folder),
            )
        )
    return Catalogo(tuple(modelos), tuple(avisos))
