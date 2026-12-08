"""Precálculo DMD: rutas, escritura atómica y control de fuentes (design 8).

Puro y sin streamlit. El script `scripts/precalc_dmd.py` escribe los artefactos
en `data/precalc/<campaña>/`; el dashboard los lee con `ruta`/`leer` y avisa si
falta algo (`PrecalcFaltante`) o si una fuente cambió (`cambiadas`).

Cada artefacto se escribe a un archivo oculto hermano y se renombra al final,
así un corte no deja archivos a medias que parezcan completos.
"""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Iterator

PRECALC_DIR = "precalc"
SHAP_FILE = "shap.npz"
EMPUJE_FILE = "empuje.parquet"
CONDICION_FILE = "condicion.json"
VENTANAS_FILE = "ventanas.parquet"
PARES_FILE = "pares.parquet"
FORMAS_FILE = "formas.npz"
ESTABILIDAD_FILE = "estabilidad.parquet"
ENERGIA_FILE = "energia.parquet"
REPARTO_FILE = "reparto.parquet"
ESPECTRO_FILE = "espectro.parquet"
RESUMEN_FILE = "resumen.json"
FUENTES_FILE = "fuentes.json"

# Artefactos del precálculo (design 8); `fuentes.json` va aparte. El SHAP y el
# empuje no existen en las campañas log1p ni, el empuje, sin calendario.
ARTEFACTOS: tuple[str, ...] = (
    SHAP_FILE,
    EMPUJE_FILE,
    CONDICION_FILE,
    VENTANAS_FILE,
    PARES_FILE,
    FORMAS_FILE,
    ESTABILIDAD_FILE,
    ENERGIA_FILE,
    REPARTO_FILE,
    ESPECTRO_FILE,
    RESUMEN_FILE,
)

COMANDO = "docker compose run --rm dev python scripts/precalc_dmd.py"


class PrecalcFaltante(Exception):
    """Falta un artefacto del precálculo de una campaña."""

    def __init__(self, campana: str, archivo: str, comando: str | None = None):
        self.campana = str(campana)
        self.archivo = str(archivo)
        self.comando = COMANDO if comando is None else comando
        destino = f" {self.campana}" if self.campana else ""
        super().__init__(
            f"falta {self.archivo} del precálculo de {self.campana}; "
            f"corre: {self.comando}{destino}"
        )


def carpeta(directory: str | Path, campana: str) -> Path:
    """Carpeta del precálculo de una campaña."""
    return Path(directory) / PRECALC_DIR / str(campana)


def ruta(directory: str | Path, campana: str, archivo: str) -> Path:
    """Ruta de un artefacto, exista o no."""
    return carpeta(directory, campana) / str(archivo)


def comando(campana: str = "") -> str:
    """Comando que genera el precálculo (o el de una campaña)."""
    destino = f" {campana}" if campana else ""
    return f"{COMANDO}{destino}"


def existe(directory: str | Path, campana: str, archivo: str) -> bool:
    """Si el artefacto está escrito."""
    return ruta(directory, campana, archivo).is_file()


def faltantes(
    directory: str | Path, campana: str, archivos=ARTEFACTOS
) -> tuple[str, ...]:
    """Artefactos pedidos que todavía no están."""
    return tuple(
        str(archivo)
        for archivo in archivos
        if not existe(directory, campana, archivo)
    )


def leer(directory: str | Path, campana: str, archivo: str) -> Path:
    """Ruta del artefacto; `PrecalcFaltante` si falta."""
    path = ruta(directory, campana, archivo)
    if not path.is_file():
        raise PrecalcFaltante(campana, archivo)
    return path


@contextlib.contextmanager
def temporal(path: str | Path) -> Iterator[Path]:
    """Escribe en un archivo oculto hermano y lo renombra al salir sin error.

    Si el bloque falla, el temporal se borra y el archivo anterior queda igual.
    El temporal conserva el sufijo (`.npz`, `.parquet`, `.json`) para que los
    escritores no lo cambien.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}")
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def huella(path: str | Path) -> dict | None:
    """`mtime_ns` y tamaño de un archivo, o `None` si no está."""
    path = Path(path)
    if not path.is_file():
        return None
    stat = path.stat()
    return {"mtime_ns": int(stat.st_mtime_ns), "tamano": int(stat.st_size)}


def fuentes(directory: str | Path, rutas: dict[str, str | Path]) -> dict[str, dict]:
    """Huellas de las fuentes leídas, indexadas por ruta relativa al `data/`.

    Las fuentes que no existen se omiten (el artefacto no las leyó).
    """
    root = Path(directory)
    salida: dict[str, dict] = {}
    for nombre, path in rutas.items():
        path = Path(path)
        marca = huella(path)
        if marca is None:
            continue
        try:
            clave = path.relative_to(root).as_posix()
        except ValueError:
            clave = str(nombre)
        salida[clave] = marca
    return salida


def escribir_fuentes(directory: str | Path, campana: str, doc: dict) -> Path:
    """Guarda `fuentes.json` de forma atómica."""
    path = ruta(directory, campana, FUENTES_FILE)
    with temporal(path) as tmp:
        tmp.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")
    return path


def cambiadas(directory: str | Path, campana: str) -> tuple[str, ...]:
    """Fuentes que cambiaron desde que se escribió `fuentes.json`.

    Compara `mtime_ns` y tamaño; una fuente borrada también cuenta. Sin
    `fuentes.json` (o ilegible) no hay nada que avisar.
    """
    path = ruta(directory, campana, FUENTES_FILE)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ()
    if not isinstance(doc, dict):
        return ()
    root = Path(directory)
    fuera: list[str] = []
    for nombre, guardada in doc.items():
        actual = huella(root / str(nombre))
        if actual is None or actual != guardada:
            fuera.append(str(nombre))
    return tuple(fuera)
