"""Precálculo del DMD: escribe `data/precalc/<campaña>/` (design 8).

Sin argumentos procesa las campañas de la sección DMD (las que traen
`zona/modos.parquet`, incluida la log1p). Cada artefacto se calcula solo si
falta; `--forzar` lo recalcula. Un corte a mitad deja los artefactos terminados
y la siguiente corrida retoma.

Los cálculos son los mismos del dashboard (`dmd_shap.cargar`, `empuje.calcular`,
`modes.*`, `familias.*`): se mueve la llamada, no la fórmula. El `ZonaFrame` se
lee una vez por campaña y se comparte, así la meteo se imputa una vez por
ventana. La guardia de calce del SHAP corre al calcular: si falla, el artefacto
no se escribe.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sinca.dashboard.calc import (
    campaigns,
    cobertura,
    dmd_shap,
    empuje,
    familias,
    modes,
    precalc,
)
from sinca.dashboard.data import data_dir
from sinca.ingest.store import Store
from sinca.train import partition, zona_frame

# Artefactos de la base: `modos.parquet` y `params.json`, este último para la
# forma de Φ (h y meteo). `ventanas`, `pares` y `formas` van siempre.
BASE = (
    precalc.VENTANAS_FILE,
    precalc.PARES_FILE,
    precalc.FORMAS_FILE,
)


def campanas(directory: str | Path, nombres=None) -> list[str]:
    """Campañas a procesar: las pedidas o todas las de la sección DMD."""
    if nombres:
        return [str(nombre) for nombre in nombres]
    incluidas, _ = cobertura.seccion(cobertura.DMD, Path(directory))
    return [item.nombre for item in incluidas]


def plan(directory: str | Path, campana: str) -> tuple[campaigns.ZonaInfo, tuple[str, ...]]:
    """Artefactos que corresponden a la campaña, en orden.

    Las log1p no llevan SHAP (Σ SHAP + media ≠ y_pred tras `expm1`); el empuje
    solo existe con calendario.
    """
    folder = Path(directory) / campaigns.TRAINING_DIR / campana
    info = campaigns.zona_info(folder)
    nombres: list[str] = []
    if not campaigns.es_log(folder):
        nombres.append(precalc.SHAP_FILE)
        if "calendario" in info.entradas:
            nombres.append(precalc.EMPUJE_FILE)
    nombres.append(precalc.CONDICION_FILE)
    nombres.extend(BASE)
    return info, tuple(nombres)


def _condicion(zona: Path) -> dict[str, float]:
    """Condición de `W` por ventana, como `models.load_condicion`."""
    with np.load(zona / campaigns.OPERADORES_FILE) as data:
        ventanas = sorted(name[:-2] for name in data.files if name.endswith("_K"))
        return {
            ventana: modes.condicion(data[f"{ventana}_K"])
            for ventana in ventanas
        }


def _operadores(zona: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """`K` y `U` de cada ventana, en el orden de la partición (test al final)."""
    with np.load(zona / campaigns.OPERADORES_FILE) as data:
        orden = [*partition.windows(), partition.TEST_WINDOW]
        return {
            ventana: (data[f"{ventana}_K"], data[f"{ventana}_U"])
            for ventana in orden
            if f"{ventana}_K" in data.files and f"{ventana}_U" in data.files
        }


def _escribir_parquet(
    directory: Path, campana: str, nombre: str, tabla: pd.DataFrame
) -> None:
    with precalc.temporal(precalc.ruta(directory, campana, nombre)) as tmp:
        tabla.to_parquet(tmp, index=False)


def _escribir_json(directory: Path, campana: str, nombre: str, doc) -> None:
    with precalc.temporal(precalc.ruta(directory, campana, nombre)) as tmp:
        tmp.write_text(json.dumps(doc, indent=2, sort_keys=True), encoding="utf-8")


def _escribir_npz(
    directory: Path, campana: str, nombre: str, arrays: dict[str, np.ndarray]
) -> None:
    with precalc.temporal(precalc.ruta(directory, campana, nombre)) as tmp:
        np.savez(tmp, **arrays)


def procesar(
    directory: str | Path, campana: str, forzar: bool = False
) -> dict:
    """Calcula los artefactos que faltan de una campaña (o todos con `forzar`)."""
    directory = Path(directory)
    folder = directory / campaigns.TRAINING_DIR / campana
    zona = folder / campaigns.ZONA_DIR
    info, nombres = plan(directory, campana)
    resultado: dict = {
        "campana": campana,
        "hechos": [],
        "omitidos": [],
        "errores": [],
        "tiempos": {},
    }
    pendientes = tuple(
        nombre
        for nombre in nombres
        if forzar or not precalc.existe(directory, campana, nombre)
    )
    resultado["omitidos"] = [
        nombre for nombre in nombres if nombre not in pendientes
    ]
    if not pendientes:
        return resultado
    if not (zona / campaigns.OPERADORES_FILE).is_file():
        resultado["errores"].append(
            f"sin zona/{campaigns.OPERADORES_FILE}: no hay modos que precacular"
        )
        return resultado

    store = Store(str(directory))
    cache: dict = {"frame": None, "preparado": None}

    def frame():
        if cache["frame"] is None:
            cache["frame"] = zona_frame.load(store, entradas=info.entradas)
        return cache["frame"]

    def preparado():
        if cache["preparado"] is None:
            cache["preparado"] = familias.cargar(_operadores(zona))
        return cache["preparado"]

    for nombre in pendientes:
        inicio = time.perf_counter()
        try:
            if nombre == precalc.SHAP_FILE:
                shap = dmd_shap.cargar(store, zona, campana, frame=frame())
                with precalc.temporal(
                    precalc.ruta(directory, campana, nombre)
                ) as tmp:
                    dmd_shap.guardar(shap, tmp)
            elif nombre == precalc.EMPUJE_FILE:
                tabla = empuje.calcular(store, zona, frame=frame())
                _escribir_parquet(directory, campana, nombre, tabla)
            elif nombre == precalc.CONDICION_FILE:
                _escribir_json(directory, campana, nombre, _condicion(zona))
            elif nombre == precalc.VENTANAS_FILE:
                _escribir_parquet(
                    directory,
                    campana,
                    nombre,
                    familias.tabla_ventanas(preparado().ventanas),
                )
            elif nombre == precalc.PARES_FILE:
                _escribir_parquet(directory, campana, nombre, preparado().pares)
            elif nombre == precalc.FORMAS_FILE:
                _escribir_npz(
                    directory,
                    campana,
                    nombre,
                    familias.formas_npz(preparado().ventanas),
                )
            resultado["hechos"].append(nombre)
        except Exception as exc:  # noqa: BLE001 - se informa y se sigue
            resultado["errores"].append(f"{nombre}: {exc}")
        finally:
            resultado["tiempos"][nombre] = time.perf_counter() - inicio
    return resultado


def tamano(directory: str | Path) -> int:
    """Bytes ocupados por `data/precalc/`."""
    root = Path(directory) / precalc.PRECALC_DIR
    if not root.is_dir():
        return 0
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _mb(bytes_: int) -> str:
    return f"{bytes_ / 1024 / 1024:.1f} MB"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("campanas", nargs="*", metavar="campaña")
    parser.add_argument(
        "--forzar",
        action="store_true",
        help="recalcula los artefactos ya escritos",
    )
    args = parser.parse_args(argv)

    directory = data_dir()
    nombres = campanas(directory, args.campanas)
    if not nombres:
        print("Sin campañas de la sección DMD en data/training/.")
        return 0

    errores = 0
    for campana in nombres:
        resultado = procesar(directory, campana, forzar=args.forzar)
        for nombre in resultado["omitidos"]:
            print(f"{campana}/{nombre}: ya estaba")
        for nombre in resultado["hechos"]:
            segundos = resultado["tiempos"][nombre]
            print(f"{campana}/{nombre}: {segundos:.1f} s")
        for error in resultado["errores"]:
            print(f"{campana}: {error}", file=sys.stderr)
        errores += len(resultado["errores"])

    print(f"data/{precalc.PRECALC_DIR}: {_mb(tamano(directory))}")
    return 1 if errores else 0


if __name__ == "__main__":
    raise SystemExit(main())
