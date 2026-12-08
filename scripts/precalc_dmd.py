"""Precálculo del DMD: escribe `data/precalc/<campaña>/` (design 8).

Sin argumentos procesa las campañas de la sección DMD (las que traen
`zona/modos.parquet`, incluida la log1p). Cada artefacto se calcula solo si
falta; `--forzar` lo recalcula. Un corte a mitad deja los artefactos terminados
y la siguiente corrida retoma.

Los cálculos son los mismos del dashboard (`dmd_shap.cargar`, `empuje.calcular`,
`modes.condicion`): se mueve la llamada, no la fórmula. El `ZonaFrame` se lee
una vez por campaña y se comparte, así la meteo se imputa una vez por ventana.
La guardia de calce del SHAP corre al calcular: si falla, el artefacto no se
escribe.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from sinca.dashboard.calc import (
    campaigns,
    cobertura,
    dmd_shap,
    empuje,
    modes,
    precalc,
)
from sinca.dashboard.data import data_dir
from sinca.ingest.store import Store
from sinca.train import zona_frame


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
    if campaigns.es_log(folder):
        return info, (precalc.CONDICION_FILE,)
    nombres = [precalc.SHAP_FILE]
    if "calendario" in info.entradas:
        nombres.append(precalc.EMPUJE_FILE)
    nombres.append(precalc.CONDICION_FILE)
    return info, tuple(nombres)


def _condicion(zona: Path) -> dict[str, float]:
    """Condición de `W` por ventana, como `models.load_condicion`."""
    with np.load(zona / campaigns.OPERADORES_FILE) as data:
        ventanas = sorted(name[:-2] for name in data.files if name.endswith("_K"))
        return {
            ventana: modes.condicion(data[f"{ventana}_K"])
            for ventana in ventanas
        }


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
    try:
        frame = zona_frame.load(store, entradas=info.entradas)
    except Exception as exc:  # noqa: BLE001 - se informa y se sigue
        resultado["errores"].append(f"no se pudo leer validated/: {exc}")
        return resultado

    for nombre in pendientes:
        inicio = time.perf_counter()
        try:
            if nombre == precalc.SHAP_FILE:
                shap = dmd_shap.cargar(store, zona, campana, frame=frame)
                with precalc.temporal(
                    precalc.ruta(directory, campana, nombre)
                ) as tmp:
                    dmd_shap.guardar(shap, tmp)
            elif nombre == precalc.EMPUJE_FILE:
                tabla = empuje.calcular(store, zona, frame=frame)
                with precalc.temporal(
                    precalc.ruta(directory, campana, nombre)
                ) as tmp:
                    tabla.to_parquet(tmp, index=False)
            else:
                doc = _condicion(zona)
                with precalc.temporal(
                    precalc.ruta(directory, campana, nombre)
                ) as tmp:
                    tmp.write_text(
                        json.dumps(doc, indent=2, sort_keys=True),
                        encoding="utf-8",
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
