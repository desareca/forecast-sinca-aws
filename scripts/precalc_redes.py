"""Precálculo de las redes `rl-*`: escribe `data/precalc/<clave>/` (design 1 y 2).

Sin argumentos procesa los modelos visibles `rl-khp-*` (con `@x5`) y `rl-ae-*`.
La clave del precálculo es la carpeta de la campaña (`<carpeta>` o
`<carpeta>@x5`). Cada artefacto se calcula solo si falta; `--forzar` lo
recalcula. Un corte a mitad deja los artefactos terminados y la siguiente
corrida retoma. Un error en un modelo no corta el resto.

La atribución sale de `atribucion.calcular` (gradientes integrados); las
guardias de reconstrucción y completitud corren ahí y, si falla alguna, el
artefacto no se escribe. El `ZonaFrame` se lee una vez por corrida y se comparte
entre modelos con las mismas entradas.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from sinca.dashboard.calc import atribucion, campaigns, dmd_shap, precalc, visibles
from sinca.dashboard.data import data_dir


def claves(directory: str | Path, nombres=None) -> list[str]:
    """Claves a procesar: las pedidas o los modelos visibles `rl-*`."""
    if nombres:
        return [str(nombre) for nombre in nombres]
    salida: list[str] = []
    for modelo in visibles.cargar(directory).modelos:
        if not modelo.id.startswith("rl-"):
            continue
        if campaigns.modelo(modelo.carpeta) not in atribucion.FAMILIAS:
            continue
        salida.append(visibles.clave(modelo, visibles.SIN_CALIBRAR))
    return list(dict.fromkeys(salida))


def _escribir(directory: Path, clave: str, shap, meta: dict) -> None:
    """Escribe `atribucion.parquet` y `atribucion.json` de forma atómica."""
    tabla = dmd_shap.aportes(shap)
    with precalc.temporal(
        precalc.ruta(directory, clave, atribucion.ATRIBUCION_FILE)
    ) as tmp:
        tabla.to_parquet(tmp, index=False)
    with precalc.temporal(
        precalc.ruta(directory, clave, atribucion.META_FILE)
    ) as tmp:
        tmp.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")


def procesar(
    directory: str | Path,
    clave: str,
    forzar: bool = False,
    frames: dict | None = None,
) -> dict:
    """Calcula la atribución de una clave si falta (o siempre con `forzar`)."""
    directory = Path(directory)
    resultado: dict = {
        "clave": clave,
        "hechos": [],
        "omitidos": [],
        "errores": [],
        "tiempos": {},
    }
    pendientes = [
        nombre
        for nombre in atribucion.ARCHIVOS
        if forzar or not precalc.existe(directory, clave, nombre)
    ]
    if not pendientes:
        resultado["omitidos"] = list(atribucion.ARCHIVOS)
        return resultado
    inicio = time.perf_counter()
    try:
        shap, meta = atribucion.calcular(directory, clave, frames=frames)
        _escribir(directory, clave, shap, meta)
    except Exception as exc:  # noqa: BLE001 - se informa y se sigue
        resultado["errores"].append(str(exc))
        resultado["tiempos"]["atribucion"] = time.perf_counter() - inicio
        return resultado
    segundos = time.perf_counter() - inicio
    resultado["hechos"] = list(atribucion.ARCHIVOS)
    for nombre in atribucion.ARCHIVOS:
        resultado["tiempos"][nombre] = segundos
    try:
        precalc.escribir_fuentes(
            directory, clave, atribucion.fuentes(directory, clave)
        )
    except Exception as exc:  # noqa: BLE001 - se informa y se sigue
        resultado["errores"].append(f"{precalc.FUENTES_FILE}: {exc}")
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
    parser.add_argument("campanas", nargs="*", metavar="clave")
    parser.add_argument(
        "--forzar",
        action="store_true",
        help="recalcula los artefactos ya escritos",
    )
    args = parser.parse_args(argv)

    directory = data_dir()
    nombres = claves(directory, args.campanas)
    if not nombres:
        print("Sin modelos rl-* visibles en data/training/.")
        return 0

    frames: dict = {}
    errores = 0
    for clave in nombres:
        resultado = procesar(
            directory, clave, forzar=args.forzar, frames=frames
        )
        for nombre in resultado["omitidos"]:
            print(f"{clave}/{nombre}: ya estaba")
        for nombre in resultado["hechos"]:
            segundos = resultado["tiempos"][nombre]
            print(f"{clave}/{nombre}: {segundos:.1f} s")
        for error in resultado["errores"]:
            print(f"{clave}: {error}", file=sys.stderr)
        errores += len(resultado["errores"])

    print(f"data/{precalc.PRECALC_DIR}: {_mb(tamano(directory))}")
    return 1 if errores else 0


if __name__ == "__main__":
    raise SystemExit(main())
