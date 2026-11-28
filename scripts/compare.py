"""Compara campanas importadas por horas comunes (D23, design 6).

`python scripts/compare.py <campana>... --nombre <nombre>` escribe
`data/comparacion/<nombre>.md` (tabla resumen) y `<nombre>.parquet` (tabla
larga, con `base`). Las campanas se leen de `data/training/` ya importadas con
`scripts/import_run.py`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from sinca.train import compare

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "training"
OUT_DIR = ROOT / "data" / "comparacion"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compara campanas importadas.")
    parser.add_argument("campanas", nargs="+", help="ids de campanas importadas (2 o mas)")
    parser.add_argument("--nombre", required=True, help="nombre de la salida")
    parser.add_argument("--data", default=str(DATA_DIR), help="carpeta con las campanas")
    parser.add_argument("--out", default=str(OUT_DIR), help="carpeta de salida")
    args = parser.parse_args(argv)

    try:
        comparison = compare.build(args.campanas, data_dir=args.data, nombre=args.nombre)
    except compare.CompareError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    paths = compare.save(comparison, args.out)
    print(f"{comparison.nombre}: {len(comparison.tabla)} filas, {comparison.comunes} comunes")
    print(f"md: {paths['md']}")
    print(f"parquet: {paths['parquet']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
