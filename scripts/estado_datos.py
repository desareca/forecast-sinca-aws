"""Estado de los datos por serie (design 11).

Por cada una de las 6 series (3 estaciones x MP2.5/MP10) muestra la primera y
la ultima fecha con dato, las filas con dato, los duplicados de
`(estacion, timestamp)` en `validated/`, las cuarentenas y los motivos
agregados. Informativo: sale con 0.

Uso:
    python scripts/estado_datos.py
    python scripts/estado_datos.py --out s3://sinca-data
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from sinca.ingest.cli import build_store, resolve_target
from sinca.ingest.config import STATIONS, TARGET_VARS
from sinca.ingest.store import Store

def _partitions(store: Store, layer: str, estacion: str) -> pd.DataFrame:
    """Concatena las particiones Parquet de una estacion en una capa."""
    slug = STATIONS[estacion]["slug"]
    keys = [
        key
        for key in store.list(f"{layer}/sinca/estacion={slug}/")
        if key.endswith("data.parquet")
    ]
    frames = [store.read_parquet(key) for key in keys]
    usable = [frame for frame in frames if not frame.empty]
    return pd.concat(usable, ignore_index=True) if usable else pd.DataFrame()


def _quarantine_for(quarantine: pd.DataFrame, variable: str) -> pd.DataFrame:
    """Cuarentenas que cuentan para una serie: su variable o la hora mala."""
    if quarantine.empty or "motivo" not in quarantine.columns:
        return quarantine.iloc[0:0]
    motive = quarantine["motivo"].astype(str)
    mask = motive.str.startswith(f"{variable}:") | motive.str.startswith("timestamp:")
    return quarantine[mask]


def _duplicates(validated: pd.DataFrame) -> int:
    """Filas con `(estacion, timestamp)` repetido en `validated/` (esperado 0)."""
    if validated.empty or not {"estacion", "timestamp"}.issubset(validated.columns):
        return 0
    return int(validated.duplicated(subset=["estacion", "timestamp"]).sum())


def serie_estado(store: Store, estacion: str, variable: str) -> str:
    validated = _partitions(store, "validated", estacion)
    if validated.empty or variable not in validated.columns:
        with_data = validated.iloc[0:0]
    else:
        with_data = validated[validated[variable].notna()]

    quarantine = _quarantine_for(_partitions(store, "quarantine", estacion), variable)
    duplicates = _duplicates(validated)

    if with_data.empty:
        span = "sin datos"
    else:
        first = with_data["timestamp"].min().date().isoformat()
        last = with_data["timestamp"].max().date().isoformat()
        span = f"{first} a {last}"

    if quarantine.empty:
        motives = "sin motivos"
    else:
        counts = quarantine["motivo"].astype(str).value_counts().sort_index()
        motives = ", ".join(f"{motive}={count}" for motive, count in counts.items())

    return (
        f"{estacion} {variable}: {span} | {len(with_data)} filas"
        f" | duplicados {duplicates}"
        f" | cuarentena {len(quarantine)} ({motives})"
    )


def report(store: Store) -> list[str]:
    """Una linea por serie, en orden de estacion y variable."""
    return [
        serie_estado(store, estacion, variable)
        for estacion in STATIONS
        for variable in TARGET_VARS
    ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Estado de las series de ingesta.")
    parser.add_argument(
        "--out",
        default=None,
        help="Destino: carpeta o s3://<bucket>. Default: INGEST_OUT o data/.",
    )
    args = parser.parse_args(argv)

    store = build_store(resolve_target(args.out))
    print(f"Destino: {store.target}")
    for line in report(store):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
