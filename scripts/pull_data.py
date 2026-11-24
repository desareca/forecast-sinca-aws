"""Copia local de `validated/` y `quarantine/` desde el origen (design 1).

Solo lectura sobre el origen. Copia tal cual las dos capas (incluido
`reason.json`), nunca `raw/`, y escribe `<dest>/.pull.json` con la hora, el
origen, el numero de archivos y la ultima fecha validada por estacion.

Uso:
    python scripts/pull_data.py
    python scripts/pull_data.py --src s3://sinca-data --dest data/
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from sinca.ingest.cli import build_store
from sinca.ingest.config import TIMEZONE
from sinca.ingest.store import Store, last_validated_dates

DEFAULT_SRC = "s3://sinca-data"
DEFAULT_DEST = "data/"
PULL_FILE = ".pull.json"
LAYERS = ("validated", "quarantine")


def pull(src: Store, dest: Store) -> dict:
    """Copia las dos capas y escribe la marca del pull. Devuelve el payload."""
    if not src.list("validated/"):
        raise ValueError(f"Sin datos en validated/ de {src.target}")

    copied = 0
    for layer in LAYERS:
        for key in src.list(f"{layer}/"):
            data = src.get(key)
            if data is None:
                continue
            dest.put(key, data)
            copied += 1

    payload = {
        "pulled_at": datetime.now(ZoneInfo(TIMEZONE)).isoformat(),
        "src": src.target,
        "files": copied,
        "last_validated_date": {
            estacion: fecha.isoformat()
            for estacion, fecha in last_validated_dates(dest).items()
        },
    }
    dest.write_json(PULL_FILE, payload)
    return payload


def summary(payload: dict) -> str:
    """Resumen de una linea del pull."""
    dates = payload["last_validated_date"]
    last = min(dates.values()) if dates else "sin datos"
    return (
        f"pull {payload['files']} archivos desde {payload['src']}"
        f" hasta {last}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Copia validated/ y quarantine/ del origen a local."
    )
    parser.add_argument("--src", default=DEFAULT_SRC, help="Origen: carpeta o s3://<bucket>.")
    parser.add_argument("--dest", default=DEFAULT_DEST, help="Destino local.")
    args = parser.parse_args(argv)

    src = build_store(args.src)
    dest = build_store(args.dest)
    try:
        payload = pull(src, dest)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(summary(payload))
    return 0


if __name__ == "__main__":
    sys.exit(main())
