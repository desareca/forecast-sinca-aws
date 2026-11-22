"""CLI de la ingesta (`python -m sinca.ingest`, design 3 y 9).

- `--mode incremental`: hoy y 2 dias atras (hora de Santiago).
- `--mode backfill`: `--from` (por defecto 2021-01-01) a `--to` (hoy).
- Destino: `--out` > `INGEST_OUT` > `data/`. Solo `s3://<bucket>` activa S3.
"""
from __future__ import annotations

import argparse
import logging
import os
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from .config import TIMEZONE
from .store import Store

log = logging.getLogger("sinca.ingest")

DEFAULT_TARGET = "data/"
BACKFILL_START = date(2021, 1, 1)
INCREMENTAL_DAYS = 2

_TZ = ZoneInfo(TIMEZONE)


def today_santiago() -> date:
    """Fecha de hoy en America/Santiago."""
    return datetime.now(_TZ).date()


def resolve_range(
    mode: str,
    start: date | None = None,
    end: date | None = None,
    today: date | None = None,
) -> tuple[date, date]:
    """Rango [start, end] segun el modo. `today` se puede inyectar."""
    today = today or today_santiago()
    if mode == "backfill":
        first = start or BACKFILL_START
        last = end or today
    else:
        last = end or today
        first = start or (last - timedelta(days=INCREMENTAL_DAYS))
    if first > last:
        raise ValueError(f"Rango invalido: {first} > {last}")
    return first, last


def resolve_target(out: str | None = None, environ: dict | None = None) -> str:
    """Destino: `--out` > `INGEST_OUT` > `data/`."""
    environ = os.environ if environ is None else environ
    return out or environ.get("INGEST_OUT") or DEFAULT_TARGET


def build_store(target: str, client=None) -> Store:
    """Store sobre carpeta local o S3. Sin perfil AWS implicito."""
    return Store(target, client=client)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingesta SINCA + Open-Meteo + feriados.")
    parser.add_argument(
        "--mode",
        choices=["incremental", "backfill"],
        default="incremental",
        help="incremental: hoy y 2 dias atras; backfill: --from a --to.",
    )
    parser.add_argument(
        "--from",
        dest="start",
        type=date.fromisoformat,
        default=None,
        help="Fecha inicial YYYY-MM-DD (backfill).",
    )
    parser.add_argument(
        "--to",
        dest="end",
        type=date.fromisoformat,
        default=None,
        help="Fecha final YYYY-MM-DD.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Destino: carpeta o s3://<bucket>. Default: INGEST_OUT o data/.",
    )
    return parser.parse_args(argv)


def _finish(code: int) -> int:
    print(f"RESULTADO exit={code}", flush=True)
    return code


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args(argv)
    try:
        start, end = resolve_range(args.mode, args.start, args.end)
    except ValueError as exc:
        log.error("%s", exc)
        return _finish(2)

    target = resolve_target(args.out)
    store = build_store(target)
    log.info("Destino: %s", target)
    log.info("Rango: %s -> %s (modo=%s)", start, end, args.mode)
    return _finish(0)
