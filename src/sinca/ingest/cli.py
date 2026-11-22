"""CLI de la ingesta (`python -m sinca.ingest`, design 3 y 9).

- `--mode incremental`: desde la ultima fecha en `validated/` menos 2 dias
  (solape) hasta hoy, hora de Santiago.
- `--mode backfill`: `--from` (por defecto 2021-01-01) a `--to` (hoy).
- Destino: `--out` > `INGEST_OUT` > `data/`. Solo `s3://<bucket>` activa S3.

Flujo: scrape -> raw -> validar -> validated/quarantine -> compuertas ->
`RESULTADO exit=<n>`.
"""
from __future__ import annotations

import argparse
import logging
import os
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from .config import TARGET_VARS, TIMEZONE
from .feriados import fetch_holidays, years_in_range
from .open_meteo import fetch_boundary_layer_height
from .sinca import new_session, scrape_all
from .store import (
    Store,
    last_validated_date,
    write_feriados,
    write_open_meteo,
    write_sinca,
)
from .validate import (
    evaluate_gates,
    validate_feriados,
    validate_open_meteo,
    validate_sinca,
)

log = logging.getLogger("sinca.ingest")

DEFAULT_TARGET = "data/"
BACKFILL_START = date(2021, 1, 1)
INCREMENTAL_OVERLAP_DAYS = 2

_TZ = ZoneInfo(TIMEZONE)


def today_santiago() -> date:
    """Fecha de hoy en America/Santiago."""
    return datetime.now(_TZ).date()


def resolve_range(
    mode: str,
    start: date | None = None,
    end: date | None = None,
    today: date | None = None,
    last_validated: date | None = None,
) -> tuple[date, date]:
    """Rango [start, end] segun el modo. `today` y `last_validated` inyectables.

    Incremental sin `--from` retoma desde `last_validated` menos
    `INCREMENTAL_OVERLAP_DAYS`; con `--from` manda `--from`. Si no hay fecha
    validada y no se pasa `--from`, es error (no se arranca un backfill en
    silencio).
    """
    today = today or today_santiago()
    if mode == "backfill":
        first = start or BACKFILL_START
        last = end or today
    elif start is not None:
        first = start
        last = end or today
    else:
        if last_validated is None:
            raise ValueError("validated/ vacío: corre backfill")
        first = last_validated - timedelta(days=INCREMENTAL_OVERLAP_DAYS)
        last = end or today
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


def _ensure_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega las columnas target ausentes en NaN (para completitud y validacion)."""
    work = df.copy()
    for variable in TARGET_VARS:
        if variable not in work.columns:
            work[variable] = float("nan")
    return work


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    usable = [frame for frame in frames if frame is not None and not frame.empty]
    return pd.concat(usable, ignore_index=True) if usable else pd.DataFrame()


def run(
    start: date,
    end: date,
    mode: str,
    store: Store,
    *,
    session=None,
    now: datetime | None = None,
    scrape=scrape_all,
    fetch_blh=fetch_boundary_layer_height,
    fetch_holidays_fn=fetch_holidays,
) -> int:
    """Corre la ingesta completa. Devuelve 0 solo si no hubo alertas ni tope."""
    session = session or new_session()
    log.info("Destino: %s", store.target)
    log.info("Rango: %s -> %s (modo=%s)", start, end, mode)

    # 1. Fuentes auxiliares y SINCA -----------------------------------------
    holidays = fetch_holidays_fn(years_in_range(start, end), session=session)
    log.info("Feriados: %d registros", len(holidays))
    blh = fetch_blh(start, end, session=session)
    log.info("Open-Meteo: %d filas", len(blh))

    stations = {
        name: _ensure_targets(df) for name, df in scrape(start, end, session=session).items()
    }
    for name, df in stations.items():
        log.info("SINCA %s: %d filas", name, len(df))

    # 2. Raw ----------------------------------------------------------------
    for df in stations.values():
        write_sinca(store, "raw", df)
    write_open_meteo(store, "raw", blh)
    write_feriados(store, "raw", holidays)

    # 3. Validacion y compuertas --------------------------------------------
    results = {name: validate_sinca(df) for name, df in stations.items()}
    open_meteo = validate_open_meteo(blh)
    feriados = validate_feriados(holidays)

    raw_all = _concat(list(stations.values()))
    validated_all = _concat([r.validated for r in results.values()])
    quarantine_all = _concat([r.quarantine for r in results.values()])
    gates = evaluate_gates(raw_all, validated_all, quarantine_all, mode=mode, now=now)

    # 4. Validated y cuarentena ---------------------------------------------
    for name, result in results.items():
        if name in gates.blocked:
            log.error("Tope de cuarentena superado en %s: no se escribe validated/", name)
        elif not result.validated.empty:
            write_sinca(store, "validated", result.validated)
        if not result.quarantine.empty:
            write_sinca(store, "quarantine", result.quarantine)
        log.info(
            "SINCA %s: %d validas / %d en cuarentena %s",
            name,
            len(result.validated),
            len(result.quarantine),
            result.motivos,
        )

    if not open_meteo.validated.empty:
        write_open_meteo(store, "validated", open_meteo.validated)
    if not open_meteo.quarantine.empty:
        write_open_meteo(store, "quarantine", open_meteo.quarantine)
    if not feriados.validated.empty:
        write_feriados(store, "validated", feriados.validated)
    if not feriados.quarantine.empty:
        write_feriados(store, "quarantine", feriados.quarantine)

    for alert in gates.alerts:
        log.error("Alerta: %s", alert)
    return 0 if gates.ok else 1


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ingesta SINCA + Open-Meteo + feriados.")
    parser.add_argument(
        "--mode",
        choices=["incremental", "backfill"],
        default="incremental",
        help=(
            "incremental: desde la ultima fecha en validated/ menos 2 dias; "
            "backfill: --from a --to."
        ),
    )
    parser.add_argument(
        "--from",
        dest="start",
        type=date.fromisoformat,
        default=None,
        help="Fecha inicial YYYY-MM-DD (backfill; en incremental tiene prioridad).",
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
    target = resolve_target(args.out)
    store = build_store(target)
    try:
        last_validated = None
        if args.mode == "incremental" and args.start is None:
            last_validated = last_validated_date(store)
        start, end = resolve_range(
            args.mode, args.start, args.end, last_validated=last_validated
        )
    except ValueError as exc:
        log.error("%s", exc)
        return _finish(2)

    try:
        code = run(start, end, args.mode, store)
    except Exception:  # noqa: BLE001 - un fallo de red deja exit 1 en vez de traza
        log.exception("La corrida fallo")
        code = 1
    if code == 0:
        log.info("Corrida OK.")
    else:
        log.error("Corrida con alertas (exit %d).", code)
    return _finish(code)
