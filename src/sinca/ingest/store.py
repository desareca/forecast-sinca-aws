"""Store de la ingesta: carpeta local o S3, Parquet por particion.

Layout (design 3-5):
- `{layer}/sinca/estacion=<slug>/year=<yyyy>/month=<mm>/data.parquet`
- `{layer}/open_meteo/year=<yyyy>/month=<mm>/data.parquet`
- `{layer}/feriados/year=<yyyy>/data.parquet`
- en `quarantine/` va ademas `reason.json` por particion.

Escritura idempotente: se lee la particion, se mezcla con lo nuevo tomando el
ultimo valor no nulo por columna y se reescribe. Un NaN nuevo no borra un dato
existente (design 4).
"""
from __future__ import annotations

import io
import json
import logging
import re
from datetime import date
from pathlib import Path

import boto3
import pandas as pd

from .config import STATIONS, TARGET_VARS

log = logging.getLogger(__name__)

S3_SCHEME = "s3://"
DATA_FILE = "data.parquet"
REASON_FILE = "reason.json"

SINCA_HEADER = "sinca"


def is_s3(target: str) -> bool:
    return str(target).startswith(S3_SCHEME)


def _slug(estacion: str) -> str:
    known = STATIONS.get(estacion, {}).get("slug")
    if known:
        return known
    return re.sub(r"[^a-z0-9]+", "_", str(estacion).lower()).strip("_")


def sinca_key(layer: str, estacion: str, year: int, month: int) -> str:
    return (
        f"{layer}/{SINCA_HEADER}/estacion={_slug(estacion)}"
        f"/year={int(year):04d}/month={int(month):02d}/{DATA_FILE}"
    )


def open_meteo_key(layer: str, year: int, month: int) -> str:
    return f"{layer}/open_meteo/year={int(year):04d}/month={int(month):02d}/{DATA_FILE}"


def feriados_key(layer: str, year: int) -> str:
    return f"{layer}/feriados/year={int(year):04d}/{DATA_FILE}"


class Store:
    """Acceso `get`/`put`/`list` sobre una carpeta local o un bucket S3."""

    def __init__(self, target: str, client=None):
        self.target = str(target)
        self._client = client
        if is_s3(self.target):
            self.bucket = self.target[len(S3_SCHEME):].strip("/")
            self._root: Path | None = None
        else:
            self.bucket = None
            self._root = Path(self.target)

    # --- bajo nivel ---------------------------------------------------------
    def get(self, key: str) -> bytes | None:
        if self._root is not None:
            path = self._root / key
            return path.read_bytes() if path.is_file() else None
        return self._s3_get(key)

    def put(self, key: str, data: bytes) -> None:
        if self._root is not None:
            path = self._root / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            return
        self._s3_put(key, data)

    def list(self, prefix: str = "") -> list[str]:
        if self._root is not None:
            base = self._root
            if not base.exists():
                return []
            keys = [p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()]
            return sorted(key for key in keys if key.startswith(prefix))
        return self._s3_list(prefix)

    # --- S3 (design 3) ------------------------------------------------------
    def _s3_client(self):
        if self._client is None:
            self._client = boto3.client("s3")
        return self._client

    def _s3_get(self, key: str) -> bytes | None:
        # Con `ListBucket` condicionado por `s3:prefix`, un `GetObject` de una
        # clave inexistente da 403 y no 404: se chequea la clave exacta antes.
        client = self._s3_client()
        listing = client.list_objects_v2(Bucket=self.bucket, Prefix=key)
        keys = {obj["Key"] for obj in listing.get("Contents") or []}
        if key not in keys:
            return None
        return client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def _s3_put(self, key: str, data: bytes) -> None:
        self._s3_client().put_object(Bucket=self.bucket, Key=key, Body=data)

    def _s3_list(self, prefix: str) -> list[str]:
        client = self._s3_client()
        keys: list[str] = []
        token = None
        while True:
            kwargs = {"Bucket": self.bucket, "Prefix": prefix}
            if token:
                kwargs["ContinuationToken"] = token
            page = client.list_objects_v2(**kwargs)
            keys.extend(obj["Key"] for obj in page.get("Contents") or [])
            if not page.get("IsTruncated"):
                return sorted(keys)
            token = page.get("NextContinuationToken")

    # --- Parquet y JSON -----------------------------------------------------
    def read_parquet(self, key: str) -> pd.DataFrame:
        data = self.get(key)
        if data is None:
            return pd.DataFrame()
        return pd.read_parquet(io.BytesIO(data))

    def write_parquet(self, key: str, df: pd.DataFrame) -> None:
        buffer = io.BytesIO()
        df.to_parquet(buffer, index=False)
        self.put(key, buffer.getvalue())

    def read_json(self, key: str) -> dict | None:
        data = self.get(key)
        return json.loads(data.decode("utf-8")) if data is not None else None

    def write_json(self, key: str, payload: dict) -> None:
        self.put(key, json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"))


# --- Ultima fecha validada (design 9) --------------------------------------
def _validated_partitions(store: Store, estacion: str) -> list[str]:
    """Claves de `validated/` de la estacion, de la particion mas nueva a la mas vieja."""
    prefix = f"validated/{SINCA_HEADER}/estacion={_slug(estacion)}/"
    keys = [key for key in store.list(prefix) if key.endswith(DATA_FILE)]
    return sorted(keys, reverse=True)


def last_validated_dates(store: Store) -> dict[str, date]:
    """Ultima fecha con `pm25` o `pm10` no nulo en `validated/`, por estacion.

    Por estacion toma el maximo `timestamp` con algun target, recorriendo las
    particiones de la mas nueva a la mas vieja. Una estacion sin datos no
    aparece en el resultado.
    """
    dates: dict[str, date] = {}
    for estacion in STATIONS:
        for key in _validated_partitions(store, estacion):
            part = store.read_parquet(key)
            targets = [var for var in TARGET_VARS if var in part.columns]
            if part.empty or "timestamp" not in part.columns or not targets:
                continue
            mask = part[targets].notna().any(axis=1)
            if mask.any():
                latest = pd.Timestamp(part.loc[mask, "timestamp"].max())
                dates[estacion] = latest.date()
                break
    return dates


def last_validated_date(store: Store) -> date | None:
    """Minimo de `last_validated_dates` (la estacion mas atrasada) o `None`."""
    dates = last_validated_dates(store)
    return min(dates.values()) if dates else None


# --- Upsert ----------------------------------------------------------------
def upsert(existing: pd.DataFrame, new: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Mezcla por `keys` tomando el ultimo valor no nulo por columna."""
    if new.empty:
        return existing
    combined = pd.concat([existing, new], ignore_index=True, sort=False)
    combined["_seq"] = range(len(combined))
    merged = combined.groupby(keys, dropna=False, sort=True).last()
    merged = merged.drop(columns=["_seq"]).reset_index()
    return merged.sort_values(keys).reset_index(drop=True)


def _reason(layer: str, df: pd.DataFrame) -> dict:
    counts: dict[str, int] = {}
    if "motivo" in df.columns:
        counts = {str(k): int(v) for k, v in df["motivo"].value_counts().sort_index().items()}
    return {"layer": layer, "filas": int(len(df)), "motivos": counts}


def _write_partition(store: Store, layer: str, key: str, part: pd.DataFrame, keys: list[str]) -> None:
    existing = store.read_parquet(key)
    merged = upsert(existing, part, keys)
    store.write_parquet(key, merged)
    if layer == "quarantine":
        store.write_json(key.replace(DATA_FILE, REASON_FILE), _reason(layer, merged))


def _keys(base: list[str], part: pd.DataFrame, layer: str) -> list[str]:
    keys = list(base)
    if layer == "quarantine" and "motivo" in part.columns:
        keys.append("motivo")
    return keys


def write_sinca(store: Store, layer: str, df: pd.DataFrame) -> list[str]:
    if df.empty:
        return []
    work = df.copy()
    work["_year"] = work["timestamp"].dt.year
    work["_month"] = work["timestamp"].dt.month
    written: list[str] = []
    for (estacion, year, month), part in work.groupby(["estacion", "_year", "_month"], sort=True):
        part = part.drop(columns=["_year", "_month"])
        key = sinca_key(layer, estacion, year, month)
        _write_partition(store, layer, key, part, _keys(["estacion", "timestamp"], part, layer))
        written.append(key)
    return written


def write_open_meteo(store: Store, layer: str, df: pd.DataFrame) -> list[str]:
    if df.empty:
        return []
    work = df.copy()
    work["_year"] = work["timestamp"].dt.year
    work["_month"] = work["timestamp"].dt.month
    written: list[str] = []
    for (year, month), part in work.groupby(["_year", "_month"], sort=True):
        part = part.drop(columns=["_year", "_month"])
        key = open_meteo_key(layer, year, month)
        _write_partition(store, layer, key, part, _keys(["timestamp"], part, layer))
        written.append(key)
    return written


def write_feriados(store: Store, layer: str, df: pd.DataFrame) -> list[str]:
    if df.empty:
        return []
    work = df.copy()
    work["_year"] = pd.to_datetime(work["fecha"]).dt.year
    written: list[str] = []
    for year, part in work.groupby("_year", sort=True):
        part = part.drop(columns=["_year"])
        key = feriados_key(layer, year)
        _write_partition(store, layer, key, part, _keys(["fecha"], part, layer))
        written.append(key)
    return written
