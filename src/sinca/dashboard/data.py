"""Carga local de datos para el dashboard (design 3-4).

Lee `validated/` (SINCA, Open-Meteo, feriados) y `quarantine/` (incluido
`reason.json`) desde `SINCA_DATA_DIR` (default `data/`) con el `Store` de
carpeta.

El recorte por rango se aplica a la **entrada** (SINCA, Open-Meteo, feriados)
antes de construir las features, para que el target de fin de año no use datos
de 2026.

`st.cache_data` se usa solo en la carga y en las features. La clave incluye el
`mtime` de `.pull.json`, así un pull nuevo invalida la caché.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import streamlit as st

from ..features.build import build_features
from ..features.imputacion import Imputacion, imputar_meteo
from ..ingest.config import STATIONS, TIMEZONE
from ..ingest.store import DATA_FILE, REASON_FILE, Store
from ..train import config as train_config
from ..train import zona_frame
from .calc import meteo_imputacion

DEFAULT_DATA_DIR = "data/"
PULL_FILE = ".pull.json"
RANGOS = ("completo", "eda")

# Corte del rango "eda": todo dato con timestamp desde 2026-01-01 (Santiago)
# queda fuera, a propósito más estricto que el test del baseline.
EDA_CUTOFF = pd.Timestamp("2026-01-01", tz=TIMEZONE)

_SLUG_TO_STATION = {cfg["slug"]: name for name, cfg in STATIONS.items()}


# --- Rutas y marca del pull ---------------------------------------------------


def data_dir() -> Path:
    """Carpeta local de datos (`SINCA_DATA_DIR`, default `data/`)."""
    return Path(os.environ.get("SINCA_DATA_DIR", DEFAULT_DATA_DIR))


def pull_info(directory: Path | None = None) -> dict:
    """Contenido de `.pull.json` o `{}` si todavía no hubo pull."""
    path = (directory or data_dir()) / PULL_FILE
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def pull_stamp(directory: Path | None = None) -> str:
    """Marca de la caché: `mtime` de `.pull.json` (o `sin_pull`)."""
    path = (directory or data_dir()) / PULL_FILE
    return str(path.stat().st_mtime_ns) if path.is_file() else "sin_pull"


# --- Recorte por rango --------------------------------------------------------


def clip(df: pd.DataFrame, rango: str) -> pd.DataFrame:
    """Recorta la entrada según el rango de la página ("completo" o "eda")."""
    if rango not in RANGOS:
        raise ValueError(f"Rango desconocido: {rango!r} (usar {RANGOS}).")
    if df is None or df.empty or rango == "completo":
        return df
    if "timestamp" in df.columns:
        timestamps = pd.to_datetime(df["timestamp"])
        if timestamps.dt.tz is None:
            timestamps = timestamps.dt.tz_localize(TIMEZONE)
        return df[timestamps < EDA_CUTOFF]
    if "fecha" in df.columns:
        return df[pd.to_datetime(df["fecha"]).dt.date < EDA_CUTOFF.date()]
    return df


# --- Lectura de las capas -----------------------------------------------------


def _files(store: Store, prefix: str, suffix: str = DATA_FILE) -> list[str]:
    return [key for key in store.list(prefix) if key.endswith(suffix)]


def _read_sinca(directory: str) -> pd.DataFrame:
    store = Store(directory)
    frames = [store.read_parquet(key) for key in _files(store, "validated/sinca/")]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values(["estacion", "timestamp"]).reset_index(drop=True)


def _read_open_meteo(directory: str) -> pd.DataFrame:
    store = Store(directory)
    frames = [store.read_parquet(key) for key in _files(store, "validated/open_meteo/")]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def _read_feriados(directory: str) -> pd.DataFrame:
    store = Store(directory)
    frames = [store.read_parquet(key) for key in _files(store, "validated/feriados/")]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    return df.drop_duplicates("fecha").sort_values("fecha").reset_index(drop=True)


def _read_quarantine(directory: str) -> pd.DataFrame:
    store = Store(directory)
    frames = [store.read_parquet(key) for key in _files(store, "quarantine/sinca/")]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df.sort_values(["estacion", "timestamp"]).reset_index(drop=True)


def _station_from_key(key: str) -> str:
    match = re.search(r"estacion=([^/]+)", key)
    slug = match.group(1) if match else "desconocida"
    return _SLUG_TO_STATION.get(slug, slug)


def _read_reasons(directory: str) -> pd.DataFrame:
    store = Store(directory)
    rows: list[dict] = []
    for key in _files(store, "quarantine/", suffix=REASON_FILE):
        payload = store.read_json(key) or {}
        estacion = _station_from_key(key)
        for motivo, filas in (payload.get("motivos") or {}).items():
            rows.append({"estacion": estacion, "motivo": str(motivo), "filas": int(filas)})
    if not rows:
        return pd.DataFrame(columns=["estacion", "motivo", "filas"])
    return (
        pd.DataFrame(rows)
        .groupby(["estacion", "motivo"], as_index=False)["filas"]
        .sum()
        .sort_values(["estacion", "motivo"])
        .reset_index(drop=True)
    )


_READERS = {
    "sinca": _read_sinca,
    "open_meteo": _read_open_meteo,
    "feriados": _read_feriados,
    "quarantine": _read_quarantine,
}


# --- Carga cacheada -----------------------------------------------------------


@st.cache_data(show_spinner=False)
def _load_layer(directory: str, stamp: str, rango: str, layer: str) -> pd.DataFrame:
    return clip(_READERS[layer](directory), rango)


@st.cache_data(show_spinner=False)
def _load_features_cached(directory: str, stamp: str, rango: str) -> pd.DataFrame:
    return build_features(
        clip(_read_sinca(directory), rango),
        clip(_read_open_meteo(directory), rango),
        clip(_read_feriados(directory), rango),
    )


@st.cache_data(show_spinner=False)
def _load_reasons_cached(directory: str, stamp: str) -> pd.DataFrame:
    return _read_reasons(directory)


@st.cache_data(show_spinner=False)
def _load_meteo_zona_cached(directory: str, stamp: str) -> zona_frame.ZonaFrame:
    return zona_frame.load(
        Store(directory), entradas=("meteo",), series_meteo="regla_b"
    )


@st.cache_data(show_spinner=False)
def _load_observado_cached(
    directory: str, stamp: str, serie: str
) -> pd.Series:
    """SINCA observado de una sola serie, leyendo solo su estación y variable."""
    estacion, pollutant = train_config.SERIES[serie]
    slug = STATIONS[estacion]["slug"]
    base = Path(directory) / "validated" / "sinca" / f"estacion={slug}"
    frames: list[pd.DataFrame] = []
    paths = sorted(base.rglob(DATA_FILE)) if base.is_dir() else []
    for path in paths:
        try:
            tabla = pq.ParquetFile(path).read(
                columns=["timestamp", pollutant]
            ).to_pandas()
        except (OSError, ValueError, KeyError):
            continue
        if not tabla.empty:
            frames.append(tabla)
    if not frames:
        return pd.Series(dtype=float)
    df = pd.concat(frames, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    valores = (
        df.dropna(subset=["timestamp"])
        .drop_duplicates("timestamp", keep="last")
        .sort_values("timestamp")
        .set_index("timestamp")[pollutant]
        .astype(float)
    )
    valores.index.name = "timestamp"
    return valores


def load_observado(serie: str) -> pd.Series:
    """Valores observados de una serie de `validated/sinca/`."""
    return _load_observado_cached(str(data_dir()), pull_stamp(), str(serie))


@st.cache_data(show_spinner=False)
def _load_imputacion_cached(directory: str, stamp: str) -> Imputacion:
    return imputar_meteo(meteo_imputacion.ancho_meteo(load_sinca("completo")), fit=None)


@st.cache_data(show_spinner=False)
def _load_calidad_imputacion_cached(
    directory: str, stamp: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    return meteo_imputacion.evaluar(meteo_imputacion.ancho_meteo(load_sinca("completo")))


def load_sinca(rango: str = "completo") -> pd.DataFrame:
    return _load_layer(str(data_dir()), pull_stamp(), rango, "sinca")


def load_open_meteo(rango: str = "completo") -> pd.DataFrame:
    return _load_layer(str(data_dir()), pull_stamp(), rango, "open_meteo")


def load_feriados(rango: str = "completo") -> pd.DataFrame:
    return _load_layer(str(data_dir()), pull_stamp(), rango, "feriados")


def load_quarantine() -> pd.DataFrame:
    return _load_layer(str(data_dir()), pull_stamp(), "completo", "quarantine")


def load_quarantine_reasons() -> pd.DataFrame:
    """Cuarentenas agregadas por estación y motivo, desde `reason.json`."""
    return _load_reasons_cached(str(data_dir()), pull_stamp())


def load_features(rango: str = "eda") -> pd.DataFrame:
    """Dataset supervisado sobre la entrada recortada por rango."""
    return _load_features_cached(str(data_dir()), pull_stamp(), rango)


def load_meteo_zona() -> zona_frame.ZonaFrame:
    """`ZonaFrame` con la meteo y las series de MP que usaría el DMDc.

    `meteo` son las series de la regla B; `values` y `observado`, las 6 de MP.
    Solo lectura de `validated/`: no escribe nada.
    """
    return _load_meteo_zona_cached(str(data_dir()), pull_stamp())


def load_imputacion() -> Imputacion:
    """`Imputacion` de las 12 series de meteo desde SINCA completo.

    Corre `imputar_meteo` con todo el historial (`fit = None`). Solo lectura de
    `validated/`: no escribe nada.
    """
    return _load_imputacion_cached(str(data_dir()), pull_stamp())


def load_calidad_imputacion() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tabla de error en huecos artificiales y tabla de ajustes de la vecina."""
    return _load_calidad_imputacion_cached(str(data_dir()), pull_stamp())

