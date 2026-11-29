"""Lectura de `validated/` y features de una serie.

El runner no usa `dashboard/data.py` (importa streamlit): lee las particiones
de `validated/` con el `Store` de la ingesta y arma las features con
`build_features`. El frame queda indexado por timestamp horario con `value`
(la concentracion en `t`) y `target` (`mean(y(t+1 ... t+24h))`).
"""
from __future__ import annotations

import pandas as pd

from ..features.build import TARGET_COLUMN, build_features
from ..ingest.config import STATIONS
from ..ingest.store import DATA_FILE, Store

SINCA_PREFIX = "validated/sinca"
OPEN_METEO_PREFIX = "validated/open_meteo"
FERIADOS_PREFIX = "validated/feriados"


def _keys(store: Store, prefix: str) -> list[str]:
    return [key for key in store.list(prefix) if key.endswith(DATA_FILE)]


def _read(store: Store, keys: list[str]) -> pd.DataFrame:
    frames = [frame for frame in (store.read_parquet(key) for key in keys) if not frame.empty]
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_validated(
    store: Store, estaciones: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """SINCA de las estaciones, Open-Meteo y feriados de `validated/`."""
    sinca_keys = [
        key
        for estacion in estaciones
        for key in _keys(store, f"{SINCA_PREFIX}/estacion={STATIONS[estacion]['slug']}/")
    ]
    return (
        _read(store, sinca_keys),
        _read(store, _keys(store, f"{OPEN_METEO_PREFIX}/")),
        _read(store, _keys(store, f"{FERIADOS_PREFIX}/")),
    )


def values_series(sinca: pd.DataFrame, estacion: str, pollutant: str) -> pd.Series:
    """Concentracion de una serie en la grilla de sus timestamps (huecos en NaN)."""
    return (
        sinca[sinca["estacion"] == estacion][["timestamp", pollutant]]
        .dropna(subset=["timestamp"])
        .drop_duplicates("timestamp", keep="last")
        .sort_values("timestamp")
        .set_index("timestamp")[pollutant]
        .astype(float)
    )


def series_frame(
    sinca: pd.DataFrame,
    open_meteo: pd.DataFrame | None,
    feriados: pd.DataFrame | None,
    estacion: str,
    pollutant: str,
) -> pd.DataFrame:
    """Features de una serie, indexadas por timestamp."""
    features = build_features(
        sinca, open_meteo, feriados, stations=[estacion], pollutants=[pollutant]
    )
    if features.empty:
        raise ValueError(f"sin filas para {estacion}/{pollutant} en validated/")

    values = values_series(sinca, estacion, pollutant)
    features["timestamp"] = pd.to_datetime(features["timestamp"])
    features["value"] = values.reindex(features["timestamp"]).to_numpy()

    frame = features.set_index("timestamp").sort_index()
    frame.index.name = "timestamp"
    return frame


def load_frame(store: Store, estacion: str, pollutant: str) -> pd.DataFrame:
    """Lee `validated/` y devuelve el frame de la serie."""
    sinca, open_meteo, feriados = load_validated(store, [estacion])
    return series_frame(sinca, open_meteo, feriados, estacion, pollutant)
