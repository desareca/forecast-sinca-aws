"""Cálculos puros del dashboard (sin streamlit), con tests (design 4).

Cada módulo corresponde a una página: `quality`, `series`, `episodes`
(`relations`). Las páginas solo grafican lo que estas funciones devuelven.
"""
from __future__ import annotations

import pandas as pd

from ...ingest.config import TARGET_VARS

# Umbrales decisores por contaminante (ug/m3): target sobre el umbral = peso
# `w > 1` en la métrica de la Fase 4.
THRESHOLDS: dict[str, float] = {"pm10": 150.0, "pm25": 50.0}

# Separador de la etiqueta de serie (mismo formato que `features/build.py`).
SERIE_SEP = "|"

LONG_COLUMNS = ("serie", "estacion", "pollutant", "timestamp", "valor")


def to_long(sinca: pd.DataFrame, pollutants=None) -> pd.DataFrame:
    """SINCA ancho -> [serie, estacion, pollutant, timestamp, valor]."""
    if sinca is None or sinca.empty:
        return pd.DataFrame(columns=LONG_COLUMNS)
    pollutants = list(pollutants or TARGET_VARS)
    frames = []
    for pollutant in pollutants:
        if pollutant not in sinca.columns:
            continue
        part = sinca[["estacion", "timestamp", pollutant]].rename(
            columns={pollutant: "valor"}
        )
        part = part.assign(pollutant=pollutant)
        frames.append(part[["estacion", "pollutant", "timestamp", "valor"]])
    if not frames:
        return pd.DataFrame(columns=LONG_COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out = out.dropna(subset=["timestamp"]).drop_duplicates(
        ["estacion", "pollutant", "timestamp"]
    )
    out["serie"] = out["estacion"].astype(str) + SERIE_SEP + out["pollutant"].astype(str)
    return out[list(LONG_COLUMNS)].sort_values(["serie", "timestamp"]).reset_index(drop=True)
