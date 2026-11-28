"""Test de Modelos: real contra predicho y error por mes (design 5).

Puro y sin streamlit: recibe las predicciones por campaña de
`dashboard/models.py` (`serie, ventana, tramo, timestamp, y_true, y_pred`).

- `hourly`: filas del tramo test de una serie, una por campaña.
- `monthly_error`: `rmse_pond` por mes local del test y campaña, con
  `sinca.train.metrics` (misma métrica y umbral que `compare`).
"""
from __future__ import annotations

import pandas as pd

from ...ingest.config import TIMEZONE
from ...train import config, metrics, partition

TEST = partition.TEST_WINDOW
METRICA = "rmse_pond"
HOURLY_COLUMNS: tuple[str, ...] = ("campana", "timestamp", "y_true", "y_pred")
MONTHLY_COLUMNS: tuple[str, ...] = ("campana", "mes", "valor", "n")


def _local(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(index)
    if index.tz is None:
        return index.tz_localize(TIMEZONE)
    return index.tz_convert(TIMEZONE)


def hourly(por_campana: dict[str, pd.DataFrame], serie: str) -> pd.DataFrame:
    """Horas del tramo test de `serie`, con el real y el predicho de cada campaña."""
    frames: list[pd.DataFrame] = []
    for campana, frame in por_campana.items():
        block = frame[(frame["serie"] == serie) & (frame["tramo"] == TEST)]
        if block.empty:
            continue
        frames.append(
            block[["timestamp", "y_true", "y_pred"]].assign(campana=str(campana))
        )
    if not frames:
        return pd.DataFrame(columns=list(HOURLY_COLUMNS))
    out = pd.concat(frames, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    return out[list(HOURLY_COLUMNS)].sort_values(
        ["campana", "timestamp"]
    ).reset_index(drop=True)


def monthly_error(
    por_campana: dict[str, pd.DataFrame], serie: str, metrica: str = METRICA
) -> pd.DataFrame:
    """`metrica` por mes local del test y campaña; NaN donde no hay filas."""
    data = hourly(por_campana, serie)
    campanas = [str(name) for name in pd.unique(data["campana"])]
    if data.empty:
        return pd.DataFrame(columns=list(MONTHLY_COLUMNS))
    pollutant = config.SERIES[serie][1]
    data = data.assign(
        mes=_local(pd.DatetimeIndex(data["timestamp"])).strftime("%Y-%m")
    )
    meses = sorted(data["mes"].unique())
    rows: list[dict] = []
    for campana in campanas:
        for mes in meses:
            block = data[(data["campana"] == campana) & (data["mes"] == mes)]
            value, n = metrics.evaluate(block["y_true"], block["y_pred"], pollutant)[
                metrica
            ]
            rows.append(
                {
                    "campana": campana,
                    "mes": str(mes),
                    "valor": float(value),
                    "n": int(n),
                }
            )
    return pd.DataFrame(rows, columns=list(MONTHLY_COLUMNS))
