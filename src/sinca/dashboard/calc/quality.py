"""Cálculos de la página Calidad (design 6).

Funciones puras, sin streamlit:

- Resumen por serie: primera y última fecha, horas esperadas y con dato,
  completitud y cuarentenas.
- Completitud mensual (serie x mes) para el heatmap.
- Huecos más largos del target (inicio, fin, horas), top 10 por serie.
- Cuarentenas por motivo y estación a partir de `reason.json`.

"Horas esperadas" se mide dentro del tramo cubierto por la propia serie, así la
completitud refleja huecos y no los bordes del periodo.
"""
from __future__ import annotations

import pandas as pd

from ...ingest.config import TARGET_VARS
from . import SERIE_SEP

SUMMARY_COLUMNS = (
    "serie",
    "estacion",
    "pollutant",
    "primera",
    "ultima",
    "horas_esperadas",
    "horas_con_dato",
    "completitud",
    "cuarentenas",
)
MONTHLY_COLUMNS = ("serie", "mes", "horas_esperadas", "horas_con_dato", "completitud")
GAP_COLUMNS = ("serie", "inicio", "fin", "horas")


def _long(sinca: pd.DataFrame, pollutants=None) -> pd.DataFrame:
    """SINCA ancho -> [serie, estacion, pollutant, timestamp, valor]."""
    columns = ["serie", "estacion", "pollutant", "timestamp", "valor"]
    if sinca is None or sinca.empty:
        return pd.DataFrame(columns=columns)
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
        return pd.DataFrame(columns=columns)
    out = pd.concat(frames, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    out = out.dropna(subset=["timestamp"]).drop_duplicates(["estacion", "pollutant", "timestamp"])
    out["serie"] = out["estacion"].astype(str) + SERIE_SEP + out["pollutant"].astype(str)
    return out[columns].sort_values(["serie", "timestamp"]).reset_index(drop=True)


def _quarantine_count(quarantine: pd.DataFrame | None, estacion: str, pollutant: str) -> int:
    """Filas en cuarentena de una serie (`motivo` = `<variable>:<regla>`)."""
    if quarantine is None or quarantine.empty or "motivo" not in quarantine.columns:
        return 0
    rows = quarantine[quarantine["estacion"].astype(str) == estacion]
    prefix = f"{pollutant}:"
    return int(rows["motivo"].astype(str).str.startswith(prefix).sum())


def _hourly(values: pd.Series) -> tuple[pd.DatetimeIndex, int]:
    """Grilla horaria entre la primera y la última hora con dato."""
    grid = pd.date_range(values.index.min(), values.index.max(), freq="h")
    return grid, len(grid)


def series_summary(
    sinca: pd.DataFrame,
    quarantine: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Una fila por serie con cobertura y cuarentenas."""
    long = _long(sinca)
    rows: list[dict] = []
    for serie, group in long.groupby("serie", sort=True):
        values = (
            group.set_index("timestamp")["valor"].dropna().sort_index()
        )
        if values.empty:
            continue
        grid, esperadas = _hourly(values)
        con_dato = int(values.reindex(grid).notna().sum())
        estacion = str(group["estacion"].iloc[0])
        pollutant = str(group["pollutant"].iloc[0])
        rows.append(
            {
                "serie": serie,
                "estacion": estacion,
                "pollutant": pollutant,
                "primera": values.index.min(),
                "ultima": values.index.max(),
                "horas_esperadas": esperadas,
                "horas_con_dato": con_dato,
                "completitud": con_dato / esperadas,
                "cuarentenas": _quarantine_count(quarantine, estacion, pollutant),
            }
        )
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


def monthly_completeness(sinca: pd.DataFrame) -> pd.DataFrame:
    """Completitud de cada serie en cada mes (local), dentro de su tramo."""
    long = _long(sinca)
    rows: list[dict] = []
    for serie, group in long.groupby("serie", sort=True):
        values = group.set_index("timestamp")["valor"].dropna().sort_index()
        if values.empty:
            continue
        grid, _ = _hourly(values)
        esperadas = (
            pd.Series(1, index=grid.tz_localize(None).to_period("M"))
            .groupby(level=0)
            .sum()
        )
        con_dato = (
            pd.Series(1, index=values.index.tz_localize(None).to_period("M"))
            .groupby(level=0)
            .sum()
        )
        for mes, esperadas_mes in esperadas.items():
            dato = int(con_dato.get(mes, 0))
            rows.append(
                {
                    "serie": serie,
                    "mes": mes,
                    "horas_esperadas": int(esperadas_mes),
                    "horas_con_dato": dato,
                    "completitud": dato / int(esperadas_mes),
                }
            )
    return pd.DataFrame(rows, columns=MONTHLY_COLUMNS)


def target_gaps(features: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Huecos del target sobre la grilla horaria, top `top` por serie."""
    if features is None or features.empty:
        return pd.DataFrame(columns=GAP_COLUMNS)
    rows: list[dict] = []
    for serie, group in features.groupby("serie", sort=True):
        stamps = pd.DatetimeIndex(pd.to_datetime(group["timestamp"]).unique()).sort_values()
        if len(stamps) < 2:
            continue
        grid = pd.date_range(stamps.min(), stamps.max(), freq="h")
        missing = grid.difference(stamps)
        if missing.empty:
            continue
        frame = pd.DataFrame({"timestamp": missing})
        deltas = frame["timestamp"].astype("int64").diff()
        frame["tramo"] = (deltas != 3_600_000_000_000).cumsum()
        for _, run in frame.groupby("tramo"):
            rows.append(
                {
                    "serie": serie,
                    "inicio": run["timestamp"].min(),
                    "fin": run["timestamp"].max(),
                    "horas": int(len(run)),
                }
            )
    out = pd.DataFrame(rows, columns=GAP_COLUMNS)
    if out.empty:
        return out
    out = out.sort_values(["serie", "horas"], ascending=[True, False])
    return out.groupby("serie", sort=True).head(top).reset_index(drop=True)


def quarantine_matrix(reasons: pd.DataFrame) -> pd.DataFrame:
    """Cuarentenas por estación (filas) y motivo (columnas), desde `reason.json`."""
    if reasons is None or reasons.empty:
        return pd.DataFrame()
    return (
        reasons.pivot_table(
            index="estacion",
            columns="motivo",
            values="filas",
            aggfunc="sum",
            fill_value=0,
        )
        .astype(int)
        .sort_index()
    )
