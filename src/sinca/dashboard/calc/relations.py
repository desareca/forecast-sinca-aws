"""Cálculos de la página Relaciones (design 6).

Funciones puras, sin streamlit. Todo se calcula sobre la grilla horaria y con
pares completos (pairwise):

- Correlación entre las series (6 MP).
- ACF 0-168 h por serie.
- Correlación cruzada MP vs meteo (lag 0-72 h) y MP vs BLH (lag 0-72 h).
- Correlación de cada feature con el target, por serie.

Convención de lag: `correlacion(lag) = corr(MP(t), driver(t - lag))`, o sea un
lag positivo compara el MP con el driver `lag` horas antes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...features.build import FEATURE_COLUMNS, MET_COLUMNS
from . import to_long

MAX_ACF_LAG = 168
MAX_CROSS_LAG = 72
MIN_PAIRS = 2

ACF_COLUMNS = ("lag", "correlacion", "pares")
CROSS_COLUMNS = ("serie", "variable", "lag", "correlacion", "pares")
FEATURE_COLUMNS_OUT = ("serie", "feature", "correlacion", "pares")


def _serie_values(long: pd.DataFrame, serie: str) -> pd.Series:
    group = long[long["serie"] == serie]
    values = group.set_index("timestamp")["valor"].astype(float)
    return values[~values.index.duplicated()].sort_index()


def _grid(*indexes: pd.DatetimeIndex) -> pd.DatetimeIndex:
    starts = [index.min() for index in indexes if len(index)]
    ends = [index.max() for index in indexes if len(index)]
    if not starts:
        return pd.DatetimeIndex([])
    return pd.date_range(min(starts), max(ends), freq="h")


def _corr(x: pd.Series, y: pd.Series) -> tuple[float, int]:
    pairs = x.notna() & y.notna()
    total = int(pairs.sum())
    if total < MIN_PAIRS:
        return float("nan"), total
    return float(x[pairs].corr(y[pairs])), total


def series_correlation(long: pd.DataFrame) -> pd.DataFrame:
    """Matriz de correlación entre series (horaria, pares completos)."""
    if long is None or long.empty:
        return pd.DataFrame()
    pivot = long.pivot_table(
        index="timestamp", columns="serie", values="valor", aggfunc="mean"
    )
    corr = pivot.corr(min_periods=MIN_PAIRS)
    return corr.sort_index(axis=0).sort_index(axis=1)


def acf(long: pd.DataFrame, serie: str, max_lag: int = MAX_ACF_LAG) -> pd.DataFrame:
    """Autocorrelación de una serie en la grilla horaria, lags 0..`max_lag`."""
    values = _serie_values(long, serie) if long is not None and not long.empty else pd.Series(dtype=float)
    if values.empty:
        return pd.DataFrame(columns=ACF_COLUMNS)
    grid = pd.date_range(values.index.min(), values.index.max(), freq="h")
    values = values.reindex(grid)
    rows: list[dict] = []
    for lag in range(max_lag + 1):
        corr, pairs = _corr(values, values.shift(lag))
        rows.append({"lag": lag, "correlacion": corr, "pares": pairs})
    return pd.DataFrame(rows, columns=ACF_COLUMNS)


def cross_correlation(
    values: pd.Series,
    driver: pd.Series,
    max_lag: int = MAX_CROSS_LAG,
    variable: str = "driver",
) -> pd.DataFrame:
    """Correlación cruzada `corr(MP(t), driver(t - lag))`, lag 0..`max_lag`."""
    values = values.dropna().sort_index()
    driver = driver.dropna().sort_index()
    if values.empty or driver.empty:
        return pd.DataFrame(columns=("variable", *ACF_COLUMNS))
    grid = _grid(values.index, driver.index)
    values = values.reindex(grid)
    driver = driver.reindex(grid)
    rows: list[dict] = []
    for lag in range(max_lag + 1):
        corr, pairs = _corr(values, driver.shift(lag))
        rows.append({"variable": variable, "lag": lag, "correlacion": corr, "pares": pairs})
    return pd.DataFrame(rows, columns=("variable", *ACF_COLUMNS))


def _station_drivers(sinca: pd.DataFrame, estacion: str) -> pd.DataFrame:
    part = sinca[sinca["estacion"].astype(str) == estacion]
    if part.empty:
        return pd.DataFrame()
    part = part.dropna(subset=["timestamp"]).drop_duplicates("timestamp")
    columns = [column for column in MET_COLUMNS if column in part.columns]
    if not columns:
        return pd.DataFrame()
    return part.set_index("timestamp")[columns].astype(float).sort_index()


def mp_vs_meteo(sinca: pd.DataFrame, max_lag: int = MAX_CROSS_LAG) -> pd.DataFrame:
    """Correlación cruzada de cada serie MP con las variables meteo de su estación."""
    if sinca is None or sinca.empty:
        return pd.DataFrame(columns=CROSS_COLUMNS)
    long = to_long(sinca)
    frames: list[pd.DataFrame] = []
    for serie in sorted(long["serie"].unique()):
        estacion = str(long.loc[long["serie"] == serie, "estacion"].iloc[0])
        drivers = _station_drivers(sinca, estacion)
        if drivers.empty:
            continue
        values = _serie_values(long, serie)
        for column in drivers.columns:
            cross = cross_correlation(values, drivers[column], max_lag, column)
            cross["serie"] = serie
            frames.append(cross)
    if not frames:
        return pd.DataFrame(columns=CROSS_COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    return out[list(CROSS_COLUMNS)].sort_values(["variable", "serie", "lag"]).reset_index(drop=True)


def _blh(open_meteo: pd.DataFrame | None) -> pd.Series:
    if (
        open_meteo is None
        or open_meteo.empty
        or "boundary_layer_height" not in open_meteo.columns
    ):
        return pd.Series(dtype=float)
    series = (
        open_meteo.dropna(subset=["timestamp"])
        .drop_duplicates("timestamp")
        .set_index("timestamp")["boundary_layer_height"]
        .astype(float)
        .sort_index()
    )
    return series


def mp_vs_blh(
    sinca: pd.DataFrame,
    open_meteo: pd.DataFrame | None,
    max_lag: int = MAX_CROSS_LAG,
) -> pd.DataFrame:
    """Correlación cruzada de cada serie MP con la altura de capa límite."""
    blh = _blh(open_meteo)
    if sinca is None or sinca.empty or blh.empty:
        return pd.DataFrame(columns=CROSS_COLUMNS)
    long = to_long(sinca)
    frames: list[pd.DataFrame] = []
    for serie in sorted(long["serie"].unique()):
        cross = cross_correlation(_serie_values(long, serie), blh, max_lag, "blh")
        cross["serie"] = serie
        frames.append(cross)
    if not frames:
        return pd.DataFrame(columns=CROSS_COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    return out[list(CROSS_COLUMNS)].sort_values(["serie", "lag"]).reset_index(drop=True)


def feature_target_correlations(features: pd.DataFrame) -> pd.DataFrame:
    """Correlación de cada feature con el target, por serie, con el n de pares."""
    if features is None or features.empty or "target" not in features.columns:
        return pd.DataFrame(columns=FEATURE_COLUMNS_OUT)
    features_available = [column for column in FEATURE_COLUMNS if column in features.columns]
    rows: list[dict] = []
    for serie, group in features.groupby("serie", sort=True):
        target = pd.to_numeric(group["target"], errors="coerce")
        for feature in features_available:
            values = pd.to_numeric(group[feature], errors="coerce")
            corr, pairs = _corr(values, target)
            if pairs < MIN_PAIRS or np.isnan(corr):
                continue
            rows.append(
                {"serie": serie, "feature": feature, "correlacion": corr, "pares": pairs}
            )
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS_OUT)
