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

from ...features.build import FEATURE_COLUMNS, MET_COLUMNS, TARGET_COLUMN
from ...ingest.config import TARGET_VARS
from . import to_long
from . import episodes as episodes_calc
from . import series as series_calc

MAX_ACF_LAG = 168
MAX_CROSS_LAG = 72
MIN_PAIRS = 2
# Sin scipy en la imagen: Pearson y Spearman (rango + Pearson). Kendall
# necesita scipy, que sería una dependencia nueva.
CORRELATION_METHODS = ("pearson", "spearman")

ACF_COLUMNS = ("lag", "correlacion", "pares")
CROSS_COLUMNS = ("serie", "variable", "lag", "correlacion", "pares")
FEATURE_COLUMNS_OUT = ("serie", "feature", "correlacion", "pares")


def _serie_values(long: pd.DataFrame, serie: str) -> pd.Series:
    group = long[long["serie"] == serie]
    values = group.set_index("timestamp")["valor"].astype(float)
    return values[~values.index.duplicated()].sort_index()


def _grid(*indexes: pd.DatetimeIndex, freq: str = "h") -> pd.DatetimeIndex:
    starts = [index.min() for index in indexes if len(index)]
    ends = [index.max() for index in indexes if len(index)]
    if not starts:
        return pd.DatetimeIndex([])
    return pd.date_range(min(starts), max(ends), freq=freq)


def _check_method(method: str) -> None:
    if method not in CORRELATION_METHODS:
        raise ValueError(f"Método desconocido: {method!r} (usar {CORRELATION_METHODS}).")


def _corr(x: pd.Series, y: pd.Series, method: str = "pearson") -> tuple[float, int]:
    _check_method(method)
    pairs = x.notna() & y.notna()
    total = int(pairs.sum())
    if total < MIN_PAIRS:
        return float("nan"), total
    x, y = x[pairs], y[pairs]
    if method == "spearman":
        x, y = x.rank(), y.rank()
    return float(x.corr(y)), total


def series_correlation(long: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Matriz de correlación entre series (horaria, pares completos)."""
    _check_method(method)
    if long is None or long.empty:
        return pd.DataFrame()
    pivot = long.pivot_table(
        index="timestamp", columns="serie", values="valor", aggfunc="mean"
    )
    if method == "spearman":
        pivot = pivot.rank()
    corr = pivot.corr(min_periods=MIN_PAIRS)
    return corr.sort_index(axis=0).sort_index(axis=1)


def acf(
    long: pd.DataFrame,
    serie: str,
    max_lag: int = MAX_ACF_LAG,
    method: str = "pearson",
    freq: str = "h",
) -> pd.DataFrame:
    """Autocorrelación de una serie en la grilla `freq` (horaria o diaria), lags 0..`max_lag`."""
    _check_method(method)
    values = _serie_values(long, serie) if long is not None and not long.empty else pd.Series(dtype=float)
    if values.empty:
        return pd.DataFrame(columns=ACF_COLUMNS)
    grid = pd.date_range(values.index.min(), values.index.max(), freq=freq)
    values = values.reindex(grid)
    rows: list[dict] = []
    for lag in range(max_lag + 1):
        corr, pairs = _corr(values, values.shift(lag), method)
        rows.append({"lag": lag, "correlacion": corr, "pares": pairs})
    return pd.DataFrame(rows, columns=ACF_COLUMNS)


def pacf_from_acf(acf_values: np.ndarray) -> np.ndarray:
    """PACF por recursión de Durbin-Levinson, a partir de la ACF con lag 0 en `[0]`.

    Devuelve un arreglo del mismo largo: `[0]` = 1 y `[k]` = correlación parcial
    de lag `k`. Si la ACF tiene huecos, los lags desde el primer NaN quedan NaN.
    """
    r = np.asarray(acf_values, dtype=float)
    out = np.full(len(r), np.nan)
    if len(r) == 0:
        return out
    out[0] = 1.0
    phi = np.zeros(len(r))
    for k in range(1, len(r)):
        if np.isnan(r[k]):
            break
        if k == 1:
            phi_kk = r[1]
        else:
            num = r[k] - np.dot(phi[1:k], r[k - 1 : 0 : -1])
            den = 1.0 - np.dot(phi[1:k], r[1:k])
            if den == 0 or np.isnan(den):
                break
            phi_kk = num / den
        prev = phi.copy()
        phi[k] = phi_kk
        for j in range(1, k):
            phi[j] = prev[j] - phi_kk * prev[k - j]
        out[k] = phi_kk
    return out


def pacf(
    long: pd.DataFrame,
    serie: str,
    max_lag: int = MAX_ACF_LAG,
    method: str = "pearson",
    freq: str = "h",
) -> pd.DataFrame:
    """Autocorrelación parcial de una serie, lags 0..`max_lag` (desde la ACF)."""
    base = acf(long, serie, max_lag, method, freq)
    if base.empty:
        return pd.DataFrame(columns=ACF_COLUMNS)
    values = pacf_from_acf(base["correlacion"].to_numpy())
    return pd.DataFrame(
        {"lag": base["lag"], "correlacion": values, "pares": base["pares"]},
        columns=ACF_COLUMNS,
    )


def cross_correlation(
    values: pd.Series,
    driver: pd.Series,
    max_lag: int = MAX_CROSS_LAG,
    variable: str = "driver",
    method: str = "pearson",
    freq: str = "h",
) -> pd.DataFrame:
    """Correlación cruzada `corr(MP(t), driver(t - lag))`, lag 0..`max_lag`."""
    _check_method(method)
    values = values.dropna().sort_index()
    driver = driver.dropna().sort_index()
    if values.empty or driver.empty:
        return pd.DataFrame(columns=("variable", *ACF_COLUMNS))
    grid = _grid(values.index, driver.index, freq=freq)
    values = values.reindex(grid)
    driver = driver.reindex(grid)
    rows: list[dict] = []
    for lag in range(max_lag + 1):
        corr, pairs = _corr(values, driver.shift(lag), method)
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


def mp_vs_meteo(
    sinca: pd.DataFrame,
    max_lag: int = MAX_CROSS_LAG,
    method: str = "pearson",
    freq: str = "h",
) -> pd.DataFrame:
    """Correlación cruzada de cada serie MP con las variables meteo de su estación."""
    _check_method(method)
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
            cross = cross_correlation(values, drivers[column], max_lag, column, method, freq)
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
    method: str = "pearson",
    freq: str = "h",
) -> pd.DataFrame:
    """Correlación cruzada de cada serie MP con la altura de capa límite."""
    _check_method(method)
    blh = _blh(open_meteo)
    if sinca is None or sinca.empty or blh.empty:
        return pd.DataFrame(columns=CROSS_COLUMNS)
    long = to_long(sinca)
    frames: list[pd.DataFrame] = []
    for serie in sorted(long["serie"].unique()):
        cross = cross_correlation(_serie_values(long, serie), blh, max_lag, "blh", method, freq)
        cross["serie"] = serie
        frames.append(cross)
    if not frames:
        return pd.DataFrame(columns=CROSS_COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    return out[list(CROSS_COLUMNS)].sort_values(["serie", "lag"]).reset_index(drop=True)


def feature_target_correlations(
    features: pd.DataFrame, method: str = "pearson"
) -> pd.DataFrame:
    """Correlación de cada feature con el target, por serie, con el n de pares."""
    _check_method(method)
    if features is None or features.empty or "target" not in features.columns:
        return pd.DataFrame(columns=FEATURE_COLUMNS_OUT)
    features_available = [column for column in FEATURE_COLUMNS if column in features.columns]
    rows: list[dict] = []
    for serie, group in features.groupby("serie", sort=True):
        target = pd.to_numeric(group["target"], errors="coerce")
        for feature in features_available:
            values = pd.to_numeric(group[feature], errors="coerce")
            corr, pairs = _corr(values, target, method)
            if pairs < MIN_PAIRS or np.isnan(corr):
                continue
            rows.append(
                {"serie": serie, "feature": feature, "correlacion": corr, "pares": pairs}
            )
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS_OUT)


def icap_vs_series(sinca: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    """Matriz diaria entre `ICAP_zona` y el promedio diario de cada serie.

    El ICAP oficial es diario, así que esta matriz va a resolución diaria y no
    se mezcla con las horarias.
    """
    _check_method(method)
    if sinca is None or sinca.empty:
        return pd.DataFrame()
    long = to_long(sinca)
    if long.empty:
        return pd.DataFrame()
    columns: dict[str, pd.Series] = {}
    for serie in sorted(long["serie"].unique()):
        daily = series_calc.daily_mean(long, serie)
        if daily.empty:
            continue
        columns[str(serie)] = daily.set_index("fecha")["valor"]
    zone = episodes_calc.zone_icap(episodes_calc.daily_icap(sinca))
    if zone.empty or not columns:
        return pd.DataFrame()
    columns["ICAP_zona"] = zone.set_index("fecha")["icap_zona"]
    wide = pd.DataFrame(columns).sort_index()
    if method == "spearman":
        wide = wide.rank()
    return wide.corr(min_periods=MIN_PAIRS)


def _day_key(timestamps: pd.Series) -> np.ndarray:
    """Día calendario de Santiago (sin zona), como en las series diarias."""
    index = pd.DatetimeIndex(pd.to_datetime(timestamps))
    return series_calc._wall(index).normalize().to_numpy()


def _daily_means(
    df: pd.DataFrame, keys: list[str], columns: list[str], min_hours: int
) -> pd.DataFrame:
    """Promedio por día de `columns`, por `keys`, con al menos `min_hours` filas."""
    part = df.dropna(subset=["timestamp"]).copy()
    part["dia"] = _day_key(part["timestamp"])
    present = [column for column in columns if column in part.columns]
    grouped = part.groupby([*keys, "dia"])
    out = grouped[present].mean()
    horas = grouped.size().reindex(out.index).to_numpy()
    out = out[horas >= min_hours]
    return out.reset_index().rename(columns={"dia": "timestamp"})


def daily_wide(sinca: pd.DataFrame, min_hours: int = series_calc.MIN_HOURS_DAY) -> pd.DataFrame:
    """SINCA horario -> diario por estación (MP y meteo), para los modos semanal y mensual."""
    if sinca is None or sinca.empty:
        return pd.DataFrame()
    return _daily_means(sinca, ["estacion"], [*TARGET_VARS, *MET_COLUMNS], min_hours)


def daily_open_meteo(
    open_meteo: pd.DataFrame | None, min_hours: int = series_calc.MIN_HOURS_DAY
) -> pd.DataFrame:
    """Open-Meteo horario -> BLH diaria."""
    if open_meteo is None or open_meteo.empty:
        return pd.DataFrame()
    return _daily_means(open_meteo, [], ["boundary_layer_height"], min_hours)


def daily_features(features: pd.DataFrame, min_hours: int = series_calc.MIN_HOURS_DAY) -> pd.DataFrame:
    """Features horarias -> diarias por serie (features y target promediados por día)."""
    if features is None or features.empty:
        return pd.DataFrame()
    return _daily_means(
        features, ["serie"], [*FEATURE_COLUMNS, TARGET_COLUMN], min_hours
    )
