"""Feature engineering del baseline (port de `forecast-sinca-aws-ref`).

Construye el dataset supervisado por serie (MP2.5/MP10 x 3 estaciones) desde
los datasets validados: SINCA por estacion, Open-Meteo y feriados.

Features por serie:

- Lags de la serie propia: `t-1h`, `t-24h`, `t-48h`, `t-72h`, `t-168h`.
- Meteorologia (misma estacion) con lag `t-24h`: temp, humedad, presion,
  velocidad de viento y radiacion. Las variables met ausentes por estacion
  (p. ej. `glob` en Las Encinas) quedan en `NaN` antes del lag.
- Altura de capa limite (Open-Meteo): valor actual + lag `t-24h`.
- Feriados (flag binario), dia de semana ciclico (sin/cos), ventana GEC (flag).
- Fourier (una armonica sin/cos por periodicidad): diaria (24 h), semanal
  (168 h) y anual (365.25 dias).

Target por serie: promedio movil de 24 h a `t+24h`, `mean(MP(t+1 ... t+24h))`.

Las series se reindexan a una grilla horaria completa antes de aplicar los
lags, de modo que `t-24h` sea literalmente 24 horas antes (y no 24 filas antes
si hay huecos en el historico).

Sin particion ni ventanas: eso es del change del baseline (`005`).
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ..ingest.config import STATIONS, TARGET_VARS

log = logging.getLogger(__name__)

# --- Constantes de features --------------------------------------------------

# Lags de la serie propia (horas).
LAGS_HOURS: tuple[int, ...] = (1, 24, 48, 72, 168)

# Meteorologia (misma estacion) con lag 24 h. `wdir` queda fuera: ninguna de
# las 3 estaciones la publica en SINCA.
MET_LAG_HOURS = 24
MET_COLUMNS: tuple[str, ...] = ("temp", "rhum", "pres", "wspd", "glob")

# Altura de capa limite: valor actual + lag 24 h.
BLH_LAG_HOURS = 24

# Target: promedio movil de 24 h a t+24 h.
TARGET_HORIZON_HOURS = 24
ROLLING_TARGET_HOURS = 24

# Fourier: una armonica (sin/cos) por periodicidad, en horas.
FOURIER_PERIODS_HOURS: dict[str, float] = {
    "daily": 24.0,
    "weekly": 168.0,
    "annual": 365.25 * 24.0,
}

# Ventana GEC (gestion de episodios criticos): 1 abril - 15 septiembre.
GEC_START = (4, 1)
GEC_END = (9, 15)

IDENTITY_COLUMNS: tuple[str, ...] = ("estacion", "pollutant", "timestamp")
TARGET_COLUMN = "target"

# Calendario compartido con DMDc: la hora (armonica diaria), el dia de la
# semana, feriado y ventana GEC. Columnas conocidas a futuro.
CALENDARIO_COLS: tuple[str, ...] = (
    "fourier_daily_sin",
    "fourier_daily_cos",
    "dow_sin",
    "dow_cos",
    "is_holiday",
    "gec_window",
)

FEATURE_COLUMNS: tuple[str, ...] = (
    tuple(f"lag_{h}h" for h in LAGS_HOURS)
    + tuple(f"met_{c}_lag24" for c in MET_COLUMNS)
    + ("blh", "blh_lag24")
    + ("is_holiday", "gec_window", "dow_sin", "dow_cos")
    + tuple(
        f"fourier_{name}_{fn}"
        for name in FOURIER_PERIODS_HOURS
        for fn in ("sin", "cos")
    )
)


# --- Helpers -----------------------------------------------------------------


def _holiday_dates(feriados: pd.DataFrame | None) -> set:
    if feriados is None or feriados.empty or "fecha" not in feriados.columns:
        return set()
    return set(pd.to_datetime(feriados["fecha"]).dt.date)


def holiday_dates(feriados: pd.DataFrame | None) -> set:
    """Fechas de feriado (locales) de la tabla `feriados`."""
    return _holiday_dates(feriados)


def _blh_series(open_meteo: pd.DataFrame | None) -> pd.Series:
    if (
        open_meteo is None
        or open_meteo.empty
        or "boundary_layer_height" not in open_meteo.columns
    ):
        return pd.Series(dtype=float)
    series = open_meteo.set_index("timestamp")["boundary_layer_height"].astype(float)
    series = series[~series.index.duplicated()].sort_index()
    return series


def _to_hours(index: pd.DatetimeIndex) -> np.ndarray:
    """Horas desde epoch (UTC) para una `DatetimeIndex` tz-aware o naive."""
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    return index.astype("int64").to_numpy() / 3.6e12


# --- Construccion de features ------------------------------------------------


def calendar_features(
    index: pd.DatetimeIndex, holiday_dates: set
) -> pd.DataFrame:
    """Calendario analitico de un indice horario (design 3 del DMDc).

    Devuelve `CALENDARIO_COLS` con los mismos valores que las features de
    LightGBM. `fourier_daily` se mide en horas UTC (como la referencia); el
    dia de semana, el feriado y GEC usan la fecha local del indice.
    """
    index = pd.DatetimeIndex(index)
    cal = pd.DataFrame(index=index)

    cal["is_holiday"] = pd.Index(index.date).isin(holiday_dates).astype(int)
    month_day = index.month * 100 + index.day
    gec_start = GEC_START[0] * 100 + GEC_START[1]
    gec_end = GEC_END[0] * 100 + GEC_END[1]
    cal["gec_window"] = ((month_day >= gec_start) & (month_day <= gec_end)).astype(int)

    dow_angle = 2.0 * np.pi * index.dayofweek / 7.0
    cal["dow_sin"] = np.sin(dow_angle)
    cal["dow_cos"] = np.cos(dow_angle)

    angle = 2.0 * np.pi * _to_hours(index) / FOURIER_PERIODS_HOURS["daily"]
    cal["fourier_daily_sin"] = np.sin(angle)
    cal["fourier_daily_cos"] = np.cos(angle)
    return cal[list(CALENDARIO_COLS)]


def _station_base(
    station_df: pd.DataFrame,
    blh: pd.Series,
    holiday_dates: set,
) -> pd.DataFrame:
    """Features independientes del contaminante, indexado por timestamp horario."""
    # Las variables met disponibles difieren por estacion: se crean como `NaN`
    # las que falten (p. ej. `glob` en Las Encinas) para mantener
    # `FEATURE_COLUMNS` uniforme. Los modelos toleran los `NaN`.
    missing = [column for column in MET_COLUMNS if column not in station_df.columns]
    if missing:
        log.info(
            "Variables met ausentes en la estacion; se rellenan con NaN: %s",
            ", ".join(missing),
        )
    work = station_df[["timestamp"]].copy()
    for column in MET_COLUMNS:
        work[column] = station_df[column].astype(float) if column in station_df.columns else np.nan
    work = work[["timestamp", *MET_COLUMNS]]
    work = work.dropna(subset=["timestamp"]).drop_duplicates("timestamp")
    work = work.sort_values("timestamp").set_index("timestamp")

    index = pd.date_range(work.index.min(), work.index.max(), freq="h")
    index.name = "timestamp"
    work = work.reindex(index)

    base = pd.DataFrame(index=index)
    for column in MET_COLUMNS:
        base[f"met_{column}_lag24"] = work[column].shift(MET_LAG_HOURS).astype(float)

    if blh.empty:
        blh_regular = pd.Series(np.nan, index=index)
    else:
        blh_regular = blh.reindex(index).astype(float)
    base["blh"] = blh_regular
    base["blh_lag24"] = blh_regular.shift(BLH_LAG_HOURS)

    cal = calendar_features(index, holiday_dates)
    base["is_holiday"] = cal["is_holiday"]
    base["gec_window"] = cal["gec_window"]
    base["dow_sin"] = cal["dow_sin"]
    base["dow_cos"] = cal["dow_cos"]

    hours = _to_hours(index)
    for name, period in FOURIER_PERIODS_HOURS.items():
        if name == "daily":
            base["fourier_daily_sin"] = cal["fourier_daily_sin"]
            base["fourier_daily_cos"] = cal["fourier_daily_cos"]
            continue
        angle = 2.0 * np.pi * hours / period
        base[f"fourier_{name}_sin"] = np.sin(angle)
        base[f"fourier_{name}_cos"] = np.cos(angle)

    return base


def _series_rows(
    station_df: pd.DataFrame,
    base: pd.DataFrame,
    pollutant: str,
    station: str,
) -> pd.DataFrame:
    """Filas de una serie (estacion x contaminante): lags + target."""
    series = (
        station_df[["timestamp", pollutant]]
        .dropna(subset=["timestamp"])
        .drop_duplicates("timestamp")
        .sort_values("timestamp")
        .set_index("timestamp")[pollutant]
        .astype(float)
        .reindex(base.index)
    )

    out = base.copy()
    for lag in LAGS_HOURS:
        out[f"lag_{lag}h"] = series.shift(lag)

    # mean(MP(t+1 ... t+24h)): desplazar 24 h hacia adelante y promediar 24
    # valores completos (min_periods=24) para no usar promedios parciales.
    out[TARGET_COLUMN] = (
        series.shift(-TARGET_HORIZON_HOURS)
        .rolling(ROLLING_TARGET_HOURS, min_periods=ROLLING_TARGET_HOURS)
        .mean()
    )

    out["estacion"] = station
    out["pollutant"] = pollutant
    out = out[out[TARGET_COLUMN].notna()]
    return out.reset_index()


def build_features(
    sinca: pd.DataFrame,
    open_meteo: pd.DataFrame | None = None,
    feriados: pd.DataFrame | None = None,
    stations: list[str] | None = None,
    pollutants: list[str] | None = None,
) -> pd.DataFrame:
    """Construye el dataset supervisado (una fila por serie x timestamp).

    Devuelve un DataFrame largo con columnas de identidad (`estacion`,
    `pollutant`, `timestamp`), las `FEATURE_COLUMNS` y `target`.
    """
    if sinca is None or sinca.empty:
        raise ValueError("No hay datos SINCA validados para construir features.")

    stations = list(stations) if stations else list(STATIONS)
    pollutants = list(pollutants) if pollutants else list(TARGET_VARS)

    holiday_dates = _holiday_dates(feriados)
    blh = _blh_series(open_meteo)

    frames: list[pd.DataFrame] = []
    for station in stations:
        station_df = sinca[sinca["estacion"] == station].copy()
        if station_df.empty:
            log.warning("Sin filas validadas para la estacion %s; se omite.", station)
            continue
        station_df["timestamp"] = pd.to_datetime(station_df["timestamp"])
        base = _station_base(station_df, blh, holiday_dates)
        for pollutant in pollutants:
            if pollutant not in station_df.columns:
                log.warning("Serie %s/%s ausente; se omite.", station, pollutant)
                continue
            frames.append(_series_rows(station_df, base, pollutant, station))

    if not frames:
        return pd.DataFrame(columns=[*IDENTITY_COLUMNS, *FEATURE_COLUMNS, TARGET_COLUMN])

    out = pd.concat(frames, ignore_index=True)
    out["serie"] = out["estacion"].astype(str) + "|" + out["pollutant"].astype(str)
    return out.sort_values(["serie", "timestamp"]).reset_index(drop=True)
