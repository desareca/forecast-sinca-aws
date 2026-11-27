"""Cálculos de la página Episodios (design 6-7).

Funciones puras, sin streamlit:

- ICAP del día por serie: promedio del día calendario (00-23 h) con al menos
  `MIN_HOURS_24H` horas válidas y luego `icap_array`.
- `ICAP_zona` del día: máximo de las series disponibles y su origen.
- Días de episodio (`ICAP_zona > 100`): por año y por tramo (100, 200, 300,
  500), calendario semana x día de la semana y peores días.
- KPI "% de horas con peso `w > 1`": filas de `build_features` con target sobre
  el umbral (MP10 150, MP2.5 50), por serie y media de las series.
"""
from __future__ import annotations

import pandas as pd

from ...ingest.config import TIMEZONE
from ...ingest.icap import MIN_HOURS_24H, icap_array
from . import THRESHOLDS, to_long

MIN_HOURS_DAY = MIN_HOURS_24H
EPISODE_THRESHOLD = 100.0
TRAMOS: tuple[int, ...] = (100, 200, 300, 500)
DOW_LABELS: tuple[str, ...] = ("lun", "mar", "mié", "jue", "vie", "sáb", "dom")

DAILY_COLUMNS = ("fecha", "serie", "estacion", "pollutant", "horas", "icap")
ZONE_COLUMNS = ("fecha", "icap_zona", "serie", "estacion", "pollutant")
COUNT_COLUMNS = ("anio", "tramo", "dias")
ORIGIN_COLUMNS = ("serie", "estacion", "pollutant", "dias")
ORIGIN_TRAMO_COLUMNS = ("anio", "tramo", "serie", "dias")
CALENDAR_COLUMNS = ("anio", "semana", "dia_semana", "episodio", "icap_zona")
WORST_COLUMNS = ("fecha", "icap_zona", "serie", "estacion", "pollutant")
WEIGHT_COLUMNS = ("serie", "pollutant", "filas", "sobre_umbral", "fraccion")


def _wall(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Índice en hora de pared de Santiago, sin zona (para agrupar por día)."""
    index = pd.DatetimeIndex(index)
    if index.tz is None:
        return index.tz_localize(TIMEZONE).tz_localize(None)
    return index.tz_convert(TIMEZONE).tz_localize(None)


def daily_icap(sinca: pd.DataFrame, pollutants=None) -> pd.DataFrame:
    """ICAP del día por serie (promedio del día calendario, mínimo 18 h)."""
    long = to_long(sinca, pollutants)
    if long.empty:
        return pd.DataFrame(columns=DAILY_COLUMNS)

    work = long.assign(fecha=_wall(pd.DatetimeIndex(long["timestamp"])).normalize())
    rows = (
        work.groupby(["serie", "estacion", "pollutant", "fecha"])["valor"]
        .agg(horas="count", concentracion="mean")
        .reset_index()
    )
    rows = rows[rows["horas"] >= MIN_HOURS_DAY].copy()
    if rows.empty:
        return pd.DataFrame(columns=DAILY_COLUMNS)

    rows["icap"] = float("nan")
    for pollutant in rows["pollutant"].unique():
        mask = rows["pollutant"] == pollutant
        rows.loc[mask, "icap"] = icap_array(rows.loc[mask, "concentracion"], pollutant)

    rows["horas"] = rows["horas"].astype(int)
    rows = rows.dropna(subset=["icap"])
    return (
        rows[list(DAILY_COLUMNS)]
        .sort_values(["fecha", "serie"])
        .reset_index(drop=True)
    )


def zone_icap(daily: pd.DataFrame) -> pd.DataFrame:
    """`ICAP_zona` del día = máximo de las series disponibles, con su origen."""
    if daily is None or daily.empty:
        return pd.DataFrame(columns=ZONE_COLUMNS)
    work = daily.dropna(subset=["icap"])
    if work.empty:
        return pd.DataFrame(columns=ZONE_COLUMNS)
    index = work.groupby("fecha")["icap"].idxmax()
    out = (
        work.loc[index, ["fecha", "serie", "estacion", "pollutant", "icap"]]
        .rename(columns={"icap": "icap_zona"})
        .sort_values("fecha")
        .reset_index(drop=True)
    )
    return out[list(ZONE_COLUMNS)]


def episode_days(zone: pd.DataFrame, threshold: float = EPISODE_THRESHOLD) -> pd.DataFrame:
    """Días con `ICAP_zona > threshold`."""
    if zone is None or zone.empty:
        return zone.iloc[0:0] if zone is not None else pd.DataFrame(columns=ZONE_COLUMNS)
    return zone[zone["icap_zona"] > threshold].reset_index(drop=True)


def episode_counts(zone: pd.DataFrame, tramos=TRAMOS) -> pd.DataFrame:
    """Días de episodio por año y por tramo (días con `ICAP_zona > tramo`)."""
    if zone is None or zone.empty:
        return pd.DataFrame(columns=COUNT_COLUMNS)
    years = sorted(pd.to_datetime(zone["fecha"]).dt.year.unique())
    rows: list[dict] = []
    for tramo in tramos:
        counts = (
            pd.to_datetime(zone.loc[zone["icap_zona"] > tramo, "fecha"])
            .dt.year.value_counts()
        )
        for year in years:
            rows.append(
                {"anio": int(year), "tramo": int(tramo), "dias": int(counts.get(year, 0))}
            )
    return pd.DataFrame(rows, columns=COUNT_COLUMNS)


def origin_counts(zone: pd.DataFrame) -> pd.DataFrame:
    """Cuántos días produce el máximo cada serie (origen del `ICAP_zona`)."""
    if zone is None or zone.empty:
        return pd.DataFrame(columns=ORIGIN_COLUMNS)
    out = (
        zone.groupby(["serie", "estacion", "pollutant"])
        .size()
        .rename("dias")
        .reset_index()
    )
    out["dias"] = out["dias"].astype(int)
    return out[list(ORIGIN_COLUMNS)].sort_values("dias", ascending=False).reset_index(drop=True)


def episode_origin_counts(zone: pd.DataFrame, tramos=TRAMOS) -> pd.DataFrame:
    """Días sobre cada tramo, por año y por serie que produjo el máximo."""
    if zone is None or zone.empty:
        return pd.DataFrame(columns=ORIGIN_TRAMO_COLUMNS)
    dates = pd.to_datetime(zone["fecha"])
    years = sorted(dates.dt.year.unique())
    series = sorted(zone["serie"].unique())
    rows: list[dict] = []
    for tramo in tramos:
        part = zone[zone["icap_zona"] > tramo]
        counts = (
            pd.DataFrame(
                {"anio": pd.to_datetime(part["fecha"]).dt.year, "serie": part["serie"]}
            )
            .groupby(["anio", "serie"])
            .size()
        )
        for year in years:
            for serie in series:
                rows.append(
                    {
                        "anio": int(year),
                        "tramo": int(tramo),
                        "serie": str(serie),
                        "dias": int(counts.get((year, serie), 0)),
                    }
                )
    return pd.DataFrame(rows, columns=ORIGIN_TRAMO_COLUMNS)


def weekly_calendar(zone: pd.DataFrame, threshold: float = EPISODE_THRESHOLD) -> pd.DataFrame:
    """Calendario semana x día de la semana por año (1 = día de episodio)."""
    if zone is None or zone.empty:
        return pd.DataFrame(columns=CALENDAR_COLUMNS)
    dates = pd.to_datetime(zone["fecha"])
    iso = dates.dt.isocalendar()
    out = pd.DataFrame(
        {
            "anio": dates.dt.year.astype(int),
            "semana": iso["week"].astype(int),
            "dia_semana": [DOW_LABELS[day] for day in dates.dt.dayofweek],
            "episodio": (zone["icap_zona"] > threshold).astype(int),
            "icap_zona": zone["icap_zona"].to_numpy(),
        }
    )
    return out[list(CALENDAR_COLUMNS)].sort_values(["anio", "semana"]).reset_index(drop=True)


def worst_days(zone: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Días con mayor `ICAP_zona` en todo el periodo."""
    if zone is None or zone.empty:
        return pd.DataFrame(columns=WORST_COLUMNS)
    return (
        zone.sort_values("icap_zona", ascending=False)
        .head(top)
        .reset_index(drop=True)[list(WORST_COLUMNS)]
    )


def hours_weight_kpi(features: pd.DataFrame) -> pd.DataFrame:
    """Fracción de filas con `target > umbral` por serie (peso `w > 1`)."""
    if features is None or features.empty or "target" not in features.columns:
        return pd.DataFrame(columns=WEIGHT_COLUMNS)
    rows: list[dict] = []
    for serie, group in features.groupby("serie", sort=True):
        target = pd.to_numeric(group["target"], errors="coerce").dropna()
        if target.empty:
            continue
        pollutant = str(group["pollutant"].iloc[0])
        umbral = THRESHOLDS.get(pollutant)
        if umbral is None:
            continue
        sobre = int((target > umbral).sum())
        rows.append(
            {
                "serie": serie,
                "pollutant": pollutant,
                "filas": int(len(target)),
                "sobre_umbral": sobre,
                "fraccion": sobre / len(target),
            }
        )
    return pd.DataFrame(rows, columns=WEIGHT_COLUMNS)


def mean_weight_fraction(features: pd.DataFrame) -> float:
    """Media de las series del KPI '% de horas con `w > 1`."""
    kpi = hours_weight_kpi(features)
    if kpi.empty:
        return float("nan")
    return float(kpi["fraccion"].mean())
