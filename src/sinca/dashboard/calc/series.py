"""Cálculos de la página Series (design 6).

Funciones puras sobre el frame largo de `calc.to_long` (`serie`, `timestamp`,
`valor`):

- Serie diaria con mínimo 18 h válidas por día.
- Perfiles por hora del día, día de la semana y mes, separados por la ventana
  GEC (1 abril - 15 septiembre) y el resto del año, con el intercuartil de cada
  punto.
- Outliers de la serie diaria (fuera de 1,5 veces el IQR).
- Distribución diaria por estación y ventana, para comparar estaciones.
- Ventanas GEC, para sombrear los gráficos.
"""
from __future__ import annotations

import pandas as pd

from ...ingest.config import TIMEZONE
from ...features.build import GEC_END, GEC_START

MIN_HOURS_DAY = 18

DOW_LABELS: tuple[str, ...] = ("lun", "mar", "mié", "jue", "vie", "sáb", "dom")
MES_LABELS: tuple[str, ...] = (
    "ene",
    "feb",
    "mar",
    "abr",
    "may",
    "jun",
    "jul",
    "ago",
    "sep",
    "oct",
    "nov",
    "dic",
)
PROFILE_KEYS = ("hora", "dia_semana", "mes")
GEC_LABEL = "GEC"
RESTO_LABEL = "resto"

DAILY_COLUMNS = ("fecha", "valor", "horas")
PROFILE_COLUMNS = ("eje", "grupo", "valor", "q1", "q3", "horas")
DISTRIBUTION_COLUMNS = ("estacion", "grupo", "fecha", "valor")
OUTLIER_COLUMNS = ("fecha", "valor")
MONTHLY_COLUMNS = ("mes", "eje", "grupo", "valor", "q1", "q3", "horas")
DISTRIBUTION_STATS_COLUMNS = ("estacion", "grupo", "q1", "mediana", "q3")
DISTRIBUTION_OUTLIER_COLUMNS = ("estacion", "grupo", "fecha", "valor")


def _local(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Índice en hora de Santiago."""
    if index.tz is None:
        return index.tz_localize(TIMEZONE)
    return index.tz_convert(TIMEZONE)


def _wall(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Índice en hora de pared de Santiago, sin zona (para agrupar y graficar).

    Evita el error de `normalize()` en el día del cambio de hora (00:00
    inexistente).
    """
    return _local(index).tz_localize(None)


def values_of(df: pd.DataFrame, serie: str) -> pd.Series:
    """Serie horaria de una serie, sin nulos y ordenada por timestamp local."""
    if df is None or df.empty:
        return pd.Series(dtype=float)
    group = df[df["serie"] == serie]
    values = group.set_index("timestamp")["valor"].dropna()
    values.index = _local(pd.DatetimeIndex(values.index))
    return values.sort_index()


def daily_mean(df: pd.DataFrame, serie: str, min_hours: int = MIN_HOURS_DAY) -> pd.DataFrame:
    """Promedio diario de una serie con al menos `min_hours` horas válidas."""
    values = values_of(df, serie)
    if values.empty:
        return pd.DataFrame(columns=DAILY_COLUMNS)
    frame = pd.DataFrame({"fecha": _wall(values.index).normalize(), "valor": values.to_numpy()})
    out = (
        frame.groupby("fecha")["valor"]
        .agg(["count", "mean"])
        .rename(columns={"count": "horas", "mean": "valor"})
        .reset_index()
    )
    out = out[out["horas"] >= min_hours]
    out["horas"] = out["horas"].astype(int)
    return out[list(DAILY_COLUMNS)].sort_values("fecha").reset_index(drop=True)


def _gec_labels(index: pd.DatetimeIndex) -> pd.Series:
    """Etiqueta de ventana sobre un índice ya en hora de pared de Santiago."""
    month_day = index.month * 100 + index.day
    start = GEC_START[0] * 100 + GEC_START[1]
    end = GEC_END[0] * 100 + GEC_END[1]
    inside = (month_day >= start) & (month_day <= end)
    return pd.Series(
        [GEC_LABEL if flag else RESTO_LABEL for flag in inside], index=index, name="grupo"
    )


def gec_flags(index: pd.DatetimeIndex) -> pd.Series:
    """`GEC` dentro de la ventana (1-abr a 15-sep) y `resto` fuera."""
    return _gec_labels(_local(index))


def _profile_axis(index: pd.DatetimeIndex, by: str) -> pd.Series:
    if by == "hora":
        return pd.Series(index.hour, index=index)
    if by == "dia_semana":
        return pd.Series([DOW_LABELS[day] for day in index.dayofweek], index=index)
    if by == "mes":
        return pd.Series([MES_LABELS[month - 1] for month in index.month], index=index)
    raise ValueError(f"Perfil desconocido: {by!r} (usar {PROFILE_KEYS}).")


def profile(df: pd.DataFrame, serie: str, by: str) -> pd.DataFrame:
    """Perfil medio por `by` ("hora"/"dia_semana"/"mes"), GEC vs resto.

    Incluye el primer y tercer cuartil de cada punto (`q1`, `q3`) para la banda
    intercuartil del gráfico.
    """
    if by not in PROFILE_KEYS:
        raise ValueError(f"Perfil desconocido: {by!r} (usar {PROFILE_KEYS}).")
    values = values_of(df, serie)
    if values.empty:
        return pd.DataFrame(columns=PROFILE_COLUMNS)
    frame = pd.DataFrame(
        {
            "eje": _profile_axis(values.index, by).to_numpy(),
            "grupo": gec_flags(values.index).to_numpy(),
            "valor": values.to_numpy(),
        }
    )
    out = (
        frame.groupby(["eje", "grupo"])["valor"]
        .agg(
            horas="count",
            valor="mean",
            q1=lambda part: part.quantile(0.25),
            q3=lambda part: part.quantile(0.75),
        )
        .reset_index()
    )
    out["horas"] = out["horas"].astype(int)
    if by == "hora":
        out = out.sort_values(["eje", "grupo"])
    else:
        order = list(DOW_LABELS) if by == "dia_semana" else list(MES_LABELS)
        out["eje"] = pd.Categorical(out["eje"], categories=order, ordered=True)
        out = out.sort_values(["eje", "grupo"])
    return out[list(PROFILE_COLUMNS)].reset_index(drop=True)


def month_group(month: int) -> str:
    """Tramo de un mes completo: GEC si cae entre el mes de inicio y el de fin."""
    return GEC_LABEL if GEC_START[0] <= month <= GEC_END[0] else RESTO_LABEL


def monthly_profile(df: pd.DataFrame, serie: str) -> pd.DataFrame:
    """Perfil mensual de 12 filas (ene-dic), cada mes en un solo tramo.

    El tramo es del mes completo (abril-septiembre GEC), así septiembre no
    aparece dos veces. Los meses sin datos quedan con `valor` NaN.
    """
    grupos = {month: month_group(month) for month in range(1, 13)}
    values = values_of(df, serie)
    if values.empty:
        out = pd.DataFrame({"mes": range(1, 13), "valor": np.nan, "q1": np.nan, "q3": np.nan, "horas": 0})
    else:
        frame = pd.DataFrame({"mes": values.index.month, "valor": values.to_numpy()})
        out = (
            frame.groupby("mes")["valor"]
            .agg(
                horas="count",
                valor="mean",
                q1=lambda part: part.quantile(0.25),
                q3=lambda part: part.quantile(0.75),
            )
            .reindex(range(1, 13))
            .reset_index()
        )
        out["horas"] = out["horas"].fillna(0).astype(int)
    out["eje"] = [MES_LABELS[month - 1] for month in out["mes"]]
    out["grupo"] = [grupos[month] for month in out["mes"]]
    return out[list(MONTHLY_COLUMNS)].reset_index(drop=True)


def outliers(daily: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """Días fuera de `[q1 - k·IQR, q3 + k·IQR]` en la serie diaria."""
    if daily is None or daily.empty:
        return pd.DataFrame(columns=OUTLIER_COLUMNS)
    q1, q3 = daily["valor"].quantile([0.25, 0.75])
    iqr = q3 - q1
    fuera = (daily["valor"] < q1 - k * iqr) | (daily["valor"] > q3 + k * iqr)
    return daily.loc[fuera, list(OUTLIER_COLUMNS)].reset_index(drop=True)


def distribution_stats(dist: pd.DataFrame) -> pd.DataFrame:
    """Cuartiles de `daily_by_station` por estación y ventana (q1, mediana, q3)."""
    if dist is None or dist.empty:
        return pd.DataFrame(columns=DISTRIBUTION_STATS_COLUMNS)
    out = (
        dist.groupby(["estacion", "grupo"], sort=True)["valor"]
        .agg(
            q1=lambda part: part.quantile(0.25),
            mediana="median",
            q3=lambda part: part.quantile(0.75),
        )
        .reset_index()
    )
    return out[list(DISTRIBUTION_STATS_COLUMNS)]


def distribution_outliers(dist: pd.DataFrame, k: float = 1.5) -> pd.DataFrame:
    """Días fuera de `k` veces el IQR, calculado dentro de cada estación y ventana."""
    if dist is None or dist.empty:
        return pd.DataFrame(columns=DISTRIBUTION_OUTLIER_COLUMNS)
    parts = []
    for _, part in dist.groupby(["estacion", "grupo"], sort=True):
        q1, q3 = part["valor"].quantile([0.25, 0.75])
        iqr = q3 - q1
        fuera = (part["valor"] < q1 - k * iqr) | (part["valor"] > q3 + k * iqr)
        parts.append(part.loc[fuera, list(DISTRIBUTION_OUTLIER_COLUMNS)])
    if not parts:
        return pd.DataFrame(columns=DISTRIBUTION_OUTLIER_COLUMNS)
    return pd.concat(parts, ignore_index=True)


def daily_by_station(df: pd.DataFrame, pollutant: str) -> pd.DataFrame:
    """Promedio diario de un contaminante en cada estación y ventana GEC."""
    if df is None or df.empty or "pollutant" not in df.columns:
        return pd.DataFrame(columns=DISTRIBUTION_COLUMNS)
    part = df[df["pollutant"] == pollutant]
    frames = []
    for serie in sorted(part["serie"].unique()):
        daily = daily_mean(part, serie)
        if daily.empty:
            continue
        estacion = str(part.loc[part["serie"] == serie, "estacion"].iloc[0])
        grupo = _gec_labels(pd.DatetimeIndex(daily["fecha"]))
        frames.append(
            daily.assign(estacion=estacion, grupo=grupo.to_numpy())[
                list(DISTRIBUTION_COLUMNS)
            ]
        )
    if not frames:
        return pd.DataFrame(columns=DISTRIBUTION_COLUMNS)
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["estacion", "fecha"])
        .reset_index(drop=True)
    )


def gec_windows(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Ventanas GEC (`start` inclusive, `end` exclusivo) recortadas al periodo.

    Fechas en hora de pared (sin zona), como las de `daily_mean`.
    """
    start, end = _wall(pd.DatetimeIndex([start, end]))
    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for year in range(start.year - 1, end.year + 1):
        low = pd.Timestamp(year, GEC_START[0], GEC_START[1])
        # Fin exclusivo (día siguiente a GEC_END); GEC_END cae a mitad de mes.
        high = pd.Timestamp(year, GEC_END[0], GEC_END[1] + 1)
        low, high = max(low, start), min(high, end)
        if low < high:
            windows.append((low, high))
    return windows
