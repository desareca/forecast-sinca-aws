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

from . import to_long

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
    return to_long(sinca, pollutants)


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


def _month_hours(index: pd.DatetimeIndex) -> pd.Series:
    """Horas por mes local (a partir de un índice horario con o sin zona)."""
    local = index.tz_localize(None) if index.tz is not None else index
    return pd.Series(1, index=local.to_period("M")).groupby(level=0).sum()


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


def monthly_completeness(
    sinca: pd.DataFrame,
    pollutants=None,
    span: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Completitud de cada serie en cada mes (local).

    Sin `span`, cada serie se mide dentro de su tramo (primer a último dato).
    Con `span`, la grilla es la del rango y una serie sin datos sale con 0 %.
    """
    long = _long(sinca, pollutants)
    esperadas_rango = None
    if span is not None:
        ini, fin = pd.Timestamp(span[0]), pd.Timestamp(span[1])
        esperadas_rango = _month_hours(pd.date_range(ini, fin, freq="h"))
    rows: list[dict] = []
    for serie, group in long.groupby("serie", sort=True):
        values = group.set_index("timestamp")["valor"].dropna().sort_index()
        if span is None:
            if values.empty:
                continue
            grid, _ = _hourly(values)
            esperadas = _month_hours(grid)
        else:
            esperadas = esperadas_rango
            if not values.empty:
                values = values[(values.index >= ini) & (values.index <= fin)]
        con_dato = _month_hours(values.index) if not values.empty else pd.Series(dtype=int)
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


def target_gaps(
    features: pd.DataFrame,
    top: int | None = 10,
    span: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Huecos del target sobre la grilla horaria, top `top` por serie.

    `top=None` no recorta; con `span` la grilla es la del rango, así los bordes
    inicial y final también cuentan como hueco. Las corridas se separan con
    `pd.Timedelta(hours=1)`, sin depender de la resolución del `datetime`.
    """
    if features is None or features.empty:
        return pd.DataFrame(columns=GAP_COLUMNS)
    grid_rango = None
    if span is not None:
        ini, fin = pd.Timestamp(span[0]), pd.Timestamp(span[1])
        grid_rango = pd.date_range(ini, fin, freq="h")
    rows: list[dict] = []
    for serie, group in features.groupby("serie", sort=True):
        stamps = pd.DatetimeIndex(pd.to_datetime(group["timestamp"]).unique()).sort_values()
        if len(stamps) == 0:
            continue
        grid = (
            grid_rango
            if grid_rango is not None
            else pd.date_range(stamps.min(), stamps.max(), freq="h")
        )
        missing = grid.difference(stamps)
        if missing.empty:
            continue
        frame = pd.DataFrame({"timestamp": missing})
        deltas = frame["timestamp"].diff()
        frame["tramo"] = (deltas != pd.Timedelta(hours=1)).cumsum()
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
    if top is None:
        return out.reset_index(drop=True)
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
