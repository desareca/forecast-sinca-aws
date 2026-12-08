"""Test de Modelos: real contra predicho y error por mes (design 5 y 7).

Puro y sin streamlit: recibe las predicciones por campaña de
`dashboard/models.py` (`serie, ventana, tramo, timestamp, y_true, y_pred`).

- `hourly`: filas del tramo test de una serie, una por campaña.
- `monthly_error`: `rmse_pond` por mes local del test y campaña, con
  `sinca.train.metrics` (misma métrica y umbral que `compare`).
- `mensual`: vista por mes de `rmse_pond`, `rmse`, `sesgo` o el `f1` del
  `ICAP_zona`, con los días de episodio y la marca de época (design 7).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...features.build import GEC_END, GEC_START
from ...ingest.config import TIMEZONE
from ...train import aggregate, config, metrics, partition

TEST = partition.TEST_WINDOW
METRICA = "rmse_pond"
ZONA = "zona"
# El `ICAP_zona` vive en la escala del índice: el episodio es > 100 (I8).
ZONA_UMBRAL = 100.0
METRICAS: tuple[str, ...] = ("rmse_pond", "rmse", "sesgo", "f1")
HOURLY_COLUMNS: tuple[str, ...] = ("campana", "timestamp", "y_true", "y_pred")
MONTHLY_COLUMNS: tuple[str, ...] = ("campana", "mes", "valor", "n")
MENSUAL_COLUMNS: tuple[str, ...] = (
    "campana",
    "mes",
    "metrica",
    "valor",
    "n",
    "series",
    "episodios",
    "dias",
    "epoca",
)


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


def _per_serie(block: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, str]]:
    """Filas de cada una de las 6 series con su contaminante."""
    presentes = set(block["serie"])
    return {
        serie: (block[block["serie"] == serie], config.SERIES[serie][1])
        for serie in config.ALL_SERIES
        if serie in presentes
    }


def hourly_zona(por_campana: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """`ICAP_zona` real y predicho del test, una fila por campaña y hora.

    El máximo de las 6 series (`aggregate.zone_frame`, las horas completas de
    las seis); la campaña que no las trae queda fuera.
    """
    frames: list[pd.DataFrame] = []
    for campana, frame in por_campana.items():
        test = frame[frame["tramo"] == TEST]
        if test.empty:
            continue
        per_serie = _per_serie(test)
        if len(per_serie) != len(config.ALL_SERIES):
            continue
        zonas = aggregate.zone_frame(per_serie)
        if zonas.empty:
            continue
        frames.append(zonas.assign(campana=str(campana))[list(HOURLY_COLUMNS)])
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


def epoca(mes: str) -> str:
    """`GEC`, `parcial` o `fuera` según cuántos días del mes caen en GEC."""
    inicio = pd.Timestamp(f"{mes}-01")
    dias = pd.date_range(inicio, inicio + pd.offsets.MonthEnd(0), freq="D")
    month_day = dias.month * 100 + dias.day
    ini = GEC_START[0] * 100 + GEC_START[1]
    fin = GEC_END[0] * 100 + GEC_END[1]
    dentro = (month_day >= ini) & (month_day <= fin)
    if dentro.all():
        return "GEC"
    if dentro.any():
        return "parcial"
    return "fuera"


def _metrica_serie(
    block: pd.DataFrame, serie: str, metrica: str
) -> tuple[float, int, int]:
    """`(valor, n, series)`: una serie o la media de las 6 con valor (`zona`)."""
    if serie == ZONA:
        valores: list[float] = []
        horas = 0
        for nombre in config.ALL_SERIES:
            sub = block[block["serie"] == nombre]
            if sub.empty:
                continue
            value, n = metrics.evaluate(
                sub["y_true"], sub["y_pred"], config.SERIES[nombre][1]
            )[metrica]
            if not pd.isna(value):
                valores.append(float(value))
                horas += int(n)
        if not valores:
            return float("nan"), 0, 0
        return float(np.mean(valores)), horas, len(valores)

    sub = block[block["serie"] == serie]
    if sub.empty:
        return float("nan"), 0, 0
    value, n = metrics.evaluate(
        sub["y_true"], sub["y_pred"], config.SERIES[serie][1]
    )[metrica]
    return float(value), int(n), 0 if pd.isna(value) else 1


def _f1(block: pd.DataFrame) -> tuple[float, int, int, int, int]:
    """`(f1, n, series, episodios, dias)` del `ICAP_zona` de un mes."""
    per_serie = _per_serie(block)
    zonas = (
        aggregate.zone_frame(per_serie)
        if len(per_serie) == len(config.ALL_SERIES)
        else pd.DataFrame()
    )
    tp, fp, fn, tn = aggregate.episode_counts(zonas)
    total = tp + fp + fn + tn
    episodios = tp + fn
    denominador = 2 * tp + fp + fn
    valor = 2 * tp / denominador if episodios else float("nan")
    return float(valor), total, len(per_serie), episodios, total


def mensual(
    por_campana: dict[str, pd.DataFrame], serie: str, metrica: str = METRICA
) -> pd.DataFrame:
    """Vista por mes del test, por campaña: métrica, episodios y época."""
    if metrica not in METRICAS:
        raise ValueError(f"métrica desconocida: {metrica!r}")
    rows: list[dict] = []
    for campana, frame in por_campana.items():
        test = frame[frame["tramo"] == TEST]
        if test.empty:
            continue
        test = test.assign(
            mes=_local(pd.DatetimeIndex(test["timestamp"])).strftime("%Y-%m")
        )
        for mes in sorted(test["mes"].unique()):
            block = test[test["mes"] == mes]
            if metrica == "f1":
                valor, n, series, episodios, dias = _f1(block)
            else:
                valor, n, series = _metrica_serie(block, serie, metrica)
                episodios, dias = 0, 0
            rows.append(
                {
                    "campana": str(campana),
                    "mes": str(mes),
                    "metrica": metrica,
                    "valor": valor,
                    "n": int(n),
                    "series": int(series),
                    "episodios": int(episodios),
                    "dias": int(dias),
                    "epoca": epoca(mes),
                }
            )
    frame = pd.DataFrame(rows, columns=list(MENSUAL_COLUMNS))
    if frame.empty:
        frame = frame.astype({"valor": float, "n": int, "series": int})
    return frame
