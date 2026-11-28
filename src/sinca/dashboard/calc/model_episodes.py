"""Episodios por modelo: confusión diaria de `ICAP_zona` (design 5).

Puro y sin streamlit: recibe las predicciones por campaña de
`dashboard/models.py` (`serie, ventana, tramo, timestamp, y_true, y_pred`).

- `zonas`: `ICAP_zona` real y predicho por campaña, con `aggregate.zone_frame`
  sobre las 6 series. Una campaña incompleta queda en `sin_icap`.
- `franja`: un día por fila de las 23:00 locales (como `aggregate.episode_rows`)
  con el estado `acierto`, `perdido`, `falsa alarma` o `normal`.
- `confusion`: matriz diaria por campaña y tramo y sus KPIs.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from ...ingest.config import TIMEZONE
from ...train import aggregate, config, metrics

TRAMOS: tuple[str, ...] = ("valid", "test")
UMBRAL = metrics.ICAP_EPISODIO
ESTADOS: tuple[str, ...] = ("acierto", "perdido", "falsa alarma", "normal")
FALLOS: tuple[str, ...] = ("perdido", "falsa alarma")
FRANJA_COLUMNS: tuple[str, ...] = (
    "campana",
    "tramo",
    "dia",
    "icap_real",
    "icap_pred",
    "estado",
)
CONFUSION_COLUMNS: tuple[str, ...] = (
    "campana",
    "tramo",
    "tp",
    "fn",
    "fp",
    "tn",
    "recall",
    "precision",
    "f1",
    "accuracy",
    "falsas_alarmas",
)


class Zonas(NamedTuple):
    """`ICAP_zona` por campaña y las campañas sin las 6 series."""

    por_campana: dict[str, pd.DataFrame]
    sin_icap: tuple[str, ...] = ()


def _local(timestamps) -> pd.DatetimeIndex:
    index = pd.DatetimeIndex(pd.to_datetime(timestamps))
    if index.tz is None:
        return index.tz_localize(TIMEZONE)
    return index.tz_convert(TIMEZONE)


def _at_hour(timestamps, hour: int = aggregate.EPISODE_HOUR) -> np.ndarray:
    return np.asarray(_local(timestamps).hour == hour)


def _per_serie(frame: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, str]]:
    out: dict[str, tuple[pd.DataFrame, str]] = {}
    for serie, (_, pollutant) in config.SERIES.items():
        block = frame[frame["serie"] == serie]
        if block.empty:
            continue
        out[serie] = (
            block[["ventana", "tramo", "timestamp", "y_true", "y_pred"]],
            pollutant,
        )
    return out


def zonas(por_campana: dict[str, pd.DataFrame]) -> Zonas:
    """`ICAP_zona` de cada campaña; sin las 6 series no hay zona."""
    out: dict[str, pd.DataFrame] = {}
    sin_icap: list[str] = []
    for campana, frame in por_campana.items():
        zona = (
            aggregate.zone_frame(_per_serie(frame)) if not frame.empty else pd.DataFrame()
        )
        if zona.empty:
            sin_icap.append(str(campana))
        else:
            out[str(campana)] = zona
    return Zonas(out, tuple(sin_icap))


def _dias(zona: pd.DataFrame, campana: str, tramo: str) -> pd.DataFrame:
    """Filas de las 23:00 de un tramo con real, predicho y estado del día."""
    block = zona[zona["tramo"] == tramo]
    if block.empty:
        return pd.DataFrame(columns=list(FRANJA_COLUMNS))
    block = block.loc[_at_hour(block["timestamp"])]
    if block.empty:
        return pd.DataFrame(columns=list(FRANJA_COLUMNS))
    real = block["y_true"].to_numpy(dtype=float)
    pred = block["y_pred"].to_numpy(dtype=float)
    real_ep = real > UMBRAL
    pred_ep = pred > UMBRAL
    estado = np.select(
        [real_ep & pred_ep, real_ep & ~pred_ep, ~real_ep & pred_ep],
        ["acierto", "perdido", "falsa alarma"],
        default="normal",
    )
    return pd.DataFrame(
        {
            "campana": str(campana),
            "tramo": tramo,
            "dia": _local(block["timestamp"]).strftime("%Y-%m-%d"),
            "icap_real": real,
            "icap_pred": pred,
            "estado": estado,
        }
    )


def franja(zonas: Zonas, tramo: str) -> pd.DataFrame:
    """Un día por fila y campaña del tramo, ordenado por campaña y día."""
    frames = [
        _dias(zona, campana, tramo) for campana, zona in zonas.por_campana.items()
    ]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame(columns=list(FRANJA_COLUMNS))
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["campana", "dia"]).reset_index(drop=True)[
        list(FRANJA_COLUMNS)
    ]


def _ratio(numerador: int, denominador: int) -> float:
    return float(numerador / denominador) if denominador else float("nan")


def kpis(tp: int, fn: int, fp: int, tn: int) -> dict[str, float]:
    """Recall, precisión, F1, accuracy y tasa de falsas alarmas."""
    recall = _ratio(tp, tp + fn)
    precision = _ratio(tp, tp + fp)
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall > 0
        else float("nan")
    )
    return {
        "recall": recall,
        "precision": precision,
        "f1": f1,
        "accuracy": _ratio(tp + tn, tp + fn + fp + tn),
        "falsas_alarmas": _ratio(fp, fp + tn),
    }


def confusion(zonas: Zonas, tramo: str) -> pd.DataFrame:
    """Matriz de confusión diaria y KPIs por campaña y tramo."""
    rows: list[dict] = []
    for campana, zona in zonas.por_campana.items():
        dias = _dias(zona, campana, tramo)
        real = dias["icap_real"].to_numpy(dtype=float) > UMBRAL
        pred = dias["icap_pred"].to_numpy(dtype=float) > UMBRAL
        tp = int(np.sum(real & pred))
        fn = int(np.sum(real & ~pred))
        fp = int(np.sum(~real & pred))
        tn = int(np.sum(~real & ~pred))
        rows.append(
            {
                "campana": str(campana),
                "tramo": tramo,
                "tp": tp,
                "fn": fn,
                "fp": fp,
                "tn": tn,
                **kpis(tp, fn, fp, tn),
            }
        )
    return pd.DataFrame(rows, columns=list(CONFUSION_COLUMNS))


def dias_con_fallo(
    dias: pd.DataFrame, campana: str | None = None
) -> pd.DataFrame:
    """Días perdidos y falsas alarmas; opcionalmente de una sola campaña."""
    if dias.empty:
        return dias
    out = dias[dias["estado"].isin(FALLOS)]
    if campana is not None:
        out = out[out["campana"] == campana]
    return out.sort_values(["campana", "dia"]).reset_index(drop=True)[
        list(FRANJA_COLUMNS)
    ]
