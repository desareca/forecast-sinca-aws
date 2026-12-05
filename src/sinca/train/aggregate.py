"""Resumenes de campana e `ICAP_zona` (design 5 y 6).

`import_run.py` junta las salidas de una campana y llama a `build`. La tabla
es larga (`campana, serie, ventana, tramo, metrica, valor, n`):

- filas base de cada corrida (tal como las escribe el runner);
- por serie, `ventana = media` y `sd` sobre las 36 ventanas de `train` y
  `valid` (desviacion muestral, `ddof=1`);
- serie `_campana`: promedio de las 6 series por ventana, `media` de ventanas
  en `valid` y `media` de las 6 series en `test` y `ref`;
- serie `icap_zona`: `rmse` horario por ventana de `valid` (con `media`/`sd`),
  `test` y `ref`, y la clasificacion de episodios por dia (la fila de las
  23:00 locales cubre el dia siguiente): `tp`, `fp`, `fn`, `tn`, `accuracy`,
  `recall`, `precision` y `f1`.

En las filas base `n` es el numero de filas evaluadas; en los agregados, el
numero de valores promediados. `_campana` e `icap_zona` solo se calculan con
las 6 series presentes: si falta una, `incompleta` trae el motivo y esas filas
no se escriben (spec `particion-metricas`). Las predicciones de `valid` y
`test` vienen sin `ref`: el tramo `ref` se recorta del test por fecha.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from ..ingest.config import TIMEZONE
from ..ingest.icap import icap_array
from . import metrics, partition as partitions
from .config import ALL_SERIES

CAMPANA_SERIES = "_campana"
ICAP_SERIES = "icap_zona"
METRICAS_COLUMNS: tuple[str, ...] = (
    "campana",
    "serie",
    "ventana",
    "tramo",
    "metrica",
    "valor",
    "n",
)

MEDIA = "media"
SD = "sd"
TOTAL = "total"
TEST_WINDOW = partitions.TEST_WINDOW
EPISODE_THRESHOLD = metrics.ICAP_EPISODIO
EPISODE_HOUR = 23

_WINDOWS = set(partitions.windows())
_ORDER_VENTANA = {name: index for index, name in enumerate(partitions.windows())}
_ORDER_VENTANA.update({MEDIA: 100, SD: 101, TOTAL: 102, TEST_WINDOW: 103})
_ORDER_TRAMO = {"train": 0, "valid": 1, "test": 2, "ref": 3}
_ORDER_SERIE = {serie: index for index, serie in enumerate(ALL_SERIES)}
_ORDER_SERIE[CAMPANA_SERIES] = len(ALL_SERIES)
_ORDER_SERIE[ICAP_SERIES] = len(ALL_SERIES) + 1


class RunData(NamedTuple):
    """Salida de una corrida OK: `metrics.json` y, si hay, las predicciones."""

    metricas: dict
    pollutant: str = "pm25"
    predictions: pd.DataFrame | None = None


class Aggregation(NamedTuple):
    """Tabla larga calculada y motivos de lo que no se pudo agregar."""

    tabla: pd.DataFrame
    incompleta: str | None = None
    sin_icap: str | None = None


# --- Filas -------------------------------------------------------------------
def _row(campana, serie, ventana, tramo, metrica, valor, n) -> dict:
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        valor = float("nan")
    else:
        valor = float(valor)
    return {
        "campana": campana,
        "serie": serie,
        "ventana": ventana,
        "tramo": tramo,
        "metrica": metrica,
        "valor": valor,
        "n": int(n or 0),
    }


def base_rows(campana: str, serie: str, doc: dict) -> list[dict]:
    """Filas tal como las escribe el runner en `metrics.json`."""
    return [
        _row(
            campana,
            serie,
            item.get("ventana"),
            item.get("tramo"),
            item.get("metrica"),
            item.get("valor"),
            item.get("n"),
        )
        for item in doc.get("metricas") or []
    ]


def series_rows(campana: str, serie: str, doc: dict) -> list[dict]:
    """Filas base mas `media`/`sd` de las 36 ventanas en `train` y `valid`."""
    rows = base_rows(campana, serie, doc)
    grouped: dict[tuple[str, str], list[float]] = {}
    for item in doc.get("metricas") or []:
        if item.get("ventana") not in _WINDOWS:
            continue
        if item.get("tramo") not in ("train", "valid"):
            continue
        valor = item.get("valor")
        if valor is None or pd.isna(valor):
            continue
        grouped.setdefault((item["tramo"], item["metrica"]), []).append(float(valor))

    for (tramo, metrica), values in grouped.items():
        rows.append(
            _row(campana, serie, MEDIA, tramo, metrica, float(np.mean(values)), len(values))
        )
        if len(values) > 1:
            rows.append(
                _row(
                    campana,
                    serie,
                    SD,
                    tramo,
                    metrica,
                    float(np.std(values, ddof=1)),
                    len(values),
                )
            )
    return rows


def campaign_rows(campana: str, base: dict[str, list[dict]]) -> tuple[list[dict], str | None]:
    """Serie `_campana`: promedio de las 6 series por ventana y `media`.

    Si falta alguna de las 6 series no se calcula y devuelve el motivo.
    """
    missing = [serie for serie in ALL_SERIES if not base.get(serie)]
    if missing:
        return [], "faltan series: " + ", ".join(missing)

    windows: dict[tuple[str, str, str], list[float]] = {}
    ns: dict[tuple[str, str, str], list[int]] = {}
    for serie in ALL_SERIES:
        for row in base[serie]:
            if row["ventana"] not in _WINDOWS:
                continue
            if row["tramo"] not in ("train", "valid"):
                continue
            if row["valor"] is None or pd.isna(row["valor"]):
                continue
            key = (row["ventana"], row["tramo"], row["metrica"])
            windows.setdefault(key, []).append(float(row["valor"]))
            ns.setdefault(key, []).append(int(row["n"] or 0))

    rows: list[dict] = []
    for (ventana, tramo, metrica), values in windows.items():
        if len(values) != len(ALL_SERIES):
            continue
        rows.append(
            _row(
                campana,
                CAMPANA_SERIES,
                ventana,
                tramo,
                metrica,
                float(np.mean(values)),
                sum(ns[(ventana, tramo, metrica)]),
            )
        )

    # media de ventanas en valid.
    per_metric: dict[tuple[str, str], list[float]] = {}
    for row in rows:
        per_metric.setdefault((row["tramo"], row["metrica"]), []).append(row["valor"])
    for (tramo, metrica), values in per_metric.items():
        if tramo != "valid":
            continue
        rows.append(
            _row(campana, CAMPANA_SERIES, MEDIA, tramo, metrica, float(np.mean(values)), len(values))
        )

    # media de las 6 series en test y ref.
    for tramo in ("test", "ref"):
        names = sorted(
            {
                row["metrica"]
                for serie in ALL_SERIES
                for row in base[serie]
                if row["ventana"] == TEST_WINDOW and row["tramo"] == tramo
            }
        )
        for metrica in names:
            values = [
                float(row["valor"])
                for serie in ALL_SERIES
                for row in base[serie]
                if row["ventana"] == TEST_WINDOW
                and row["tramo"] == tramo
                and row["metrica"] == metrica
                and row["valor"] is not None
                and not pd.isna(row["valor"])
            ]
            if len(values) == len(ALL_SERIES):
                rows.append(
                    _row(campana, CAMPANA_SERIES, MEDIA, tramo, metrica, float(np.mean(values)), len(values))
                )
    return rows, None


# --- ICAP_zona ----------------------------------------------------------------
def zone_frame(per_serie: dict[str, tuple[pd.DataFrame, str]]) -> pd.DataFrame:
    """`ICAP_zona` real y predicho por (`ventana`, `tramo`, `timestamp`).

    Solo quedan las horas con las 6 series completas. Los promedios de 24 h ya
    vienen en el target y la prediccion: se aplica `icap_array` por
    contaminante y se toma el maximo, sin otra media movil.
    """
    frames: list[pd.DataFrame] = []
    for serie in ALL_SERIES:
        item = per_serie.get(serie)
        if not item:
            return pd.DataFrame()
        predictions, pollutant = item
        if predictions is None or predictions.empty:
            return pd.DataFrame()
        work = predictions[["ventana", "tramo", "timestamp", "y_true", "y_pred"]].copy()
        work["icap_true"] = icap_array(
            pd.to_numeric(work["y_true"], errors="coerce"), pollutant
        )
        work["icap_pred"] = icap_array(
            pd.to_numeric(work["y_pred"], errors="coerce"), pollutant
        )
        work = work.dropna(subset=["icap_true", "icap_pred"])
        work["serie"] = serie
        frames.append(work)
    if len(frames) != len(ALL_SERIES):
        return pd.DataFrame()

    long = pd.concat(frames, ignore_index=True)
    counts = (
        long.groupby(["ventana", "tramo", "timestamp"])["serie"]
        .nunique()
        .rename("series")
        .reset_index()
    )
    long = long.merge(counts, on=["ventana", "tramo", "timestamp"], how="left")
    long = long[long["series"] == len(ALL_SERIES)]
    if long.empty:
        return pd.DataFrame()
    zonas = long.groupby(["ventana", "tramo", "timestamp"], as_index=False).agg(
        y_true=("icap_true", "max"),
        y_pred=("icap_pred", "max"),
    )
    return zonas.sort_values(["ventana", "tramo", "timestamp"]).reset_index(drop=True)


def _rmse(block: pd.DataFrame) -> tuple[float, int]:
    value = metrics.rmse(block["y_true"], block["y_pred"])
    n = int((block["y_true"].notna() & block["y_pred"].notna()).sum())
    return value, n


def _at_hour(timestamps, hour: int = EPISODE_HOUR) -> np.ndarray:
    """Mascara de las filas cuya hora local es `hour` (23:00 cubre el dia D)."""
    index = pd.DatetimeIndex(timestamps)
    if index.tz is None:
        index = index.tz_localize(TIMEZONE)
    return np.asarray(index.tz_convert(TIMEZONE).hour == hour)


def episode_counts(block: pd.DataFrame) -> tuple[int, int, int, int]:
    """`(tp, fp, fn, tn)` por dia del `ICAP_zona`; (0, 0, 0, 0) sin dias.

    Un dia es la fila de las `EPISODE_HOUR` locales (23:00 cubre el dia D) y el
    episodio, `y > EPISODE_THRESHOLD` sobre el ICAP. Funcion pura: la usan
    `episode_rows` y la busqueda del DMDc para puntuar el F1 por configuracion.
    """
    if block is None or block.empty:
        return 0, 0, 0, 0
    days = block.loc[_at_hour(block["timestamp"])]
    if days.empty:
        return 0, 0, 0, 0
    real = days["y_true"].to_numpy(dtype=float) > EPISODE_THRESHOLD
    pred = days["y_pred"].to_numpy(dtype=float) > EPISODE_THRESHOLD
    tp = int(np.sum(real & pred))
    fn = int(np.sum(real & ~pred))
    fp = int(np.sum(~real & pred))
    tn = int(np.sum(~real & ~pred))
    return tp, fp, fn, tn


def episode_rows(campana: str, block: pd.DataFrame, ventana: str, tramo: str) -> list[dict]:
    """Matriz de confusion y metricas de episodios por dia.

    `tp`, `fp`, `fn`, `tn` y `accuracy` llevan `n` igual al total de dias;
    `recall` y `precision`, su denominador; `f1`, `2*tp + fp + fn`. Una metrica
    sin denominador no se escribe.
    """
    tp, fp, fn, tn = episode_counts(block)
    total = tp + fp + fn + tn
    if total == 0:
        return []

    rows: list[dict] = [
        _row(campana, ICAP_SERIES, ventana, tramo, metrica, valor, total)
        for metrica, valor in (
            ("tp", tp),
            ("fp", fp),
            ("fn", fn),
            ("tn", tn),
            ("accuracy", (tp + tn) / total),
        )
    ]
    if tp + fn > 0:
        rows.append(_row(campana, ICAP_SERIES, ventana, tramo, "recall", tp / (tp + fn), tp + fn))
    if tp + fp > 0:
        rows.append(
            _row(campana, ICAP_SERIES, ventana, tramo, "precision", tp / (tp + fp), tp + fp)
        )
    if 2 * tp + fp + fn > 0:
        rows.append(
            _row(
                campana,
                ICAP_SERIES,
                ventana,
                tramo,
                "f1",
                2 * tp / (2 * tp + fp + fn),
                2 * tp + fp + fn,
            )
        )
    return rows


def icap_rows(campana: str, per_serie: dict[str, tuple[pd.DataFrame, str]]) -> list[dict]:
    """`rmse` del `ICAP_zona` horario y episodios por dia."""
    zonas = zone_frame(per_serie)
    if zonas.empty:
        return []

    rows: list[dict] = []
    for (ventana, tramo), block in zonas.groupby(["ventana", "tramo"], sort=False):
        value, n = _rmse(block)
        if n == 0:
            continue
        rows.append(_row(campana, ICAP_SERIES, ventana, tramo, "rmse", value, n))

    valid = [row["valor"] for row in rows if row["tramo"] == "valid"]
    if valid:
        rows.append(
            _row(campana, ICAP_SERIES, MEDIA, "valid", "rmse", float(np.mean(valid)), len(valid))
        )
        if len(valid) > 1:
            rows.append(
                _row(
                    campana,
                    ICAP_SERIES,
                    SD,
                    "valid",
                    "rmse",
                    float(np.std(valid, ddof=1)),
                    len(valid),
                )
            )

    test = zonas[zonas["tramo"] == TEST_WINDOW]
    ref_ini = pd.Timestamp(partitions.REF_INI, tz=partitions.TZ)
    ref_fin = pd.Timestamp(partitions.REF_FIN, tz=partitions.TZ)
    ref = test[(test["timestamp"] >= ref_ini) & (test["timestamp"] <= ref_fin)]
    if not ref.empty:
        value, n = _rmse(ref)
        if n > 0:
            rows.append(_row(campana, ICAP_SERIES, TEST_WINDOW, "ref", "rmse", value, n))

    rows.extend(episode_rows(campana, zonas[zonas["tramo"] == "valid"], TOTAL, "valid"))
    rows.extend(episode_rows(campana, test, TEST_WINDOW, "test"))
    rows.extend(episode_rows(campana, ref, TEST_WINDOW, "ref"))
    return rows


# --- Tabla -------------------------------------------------------------------
def _sorted(table: pd.DataFrame) -> pd.DataFrame:
    if table.empty:
        return table.reset_index(drop=True)[list(METRICAS_COLUMNS)]
    work = table.assign(
        _serie=table["serie"].map(lambda value: _ORDER_SERIE.get(value, 99)),
        _ventana=table["ventana"].map(lambda value: _ORDER_VENTANA.get(value, 98)),
        _tramo=table["tramo"].map(lambda value: _ORDER_TRAMO.get(value, 9)),
    )
    work = work.sort_values(["_serie", "_ventana", "_tramo", "metrica"])
    return work.drop(columns=["_serie", "_ventana", "_tramo"]).reset_index(drop=True)[
        list(METRICAS_COLUMNS)
    ]


def build(campana: str, runs: dict[str, RunData]) -> Aggregation:
    """Tabla de `metricas.parquet` de una campana y motivos de faltantes."""
    base = {
        serie: base_rows(campana, serie, run.metricas) for serie, run in runs.items()
    }
    rows: list[dict] = []
    for serie in ALL_SERIES:
        if serie in runs:
            rows.extend(series_rows(campana, serie, runs[serie].metricas))

    campana_rows, incompleta = campaign_rows(campana, base)
    rows.extend(campana_rows)

    sin_icap: str | None = None
    if incompleta is None:
        missing = [
            serie
            for serie in ALL_SERIES
            if runs[serie].predictions is None or not runs[serie].pollutant
        ]
        if missing:
            sin_icap = "sin predicciones de: " + ", ".join(missing)
        else:
            per_serie = {
                serie: (runs[serie].predictions, runs[serie].pollutant)
                for serie in ALL_SERIES
            }
            rows.extend(icap_rows(campana, per_serie))

    return Aggregation(
        tabla=_sorted(pd.DataFrame(rows, columns=list(METRICAS_COLUMNS))),
        incompleta=incompleta,
        sin_icap=sin_icap,
    )
