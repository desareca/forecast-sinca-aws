"""Sección AE: reconstrucción, curvas y configs (design 9).

Puro y sin streamlit: recibe la carpeta de una campaña AE o el documento de uno
de sus JSON y devuelve tablas listas para graficar. Los JSON del run `zona`
(`configs.json`, `entrenamiento.json`, `curvas.json`) se leen de forma
tolerante: si falta el archivo o un campo, ese dato queda vacío y nunca falla.

La reconstrucción del test viene en `zona/reconstruccion.parquet` sin
timestamp; el índice se arma desde el inicio del test de la partición y se
verifica contra `predictions.parquet`. El valor real sale de `validated/`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ...ingest.config import TIMEZONE
from ...train import config, partition
from . import campaigns, cobertura

CONFIGS_FILE = "configs.json"
ENTRENAMIENTO_FILE = "entrenamiento.json"
CURVAS_FILE = "curvas.json"
RECONSTRUCCION_FILE = "reconstruccion.parquet"
PREDICCIONES_FILE = "predictions.parquet"

VALID_NO_GUARDADA = (
    "valid no está guardada: el job solo guarda la reconstrucción del test"
)

CURVAS_COLUMNS: tuple[str, ...] = ("semilla", "epoca", "rec", "pred")
CURVA_COLUMNS: tuple[str, ...] = ("epoca", "rec", "pred", "ridge", "rmse_pond")
OPCIONES_COLUMNS: tuple[str, ...] = ("d", "ventana", "semilla")
HISTOGRAMA_COLUMNS: tuple[str, ...] = ("origen", "tipo", "epoca", "n")
MENSUAL_COLUMNS: tuple[str, ...] = ("serie", "mes", "rmse", "sesgo", "n")
CONFIGS_COLUMNS: tuple[str, ...] = (
    "d",
    "ridge",
    "puntaje",
    "f1",
    "tp",
    "fp",
    "fn",
    "dias",
    "rmse_rec",
    "lambda_max",
    "mejor_epoca_mediana",
    "en_tolerancia",
    "elegida",
)
CONTROL_COLUMNS: tuple[str, ...] = ("criterio", "d", "ridge", "rmse_pond", "f1", "dias")
CONTROL_ETIQUETAS: dict[str, str] = {
    "mejor_rmse": "mejor rmse_pond",
    "elegida": "elegida",
}
HISTOGRAMA_ORIGENES: tuple[str, ...] = ("busqueda", "reajuste")
HISTOGRAMA_TIPOS: tuple[str, ...] = ("mejor_epoca", "epocas")


class IndiceNoCalza(ValueError):
    """El índice de la reconstrucción no cubre las horas del test."""


def listar_ae(directory: str | Path):
    """Campañas de la sección AE: incluidas y excluidas con su motivo."""
    return cobertura.seccion(cobertura.AE, directory)


# --- Lectores tolerantes ------------------------------------------------------
def _leer_json(path: Path) -> dict:
    """Documento JSON de `path`; `{}` si falta, no es legible o no es dict."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _zona(folder: str | Path) -> Path:
    return Path(folder) / campaigns.ZONA_DIR


def leer_configs(folder: str | Path) -> dict:
    """`zona/configs.json`; `{}` si falta o no es legible."""
    return _leer_json(_zona(folder) / CONFIGS_FILE)


def leer_entrenamiento(folder: str | Path) -> dict:
    """`zona/entrenamiento.json`; `{}` si falta o no es legible."""
    return _leer_json(_zona(folder) / ENTRENAMIENTO_FILE)


def leer_curvas(folder: str | Path) -> dict:
    """`zona/curvas.json`; `{}` en las campañas fijas (no lo guardan)."""
    return _leer_json(_zona(folder) / CURVAS_FILE)


def leer_reconstruccion(folder: str | Path) -> pd.DataFrame:
    """`zona/reconstruccion.parquet`; vacío si falta o no es legible."""
    path = _zona(folder) / RECONSTRUCCION_FILE
    try:
        return pd.read_parquet(path)
    except (OSError, ValueError):
        return pd.DataFrame()


# --- Reconstrucción (design 9) ------------------------------------------------
def indice_reconstruccion(
    filas: int, ini: str | pd.Timestamp = partition.TEST_INI
) -> pd.DatetimeIndex:
    """Grilla horaria del test: `periods = filas` desde el inicio del test."""
    inicio = pd.Timestamp(ini)
    if inicio.tz is None:
        inicio = inicio.tz_localize(TIMEZONE)
    return pd.date_range(inicio, periods=int(filas), freq="h")


def predicciones_test(folder: str | Path) -> pd.DataFrame:
    """`predictions.parquet` del tramo test del primer run; vacío si no hay."""
    doc = campaigns.campaign_doc(folder)
    for item in config.series_runs(doc):
        path = Path(folder) / str(item.get("run")) / PREDICCIONES_FILE
        if not path.is_file():
            continue
        frame = pd.read_parquet(path)
        if "tramo" not in frame.columns:
            return frame
        return frame[frame["tramo"] == partition.TEST_WINDOW].reset_index(drop=True)
    return pd.DataFrame(columns=["timestamp", "tramo"])


def _stamps(frame: pd.DataFrame) -> pd.DatetimeIndex:
    if frame is None or frame.empty or "timestamp" not in frame.columns:
        return pd.DatetimeIndex([])
    return pd.DatetimeIndex(pd.to_datetime(frame["timestamp"]))


def verificar_indice(indice: pd.DatetimeIndex, predicciones: pd.DataFrame) -> None:
    """`IndiceNoCalza` si las horas del test no caen dentro de `indice`."""
    stamps = _stamps(predicciones)
    if stamps.empty:
        return
    if stamps.min() < indice[0] or stamps.max() > indice[-1]:
        raise IndiceNoCalza(
            "el índice de la reconstrucción no cubre las horas del test: "
            f"{stamps.min()} a {stamps.max()} fuera de "
            f"{indice[0]} a {indice[-1]}"
        )


def reconstruccion(
    folder: str | Path, predicciones: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Reconstrucción del test con su índice, verificada contra las predicciones.

    Una fila por hora desde el inicio del test, con una columna por serie. Si
    no se pasan las predicciones, se leen del primer run de la campaña.
    """
    rec = leer_reconstruccion(folder)
    if rec.empty:
        return rec
    indice = indice_reconstruccion(len(rec))
    if predicciones is None:
        predicciones = predicciones_test(folder)
    verificar_indice(indice, predicciones)
    rec = rec.copy()
    rec.index = indice
    rec.index.name = "timestamp"
    return rec


def _local(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if index.tz is None:
        return index.tz_localize(TIMEZONE)
    return index.tz_convert(TIMEZONE)


def mensual(reconstruido: pd.DataFrame, reales: pd.DataFrame) -> pd.DataFrame:
    """`rmse` y sesgo mensual en µg/m³ por serie, sobre las horas comunes.

    `reconstruido` y `reales` son anchos, con timestamp en el índice y una
    columna por serie. Las horas sin alguno de los dos valores quedan fuera.
    """
    if reconstruido is None or reconstruido.empty or reales is None or reales.empty:
        return pd.DataFrame(columns=list(MENSUAL_COLUMNS))
    index = reconstruido.index.intersection(reales.index)
    if index.empty:
        return pd.DataFrame(columns=list(MENSUAL_COLUMNS))
    rec = reconstruido.loc[index]
    real = reales.loc[index]
    rows: list[dict] = []
    for serie in rec.columns:
        if serie not in real.columns:
            continue
        pair = pd.DataFrame({"rec": rec[serie], "real": real[serie]}).dropna()
        if pair.empty:
            continue
        pair = pair.assign(
            mes=_local(pd.DatetimeIndex(pair.index)).strftime("%Y-%m")
        )
        for mes, block in pair.groupby("mes", sort=True):
            error = block["rec"] - block["real"]
            rows.append(
                {
                    "serie": str(serie),
                    "mes": str(mes),
                    "rmse": float(np.sqrt(np.mean(error**2))),
                    "sesgo": float(np.mean(error)),
                    "n": int(len(error)),
                }
            )
    return pd.DataFrame(rows, columns=list(MENSUAL_COLUMNS))
