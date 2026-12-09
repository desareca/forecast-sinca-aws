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
