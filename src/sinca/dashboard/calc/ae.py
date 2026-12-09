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


# --- Entrenamiento (design 9) -------------------------------------------------
def curvas_entrenamiento(doc: dict) -> pd.DataFrame:
    """Curvas del test por semilla: `rec` y `pred` por época.

    `pred` puede traer nulos (β = 0) y queda vacío en esas épocas.
    """
    rows: list[dict] = []
    semillas = doc.get("semillas") if isinstance(doc, dict) else None
    for item in semillas or []:
        if not isinstance(item, dict):
            continue
        rec = item.get("rec") or []
        pred = item.get("pred") or []
        semilla = item.get("semilla")
        for posicion, valor in enumerate(rec):
            rows.append(
                {
                    "semilla": semilla,
                    "epoca": posicion + 1,
                    "rec": valor,
                    "pred": pred[posicion] if posicion < len(pred) else None,
                }
            )
    frame = pd.DataFrame(rows, columns=list(CURVAS_COLUMNS))
    return frame.astype({"rec": float, "pred": float}) if not frame.empty else frame


def opciones_busqueda(doc: dict) -> pd.DataFrame:
    """(d, ventana, semilla) disponibles en `curvas["busqueda"]`, en su orden."""
    rows: list[dict] = []
    busqueda = doc.get("busqueda") if isinstance(doc, dict) else None
    for item in busqueda or []:
        if not isinstance(item, dict):
            continue
        clave = {campo: item.get(campo) for campo in OPCIONES_COLUMNS}
        if clave not in rows:
            rows.append(clave)
    return pd.DataFrame(rows, columns=list(OPCIONES_COLUMNS))


def _rmse_pond(entrada: dict) -> dict:
    """`rmse_pond` por ridge; un escalar (fixture viejo) cuenta como un ridge."""
    valor = entrada.get("rmse_pond")
    if isinstance(valor, dict):
        return {str(clave): dato for clave, dato in valor.items()}
    if valor is None:
        return {}
    return {"ridge": valor}


def curva_busqueda(
    doc: dict,
    d: int | None = None,
    ventana: str | None = None,
    semilla: int | None = None,
) -> dict | None:
    """Curva de un (d, ventana, semilla) de la búsqueda, con sus marcas.

    Devuelve `d`, `ventana`, `semilla`, `mejor_epoca`, `epocas`, `baja_lr` y
    `curvas` (largo: época, `rec`, `pred`, `ridge` y `rmse_pond`). Sin
    coincidencia, `None`.
    """
    busqueda = doc.get("busqueda") if isinstance(doc, dict) else None
    for item in busqueda or []:
        if not isinstance(item, dict):
            continue
        if d is not None and item.get("d") != d:
            continue
        if ventana is not None and item.get("ventana") != ventana:
            continue
        if semilla is not None and item.get("semilla") != semilla:
            continue
        return _curva(item)
    return None


def _curva(item: dict) -> dict:
    rows: list[dict] = []
    for entrada in item.get("curvas") or []:
        if not isinstance(entrada, dict):
            continue
        valores = _rmse_pond(entrada)
        if not valores:
            valores = {None: None}
        for ridge, rmse in valores.items():
            rows.append(
                {
                    "epoca": entrada.get("epoca"),
                    "rec": entrada.get("rec"),
                    "pred": entrada.get("pred"),
                    "ridge": ridge,
                    "rmse_pond": rmse,
                }
            )
    curvas = pd.DataFrame(rows, columns=list(CURVA_COLUMNS))
    return {
        "d": item.get("d"),
        "ventana": item.get("ventana"),
        "semilla": item.get("semilla"),
        "mejor_epoca": item.get("mejor_epoca"),
        "epocas": item.get("epocas"),
        "baja_lr": tuple(item.get("baja_lr") or ()),
        "curvas": curvas,
    }


def epocas_test(doc: dict) -> dict:
    """Épocas del test (E) y época de su bajada de lr; `None` si no están."""
    test = doc.get("test") if isinstance(doc, dict) else None
    test = test if isinstance(test, dict) else {}

    def _entero(valor):
        try:
            return int(valor)
        except (TypeError, ValueError):
            return None

    return {
        "epocas": _entero(test.get("epocas")),
        "baja_lr_en": _entero(test.get("baja_lr_en")),
    }


def histogramas(doc: dict) -> pd.DataFrame:
    """Conteo de mejores épocas y épocas totales, de la búsqueda y del reajuste."""
    rows: list[dict] = []
    for origen in HISTOGRAMA_ORIGENES:
        entradas = doc.get(origen) if isinstance(doc, dict) else None
        for tipo in HISTOGRAMA_TIPOS:
            valores = [
                int(item[tipo])
                for item in entradas or []
                if isinstance(item, dict) and isinstance(item.get(tipo), (int, float))
            ]
            for epoca, n in pd.Series(valores, dtype="int64").value_counts().sort_index().items():
                rows.append(
                    {"origen": origen, "tipo": tipo, "epoca": int(epoca), "n": int(n)}
                )
    return pd.DataFrame(rows, columns=list(HISTOGRAMA_COLUMNS))


# --- Configs (design 9) -------------------------------------------------------
def _numero(valor):
    try:
        return float(valor)
    except (TypeError, ValueError):
        return float("nan")


def configs(doc: dict) -> pd.DataFrame:
    """Tabla de `configs.json` con la elegida marcada y `mejor_epoca_mediana`.

    La columna `mejor_epoca_mediana` solo aparece si alguna config la trae
    (campañas GEC).
    """
    entradas = doc.get("configs") if isinstance(doc, dict) else None
    elegida = doc.get("elegida") if isinstance(doc, dict) else None
    rows: list[dict] = []
    tiene_mediana = False
    for item in entradas or []:
        if not isinstance(item, dict):
            continue
        cfg = item.get("config") if isinstance(item.get("config"), dict) else {}
        mediana = item.get("mejor_epoca_mediana")
        tiene_mediana = tiene_mediana or mediana is not None
        rows.append(
            {
                "d": _numero(cfg.get("d")),
                "ridge": _numero(cfg.get("ridge")),
                "puntaje": _numero(item.get("puntaje")),
                "f1": _numero(item.get("f1")),
                "tp": _numero(item.get("tp")),
                "fp": _numero(item.get("fp")),
                "fn": _numero(item.get("fn")),
                "dias": _numero(item.get("dias")),
                "rmse_rec": _numero(item.get("rmse_rec")),
                "lambda_max": _numero(item.get("lambda_max")),
                "mejor_epoca_mediana": _numero(mediana),
                "en_tolerancia": bool(item.get("en_tolerancia")),
                "elegida": bool(item.get("elegida") or cfg == elegida),
            }
        )
    columnas = [
        campo
        for campo in CONFIGS_COLUMNS
        if campo != "mejor_epoca_mediana" or tiene_mediana
    ]
    return pd.DataFrame(rows, columns=columnas)


def control_test(doc: dict) -> pd.DataFrame:
    """La mejor por `rmse_pond` frente a la elegida, del test."""
    control = doc.get("control_test") if isinstance(doc, dict) else None
    control = control if isinstance(control, dict) else {}
    rows: list[dict] = []
    for clave, etiqueta in CONTROL_ETIQUETAS.items():
        item = control.get(clave)
        if not isinstance(item, dict):
            continue
        cfg = item.get("config") if isinstance(item.get("config"), dict) else {}
        rows.append(
            {
                "criterio": etiqueta,
                "d": _numero(cfg.get("d")),
                "ridge": _numero(cfg.get("ridge")),
                "rmse_pond": _numero(item.get("rmse_pond")),
                "f1": _numero(item.get("f1")),
                "dias": _numero(item.get("dias")),
            }
        )
    return pd.DataFrame(rows, columns=list(CONTROL_COLUMNS))
