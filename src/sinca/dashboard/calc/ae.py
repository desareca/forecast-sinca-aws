"""Sección AE: lectores de `hp_reconstruccion`, `hp_curvas` y `configs` (design 7).

Puro y sin streamlit: recibe la carpeta de una campaña AE o Koopman HP y
devuelve tablas listas para graficar. Los archivos se leen de forma tolerante:
si falta el archivo o un campo, ese dato queda vacío y nunca falla.

Reconstrucción lee `zona/hp_reconstruccion.parquet` (valid y test, con
timestamp) del corte final y el ensamble (`semilla = -1`) por defecto; en
Koopman filtra el combo fijo de la entrada (`@x5` → `x5_sigmoide`). El valor
real sale de `validated/`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ...ingest.config import TIMEZONE
from ...train import config
from . import campaigns, cobertura

CONFIGS_FILE = "configs.json"
HP_CURVAS_FILE = "hp_curvas.json"
HP_RECONSTRUCCION_FILE = "hp_reconstruccion.parquet"
COLUMNAS_META_RECONSTRUCCION: tuple[str, ...] = (
    "variante",
    "corte",
    "combo",
    "semilla",
    "tramo",
    "ventana",
    "timestamp",
)

TRAMOS: tuple[str, ...] = ("valid", "test")
METRICAS_CURVA: tuple[str, ...] = ("rec", "pred", "lin", "num_lin", "den_lin")
CURVAS_COLUMNS: tuple[str, ...] = (
    "ventana",
    "semilla",
    "combo",
    "epoca",
    *METRICAS_CURVA,
)
CURVA_PRE_COLUMNS: tuple[str, ...] = ("ventana", "semilla", "combo", "epoca", "rec")
CONFIGS_COLUMNS: tuple[str, ...] = (
    "d",
    "ridge",
    "combo",
    "corte",
    "puntaje",
    "elegida",
)
MENSUAL_COLUMNS: tuple[str, ...] = ("serie", "mes", "rmse", "sesgo", "n")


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


def leer_hp_curvas(folder: str | Path) -> dict:
    """`zona/hp_curvas.json`; `{}` si falta o no es legible."""
    return _leer_json(_zona(folder) / HP_CURVAS_FILE)


def hay_reconstruccion(folder: str | Path) -> bool:
    return (_zona(folder) / HP_RECONSTRUCCION_FILE).is_file()


def leer_reconstruccion(
    folder: str | Path,
    *,
    tramo: str | None = None,
    serie: str | None = None,
) -> pd.DataFrame:
    """`zona/hp_reconstruccion.parquet`; solo la serie y el tramo pedidos.

    Con `serie`, pyarrow lee solo esa columna (más las de control) y, con
    `tramo`, filtra en la lectura. Vacío si falta o no es legible.
    """
    path = _zona(folder) / HP_RECONSTRUCCION_FILE
    columnas = list(COLUMNAS_META_RECONSTRUCCION)
    if serie is not None:
        if str(serie) not in config.SERIES:
            return pd.DataFrame()
        columnas.append(str(serie))
    else:
        columnas.extend(config.ALL_SERIES)
    filtros = [("tramo", "==", str(tramo))] if tramo is not None else None
    try:
        return pq.read_table(
            path, columns=columnas, filters=filtros
        ).to_pandas()
    except Exception:
        try:
            return pd.read_parquet(path)
        except (OSError, ValueError):
            return pd.DataFrame()


def leer_opciones_reconstruccion(
    folder: str | Path,
) -> tuple[list[str], list[int]]:
    """Tramos y cortes presentes en `hp_reconstruccion.parquet`."""
    path = _zona(folder) / HP_RECONSTRUCCION_FILE
    if not path.is_file():
        return [], []
    try:
        tabla = pq.read_table(path, columns=["tramo", "corte"])
        cortes_serie = pd.to_numeric(
            tabla.column("corte").to_pandas(), errors="coerce"
        )
    except Exception:
        return [], []
    tramos = [
        str(valor)
        for valor in dict.fromkeys(
            str(item) for item in tabla.column("tramo").to_pylist() if item is not None
        )
    ]
    ordenados = [tramo for tramo in TRAMOS if tramo in tramos] or tramos
    cortes = sorted(int(valor) for valor in cortes_serie.dropna().unique())
    return ordenados, cortes


# --- Reconstrucción -----------------------------------------------------------
def filtrar_combo(frame: pd.DataFrame, x5: bool) -> pd.DataFrame:
    """Deja el combo fijo de la entrada (`x5_sigmoide` o `x1_sigmoide`)."""
    if frame.empty or "combo" not in frame.columns:
        return frame
    if not bool(frame["combo"].notna().any()):
        return frame
    fijo = "x5_sigmoide" if x5 else "x1_sigmoide"
    mascara = frame["combo"].astype(str) == fijo
    if not bool(mascara.any()):
        return frame
    return frame[mascara]


def preparar_reconstruccion(
    frame: pd.DataFrame,
    *,
    tramo: str | None = None,
    corte: int | None = None,
    semilla: int = -1,
    x5: bool = False,
) -> pd.DataFrame:
    """Ancha con timestamp en el índice: tramo, corte final y ensamble.

    `corte=None` toma el mayor corte del archivo; `semilla=-1` es el ensamble.
    Con `combo` con valores en el archivo filtra el combo fijo de la entrada.
    """
    if frame is None or frame.empty:
        return pd.DataFrame()
    out = frame
    if tramo is not None and "tramo" in out.columns:
        out = out[out["tramo"].astype(str) == str(tramo)]
    out = filtrar_combo(out, x5)
    if out.empty:
        return pd.DataFrame()
    if "corte" in out.columns:
        valores = pd.to_numeric(out["corte"], errors="coerce").dropna()
        if not valores.empty:
            objetivo = int(valores.max()) if corte is None else int(corte)
            out = out[pd.to_numeric(out["corte"], errors="coerce") == objetivo]
    if semilla is not None and "semilla" in out.columns:
        out = out[pd.to_numeric(out["semilla"], errors="coerce") == int(semilla)]
    if out.empty or "timestamp" not in out.columns:
        return pd.DataFrame()
    out = out.copy()
    out.index = pd.to_datetime(out["timestamp"])
    out.index.name = "timestamp"
    series = [serie for serie in config.ALL_SERIES if serie in out.columns]
    if not series:
        return pd.DataFrame()
    return out[series].sort_index()


def reconstruccion(
    folder: str | Path,
    *,
    tramo: str | None = None,
    corte: int | None = None,
    semilla: int = -1,
    x5: bool = False,
) -> pd.DataFrame:
    """Reconstrucción ancha con timestamp en el índice (corte final y ensamble)."""
    return preparar_reconstruccion(
        leer_reconstruccion(folder),
        tramo=tramo,
        corte=corte,
        semilla=semilla,
        x5=x5,
    )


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


# --- Curvas de entrenamiento (`hp_curvas.json`) -------------------------------
def _combo(valor):
    if valor is None:
        return None
    if isinstance(valor, float) and np.isnan(valor):
        return None
    return str(valor)


def _epoca(paso: dict, posicion: int):
    valor = paso.get("epoca")
    if valor is None:
        return posicion + 1
    try:
        return int(valor)
    except (TypeError, ValueError):
        return posicion + 1


def _entradas_curvas(doc: dict) -> list[dict]:
    entradas = doc.get("curvas") if isinstance(doc, dict) else None
    return [item for item in entradas or [] if isinstance(item, dict)]


def curvas_hp(doc: dict) -> pd.DataFrame:
    """Historial largo por ventana, semilla y combo: pérdidas por época.

    La época sale del propio paso (`epoca`, con época 0 en Koopman) o, si no
    está, de su posición empezando en 1 (AE).
    """
    rows: list[dict] = []
    for item in _entradas_curvas(doc):
        ventana = item.get("ventana")
        semilla = item.get("semilla")
        combo = _combo(item.get("combo"))
        historial = item.get("historial")
        for posicion, paso in enumerate(
            historial if isinstance(historial, list) else []
        ):
            if not isinstance(paso, dict):
                continue
            rows.append(
                {
                    "ventana": ventana,
                    "semilla": semilla,
                    "combo": combo,
                    "epoca": _epoca(paso, posicion),
                    **{metrica: paso.get(metrica) for metrica in METRICAS_CURVA},
                }
            )
    frame = pd.DataFrame(rows, columns=list(CURVAS_COLUMNS))
    if frame.empty:
        return frame
    frame["epoca"] = pd.to_numeric(frame["epoca"], errors="coerce").astype("Int64")
    for metrica in METRICAS_CURVA:
        frame[metrica] = pd.to_numeric(frame[metrica], errors="coerce").astype(float)
    return frame


def curva_pre_hp(doc: dict) -> pd.DataFrame:
    """`curva_pre` del precalentado por ventana, semilla y combo."""
    rows: list[dict] = []
    for item in _entradas_curvas(doc):
        curva = item.get("curva_pre")
        for posicion, paso in enumerate(
            curva if isinstance(curva, list) else []
        ):
            if not isinstance(paso, dict):
                continue
            rows.append(
                {
                    "ventana": item.get("ventana"),
                    "semilla": item.get("semilla"),
                    "combo": _combo(item.get("combo")),
                    "epoca": _epoca(paso, posicion),
                    "rec": paso.get("rec"),
                }
            )
    frame = pd.DataFrame(rows, columns=list(CURVA_PRE_COLUMNS))
    if frame.empty:
        return frame
    frame["epoca"] = pd.to_numeric(frame["epoca"], errors="coerce").astype("Int64")
    frame["rec"] = pd.to_numeric(frame["rec"], errors="coerce").astype(float)
    return frame


# --- Configs (`configs.json`) -------------------------------------------------
def _numero(valor):
    try:
        return float(valor)
    except (TypeError, ValueError):
        return float("nan")


def _combo_texto(valor):
    if isinstance(valor, dict):
        return " · ".join(f"{clave}={dato}" for clave, dato in valor.items())
    if valor is None:
        return None
    return str(valor)


def elegida(doc: dict) -> dict:
    """`elegida` de `configs.json`; `{}` si falta."""
    valor = doc.get("elegida") if isinstance(doc, dict) else None
    return dict(valor) if isinstance(valor, dict) else {}


def sin_eleccion(doc: dict) -> bool:
    """`sin_eleccion` de `configs.json`."""
    return bool(doc.get("sin_eleccion")) if isinstance(doc, dict) else False


def _es_elegida(item: dict, elegida_doc: dict) -> bool:
    if bool(item.get("elegida")):
        return True
    if not elegida_doc:
        return False
    cfg = item.get("config") if isinstance(item.get("config"), dict) else {}
    for clave, valor in elegida_doc.items():
        actual = item.get(clave, cfg.get(clave))
        if actual != valor:
            return False
    return True


def configs(doc: dict) -> pd.DataFrame:
    """Tabla de `configs.json`: `d`, `ridge` o combo, `corte`, `puntaje` y `elegida`.

    Solo aparecen las columnas que traen las configuraciones; la elegida (por
    el campo o por coincidir con `elegida`) queda marcada.
    """
    entradas = doc.get("configs") if isinstance(doc, dict) else None
    elegida_doc = elegida(doc)
    rows: list[dict] = []
    vistas: set[str] = set()
    for item in entradas or []:
        if not isinstance(item, dict):
            continue
        cfg = item.get("config") if isinstance(item.get("config"), dict) else {}
        fila: dict = {}
        for campo in ("d", "ridge"):
            if campo in item or campo in cfg:
                vistas.add(campo)
                fila[campo] = _numero(item.get(campo, cfg.get(campo)))
        if "combo" in item or "combo" in cfg:
            vistas.add("combo")
            fila["combo"] = _combo_texto(item.get("combo", cfg.get("combo")))
        if "corte" in item or "corte" in cfg:
            vistas.add("corte")
            fila["corte"] = _numero(item.get("corte", cfg.get("corte")))
        if "puntaje" in item or "puntaje" in cfg:
            vistas.add("puntaje")
            fila["puntaje"] = _numero(item.get("puntaje", cfg.get("puntaje")))
        fila["elegida"] = _es_elegida(item, elegida_doc)
        rows.append(fila)
    columnas = [
        campo
        for campo in CONFIGS_COLUMNS
        if campo == "elegida" or campo in vistas
    ]
    if not rows:
        return pd.DataFrame(columns=list(CONFIGS_COLUMNS))
    tabla = pd.DataFrame(rows, columns=columnas)
    if sin_eleccion(doc) and "elegida" in tabla.columns:
        tabla = tabla.drop(columns="elegida")
    return tabla
