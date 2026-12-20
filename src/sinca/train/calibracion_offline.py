"""Calibracion offline sin reentrenar (D67, design 2-4).

Nucleo puro (numpy y pandas, sin `torch`): ajusta y aplica V0 y V2+V4+V1
por (ventana, serie) con `calibracion.py`, y lee las filas de bloques de
`hp_predicciones.parquet`, y escribe las alternas y los JSON de coeficientes.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import calibracion, config, dmd, dmdc, gec

ALPHA = calibracion.ALPHA
SERIES: tuple[str, ...] = config.ALL_SERIES
MODELOS_DMD: tuple[str, ...] = ("dmd", "dmd_entradas")


# --- Ajuste y aplicacion (design 2) ------------------------------------------
def ajustar_v0(y, yhat, umbral, alpha: float = ALPHA) -> tuple[float, float, int]:
    """`(a, b, n)` de V0; `n` cuenta las filas finitas de `y` y `yhat`."""
    y = np.asarray(y, dtype=float).reshape(-1)
    yhat = np.asarray(yhat, dtype=float).reshape(-1)
    n = int(np.sum(np.isfinite(y) & np.isfinite(yhat)))
    a, b = calibracion.ajustar(y, yhat, umbral, alpha)
    return float(a), float(b), n


def aplicar_v0(yhat, a: float, b: float) -> np.ndarray:
    """V0 con recorte `max(0, a + b*yhat)`."""
    return calibracion.aplicar(yhat, a, b)


def ajustar_v241(
    y,
    yhat,
    x_t,
    umbral,
    mask_gec,
    alpha: float = ALPHA,
) -> tuple[float, float, float, int]:
    """`(a, b, c, n)` de V2+V4+V1; `n` cuenta las filas finitas de `y` y `yhat`."""
    y = np.asarray(y, dtype=float).reshape(-1)
    yhat = np.asarray(yhat, dtype=float).reshape(-1)
    n = int(np.sum(np.isfinite(y) & np.isfinite(yhat)))
    a, b, c = calibracion.ajustar_v241(y, yhat, x_t, umbral, mask_gec, alpha)
    return float(a), float(b), float(c), n


def aplicar_v241(
    yhat,
    x_t,
    umbral,
    mask_gec,
    a: float,
    b: float,
    c: float,
) -> np.ndarray:
    """V2+V4+V1 con recorte `max(0, ·)` despues de aplicar."""
    salida = calibracion.aplicar_v241(yhat, x_t, umbral, mask_gec, a, b, c)
    return np.maximum(0.0, salida)


# --- Lectura de bloques (design 3) -------------------------------------------
@dataclass
class FilasBloques:
    """Filas de bloques alineadas con la ventana."""

    timestamps: pd.DatetimeIndex
    y: np.ndarray
    yhat: np.ndarray
    x_t: np.ndarray
    mask_gec: np.ndarray
    umbrales: np.ndarray


def _filtros_bloques(ventana, corte: int, combo) -> list:
    filtros = [
        ("tramo", "=", "bloques"),
        ("semilla", "=", -1),
        ("corte", "=", int(corte)),
        ("variante", "=", "aprendida"),
        ("ventana", "=", str(ventana.nombre)),
    ]
    if combo is None:
        filtros.append(("combo", "in", [None]))
    else:
        filtros.append(("combo", "=", str(combo)))
    return filtros


def leer_bloques(
    path: str | Path,
    ventana,
    corte: int,
    combo: str | None = None,
    series: tuple[str, ...] = SERIES,
) -> FilasBloques:
    """Filas de `hp_predicciones.parquet` del ensamble en el corte final.

    Filtra `tramo = bloques`, `semilla = -1`, `corte`, `variante = aprendida`
    y `combo` (o nulo) con filtro de pyarrow. Descarta las filas NaN y alinea
    con `target`, `x_t`, `mask_gec` y `umbrales` de la ventana.
    """
    columnas = ["timestamp", *series]
    tabla = pq.read_table(
        str(path),
        columns=columnas,
        filters=_filtros_bloques(ventana, corte, combo),
    )
    frame = tabla.to_pandas()
    valores = frame[list(series)].to_numpy(dtype=float)
    finitas = np.isfinite(valores).all(axis=1)
    frame = frame.loc[finitas].reset_index(drop=True)
    valores = valores[finitas]
    stamps = pd.DatetimeIndex(frame["timestamp"])
    if len(stamps) and stamps.tz is None and ventana.index.tz is not None:
        stamps = stamps.tz_localize(ventana.index.tz)
    pos = ventana.index.get_indexer(stamps)
    if (pos < 0).any():
        raise ValueError(
            f"{ventana.nombre}: timestamps de bloques fuera de la ventana"
        )
    target = np.asarray(ventana.target, dtype=float)[pos]
    x_t = calibracion.media_movil_24h(ventana.raw)[pos]
    return FilasBloques(
        timestamps=stamps,
        y=target[:, : len(series)],
        yhat=valores,
        x_t=x_t[:, : len(series)],
        mask_gec=gec.zone_mask(ventana.index[pos]),
        umbrales=np.asarray(ventana.umbrales, dtype=float)[: len(series)],
    )


# --- DMD/DMDc desde operadores (design 3) ------------------------------------
def leer_operadores(
    datos, ventana: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """`(K, U, B)` de una ventana desde `operadores.npz`; `B` si existe."""
    claves = set(datos.files) if hasattr(datos, "files") else set(datos)
    faltan = [
        f"{ventana}_{sufijo}"
        for sufijo in ("K", "U")
        if f"{ventana}_{sufijo}" not in claves
    ]
    if faltan:
        raise ValueError(
            f"operadores.npz incompleto: faltan {', '.join(faltan)}"
        )
    K = np.asarray(datos[f"{ventana}_K"], dtype=float)
    U = np.asarray(datos[f"{ventana}_U"], dtype=float)
    clave_b = f"{ventana}_B"
    B = np.asarray(datos[clave_b], dtype=float) if clave_b in claves else None
    return K, U, B


def predecir_rango(
    ventana,
    K: np.ndarray,
    U: np.ndarray,
    h: int,
    ini: int,
    fin: int,
    *,
    modelo: str = "dmd",
    B: np.ndarray | None = None,
    m: int | None = None,
) -> np.ndarray:
    """Prediccion de `[ini, fin]` segun `modelo`: `dmd` o `dmd_entradas`."""
    if modelo == "dmd":
        return dmd.predict_range(ventana, K, U, h, ini, fin)
    if modelo == "dmd_entradas":
        return dmdc.predict_range(ventana, K, B, U, h, ini, fin, m=m)
    raise ValueError(f"modelo DMD desconocido: {modelo!r}")


def diferencia_maxima(
    base: pd.DataFrame,
    ventana,
    pred: np.ndarray,
    serie: int,
    tramo: str,
) -> float:
    """Maximo `|pred - base.y_pred|` en las filas de `base` de ventana y tramo.

    Devuelve `inf` si una fila de `base` no se puede alinear o la prediccion
    reconstruida no es finita; 0 si `base` no tiene filas de esa celda.
    """
    filas = base
    if "tramo" in filas.columns:
        filas = filas[filas["tramo"].astype(str) == str(tramo)]
    filas = filas[filas["ventana"].astype(str) == str(ventana.nombre)]
    if len(filas) == 0:
        return 0.0
    ini, fin = ventana.tramos[tramo]
    idx = pd.DatetimeIndex(ventana.index[ini : fin + 1])
    stamps = pd.DatetimeIndex(filas["timestamp"])
    if stamps.tz is None and idx.tz is not None:
        stamps = stamps.tz_localize(idx.tz)
    pos = idx.get_indexer(stamps)
    if (pos < 0).any():
        return float("inf")
    valores = np.asarray(pred, dtype=float)[pos, int(serie)]
    if not np.isfinite(valores).all():
        return float("inf")
    esperado = filas["y_pred"].to_numpy(dtype=float)
    return float(np.max(np.abs(valores - esperado)))


# --- Aplicacion y salidas (design 4) -----------------------------------------
COLUMNAS_SALIDA: tuple[str, ...] = (
    "ventana",
    "tramo",
    "timestamp",
    "y_true",
    "y_pred",
)
ARCHIVOS_ALTERNAS: dict[tuple[str, bool], str] = {
    ("v0", False): "predictions_v0.parquet",
    ("v241", False): "predictions_v241.parquet",
    ("v0", True): "predictions_x5_v0.parquet",
    ("v241", True): "predictions_x5_v241.parquet",
}


@dataclass
class ContextoVentana:
    """Contexto de la ventana para aplicar V2+V4+V1 sobre las predicciones."""

    index: pd.DatetimeIndex
    x_t: np.ndarray
    mask_gec: np.ndarray
    umbrales: np.ndarray


def contexto_ventana(ventana) -> ContextoVentana:
    return ContextoVentana(
        index=pd.DatetimeIndex(ventana.index),
        x_t=calibracion.media_movil_24h(ventana.raw),
        mask_gec=gec.zone_mask(ventana.index),
        umbrales=np.asarray(ventana.umbrales, dtype=float),
    )


def archivo_alterna(variante: str, x5: bool = False) -> str:
    if (variante, bool(x5)) not in ARCHIVOS_ALTERNAS:
        raise ValueError(f"alterna desconocida: {variante!r} x5={x5}")
    return ARCHIVOS_ALTERNAS[(variante, bool(x5))]


def _fila_por_ventana(filas: list[dict], serie: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for fila in filas:
        if str(fila.get("serie")) != str(serie):
            continue
        clave = str(fila.get("ventana"))
        if clave in out:
            raise ValueError(f"{serie}: coeficientes repetidos en ventana {clave}")
        out[clave] = fila
    return out


def calcular_alterna(
    base: pd.DataFrame,
    serie: str,
    variante: str,
    filas: list[dict],
    contextos: dict[str, ContextoVentana],
) -> pd.DataFrame:
    """Alterna sobre las filas de `base` con las mismas claves y `y_true`."""
    if variante not in ("v0", "v241"):
        raise ValueError(f"variante desconocida: {variante!r}")
    coefs = _fila_por_ventana(filas, serie)
    if serie not in SERIES:
        raise ValueError(f"serie desconocida: {serie!r}")
    s_idx = list(SERIES).index(serie)

    out = base[list(COLUMNAS_SALIDA)].copy()
    yhat = base["y_pred"].to_numpy(dtype=float)
    y_pred = np.empty(len(base), dtype=float)
    ventanas = base["ventana"].astype(str).to_numpy()
    stamps = base["timestamp"].to_numpy()
    for nombre in pd.unique(ventanas):
        sel = ventanas == nombre
        coef = coefs.get(str(nombre))
        if coef is None:
            raise ValueError(f"{serie}: faltan coeficientes de {variante} en {nombre}")
        if variante == "v0":
            y_pred[sel] = aplicar_v0(yhat[sel], coef["a"], coef["b"])
        else:
            ctx = contextos[str(nombre)]
            idx = pd.DatetimeIndex(stamps[sel])
            if idx.tz is None and ctx.index.tz is not None:
                idx = idx.tz_localize(ctx.index.tz)
            pos = ctx.index.get_indexer(idx)
            if (pos < 0).any():
                raise ValueError(f"{serie}: timestamps fuera de la ventana {nombre}")
            y_pred[sel] = aplicar_v241(
                yhat[sel],
                ctx.x_t[pos, s_idx],
                ctx.umbrales[s_idx],
                ctx.mask_gec[pos],
                coef["a"],
                coef["b"],
                coef["c"],
            )
    out["y_pred"] = y_pred
    return out


def _guardar_alternas(
    carpeta: Path,
    variante: str,
    filas: list[dict],
    contextos: dict[str, ContextoVentana],
    x5: bool,
) -> list[Path]:
    nombre_base = "predictions_x5.parquet" if x5 else "predictions.parquet"
    escritos: list[Path] = []
    for serie in SERIES:
        base_path = carpeta / serie / nombre_base
        if not base_path.is_file():
            raise ValueError(f"falta {base_path}")
        base = pd.read_parquet(base_path)
        out = calcular_alterna(base, serie, variante, filas, contextos)
        destino = base_path.with_name(archivo_alterna(variante, x5))
        out.to_parquet(destino, index=False)
        escritos.append(destino)
    return escritos


def fila_parametros(
    ventana,
    serie: str,
    a: float,
    b: float,
    n: int,
    *,
    c: float | None = None,
    combo: str | None = None,
) -> dict:
    fila: dict = {"ventana": str(ventana)}
    if combo is not None:
        fila["combo"] = str(combo)
    fila["serie"] = str(serie)
    fila["a"] = float(a)
    fila["b"] = float(b)
    if c is not None:
        fila["c"] = float(c)
    fila["n"] = int(n)
    return fila


def doc_calibracion(
    modo: str,
    filas: list[dict],
    *,
    ajuste: str | None = None,
    alpha: float = ALPHA,
) -> dict:
    doc: dict = {"modo": str(modo), "alpha": float(alpha)}
    if ajuste is not None:
        doc["ajuste"] = str(ajuste)
    doc["filas"] = filas
    return doc


def escribir_json(path: str | Path, doc: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def guardar_campana(
    carpeta: str | Path,
    filas_v0: list[dict],
    filas_v241: list[dict],
    contextos: dict[str, ContextoVentana],
    *,
    filas_x5_v0: list[dict] | None = None,
    filas_x5_v241: list[dict] | None = None,
    ajuste: str | None = None,
    alpha: float = ALPHA,
) -> dict[str, list[Path]]:
    """Escribe las alternas y los JSON de coeficientes de una campana."""
    carpeta = Path(carpeta)
    escritos: dict[str, list[Path]] = {}
    escritos["v0"] = _guardar_alternas(carpeta, "v0", filas_v0, contextos, False)
    escritos["v241"] = _guardar_alternas(carpeta, "v241", filas_v241, contextos, False)
    if filas_x5_v0 is not None:
        escritos["x5v0"] = _guardar_alternas(
            carpeta, "v0", filas_x5_v0, contextos, True
        )
    if filas_x5_v241 is not None:
        escritos["x5v241"] = _guardar_alternas(
            carpeta, "v241", filas_x5_v241, contextos, True
        )

    zona = carpeta / "zona"
    filas_v0_json = [*filas_v0, *(filas_x5_v0 or [])]
    filas_v241_json = [*filas_v241, *(filas_x5_v241 or [])]
    escritos["json_v0"] = [
        escribir_json(
            zona / "calibracion_v0.json",
            doc_calibracion("v0", filas_v0_json, ajuste=ajuste, alpha=alpha),
        )
    ]
    escritos["json_v241"] = [
        escribir_json(
            zona / "calibracion_v241.json",
            doc_calibracion("v241", filas_v241_json, ajuste=ajuste, alpha=alpha),
        )
    ]
    return escritos
