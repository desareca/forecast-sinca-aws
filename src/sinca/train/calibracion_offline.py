"""Calibracion offline sin reentrenar (D67, design 2-4).

Nucleo puro (numpy y pandas, sin `torch`): ajusta y aplica V0 y V2+V4+V1
por (ventana, serie) con `calibracion.py`, y lee las filas de bloques de
`hp_predicciones.parquet`.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from . import calibracion, config, gec

ALPHA = calibracion.ALPHA
SERIES: tuple[str, ...] = config.ALL_SERIES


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
