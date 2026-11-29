"""SHAP exacto del DMD lineal sobre la ventana `test` (design 7).

El DMD es lineal en el estado: `y_k = media_k + desv_k * (x · A)_k`, con
`A = U (U[:6] · ΣK^n / 24)^T` (432 x 6). Como el estado 0 es la media del
`train`, lo que aporta un grupo `g` a la salida `k` es
`desv_k * (x_g · A_gk)`; sumar los grupos y la media da `y_pred` sin
aproximación.

Grupos: `serie × retardo`, con el retardo en 0-5, 6-23, 24-47 y 48-71 h (con
`h` menor se recortan los grupos que no existen). El estado apila las 6 series
con la hora `t` primero, así que la columna `j` es `lag * 6 + serie`.

Lee `data/validated/` con el `Store` y la normalización de `operadores.npz`;
no escribe nada.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ...ingest.store import Store
from ...train import dmd, partition, zona_frame
from .campaigns import OPERADORES_FILE

# Grupos de retardo (horas), del estado más reciente al más viejo (design 7).
RETARDOS: tuple[tuple[int, int], ...] = ((0, 5), (6, 23), (24, 47), (48, 71))


@dataclass(frozen=True)
class Grupo:
    """Un grupo de aportes: serie de entrada y rango de retardos."""

    serie: str
    ini: int
    fin: int

    @property
    def nombre(self) -> str:
        return f"{self.serie} {self.ini}-{self.fin} h"


@dataclass(frozen=True)
class Shap:
    """Descomposición del test: aportes por grupo, media y `y_pred`."""

    campana: str
    horas: pd.DatetimeIndex
    shap: np.ndarray  # (horas, salidas, grupos)
    media: np.ndarray  # (salidas,)
    desv: np.ndarray  # (salidas,)
    predicho: np.ndarray  # (horas, salidas), `dmd.predict` sobre las mismas filas
    grupos: tuple[Grupo, ...]
    salidas: tuple[str, ...]

    def suma(self) -> np.ndarray:
        """Σ SHAP de los grupos + media; debe igualar `predicho`."""
        return self.shap.sum(axis=2) + self.media


def retardos(h: int) -> tuple[tuple[int, int], ...]:
    """Grupos de retardo que existen con `h` retardos."""
    return tuple((ini, fin) for ini, fin in RETARDOS if ini < int(h))


def grupos(salidas: tuple[str, ...], h: int) -> tuple[Grupo, ...]:
    """Grupos en el orden de la matriz: por retardo y, dentro, por serie."""
    return tuple(
        Grupo(serie=serie, ini=ini, fin=fin)
        for ini, fin in retardos(h)
        for serie in salidas
    )


def matriz_aporte(
    K: np.ndarray, U: np.ndarray, salidas: int, steps: int = dmd.STEPS
) -> np.ndarray:
    """`A = U @ (U[:salidas] · ΣK^n / steps)^T`, de forma (dim, salidas)."""
    K = np.asarray(K, dtype=float)
    U = np.asarray(U, dtype=float)
    P = np.asarray(U[: int(salidas)]) @ dmd.operator_sum(K, steps) / steps
    return U @ P.T


def shap_grupos(
    estados: np.ndarray, aporte: np.ndarray, desv: np.ndarray, h: int
) -> np.ndarray:
    """Aporte de cada grupo a cada salida, `(filas, salidas, grupos)`.

    `estados` va en z-score `(filas, h * series)` y `aporte` es la matriz de
    `matriz_aporte`; el aporte sale en µg/m³ (multiplicado por `desv`).
    """
    estados = np.asarray(estados, dtype=float)
    aporte = np.asarray(aporte, dtype=float)
    desv = np.asarray(desv, dtype=float)
    filas, dim = estados.shape
    series = aporte.shape[1]
    h = int(h)
    if dim != h * series or aporte.shape[0] != h * series:
        raise ValueError("estados y aporte no calzan con h y las series")

    bloques = estados.reshape(filas, h, series)
    matriz = aporte.reshape(h, series, series)
    partes: list[np.ndarray] = []
    for ini, fin in retardos(h):
        for serie in range(series):
            parte = np.einsum(
                "nl,lk->nk", bloques[:, ini : fin + 1, serie], matriz[ini : fin + 1, serie, :]
            )
            partes.append(parte * desv)
    if not partes:
        return np.zeros((filas, series, 0))
    return np.stack(partes, axis=2)


def _posiciones(index: pd.DatetimeIndex, ini_ts, fin_ts) -> tuple[int, int]:
    ini = max(int(index.searchsorted(ini_ts, side="left")), 0)
    fin = min(int(index.searchsorted(fin_ts, side="right")), len(index)) - 1
    return ini, fin


def cargar(store: Store, zona_dir: str | Path, campana: str = "") -> Shap:
    """Lee `validated/` y `operadores.npz` y arma el SHAP del test."""
    zona_dir = Path(zona_dir)
    with np.load(zona_dir / OPERADORES_FILE) as data:
        ventana = partition.TEST_WINDOW
        K = np.asarray(data[f"{ventana}_K"], dtype=float)
        U = np.asarray(data[f"{ventana}_U"], dtype=float)
        media = np.asarray(data[f"{ventana}_media"], dtype=float)
        desv = np.asarray(data[f"{ventana}_desv"], dtype=float)

    frame = zona_frame.load(store)
    series = len(media)
    if frame.values.shape[1] != series:
        raise ValueError("operadores.npz no calza con las series de validated/")
    salidas = frame.slugs
    h = int(U.shape[0] // series)

    valores = frame.values.to_numpy(dtype=float)
    z = (valores - media) / desv
    ini_ts, fin_ts = partition.window_ranges(partition.TEST_WINDOW)["test"]
    ini, fin = _posiciones(frame.index, ini_ts, fin_ts)
    lo = max(ini, h - 1)
    if lo > fin:
        estados = np.empty((0, h * series))
        horas = frame.index[:0]
    else:
        estados = dmd.states_in(z, h, lo, fin)
        mask = dmd.state_mask(
            estados, frame.observado.to_numpy(dtype=bool)[lo : fin + 1]
        )
        horas = frame.index[lo : fin + 1][mask]
        estados = estados[mask]

    aporte = matriz_aporte(K, U, series)
    shap = shap_grupos(estados, aporte, desv, h)
    predicho = (
        dmd.predict(K, U, estados, None, media, desv)
        if len(estados)
        else np.empty((0, series))
    )
    return Shap(
        campana=campana,
        horas=horas,
        shap=shap,
        media=media,
        desv=desv,
        predicho=predicho,
        grupos=grupos(salidas, h),
        salidas=salidas,
    )
