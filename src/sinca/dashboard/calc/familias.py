"""Familias de modos: cadenas de modos entre ventanas (design 10, D37).

"Familia" aquí es una cadena de modos que se mantiene de una ventana a la
siguiente por la forma de `Phi` (no por su posición en el orden de `|lambda|`),
distinta de la familia de modelo de `modos.parquet`.

Puro y sin streamlit: entran `K` y `U` de cada ventana; salen las cadenas y lo
que grafican el mapa y el detalle. La carga y la caché viven en `models.py`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from ...train import config
from ...train import modos as train_modos
from . import modes

PARES_COLUMNS: tuple[str, ...] = ("ventana", "i", "j", "similitud")


# --- Phi normalizado por ventana (design 10) ----------------------------------
@dataclass(frozen=True)
class Ventana:
    """Modos de una ventana con Im >= 0 y cada columna de `Phi` a norma 1."""

    nombre: str
    formas: np.ndarray  # (filas, m) complejo, columnas a norma 1
    lambdas: np.ndarray  # (m,) complejo
    k: np.ndarray  # (m,) el `k` del contrato de `modos.parquet`
    pesos: np.ndarray  # (series, m), suma 1 por modo

    @property
    def modulo(self) -> np.ndarray:
        return np.abs(self.lambdas)

    @property
    def periodo(self) -> np.ndarray:
        return modes.periodos(self.lambdas.real, self.lambdas.imag)


def _normalizar(formas: np.ndarray) -> np.ndarray:
    """Cada columna a norma 1; las nulas quedan en cero."""
    normas = np.linalg.norm(formas, axis=0, keepdims=True)
    return np.divide(formas, normas, out=np.zeros_like(formas), where=normas > 0)


def _lambdas_ordenadas(K: np.ndarray) -> np.ndarray:
    valores, _ = np.linalg.eig(np.asarray(K, dtype=float))
    return valores[train_modos.ordered_indices(valores)]


def preparar(
    nombre: str,
    K: np.ndarray,
    U: np.ndarray,
    series: tuple[str, ...] = config.ALL_SERIES,
) -> Ventana:
    """`Phi = U W` de una ventana, solo Im >= 0, normalizado y con sus pesos."""
    formas = modes.formas_complejas(K, U)
    lambdas = _lambdas_ordenadas(K)
    k = np.arange(len(lambdas))
    mascara = lambdas.imag >= 0
    formas = _normalizar(formas[:, mascara])
    return Ventana(
        nombre=nombre,
        formas=formas,
        lambdas=lambdas[mascara],
        k=k[mascara],
        pesos=train_modos.pesos_serie(formas, len(series)),
    )


# --- Emparejamiento entre ventanas consecutivas (design 10) --------------------
def similitudes(a: Ventana, b: Ventana) -> np.ndarray:
    """`|Phi_a^H · Phi_b|`: similitud de forma de todos contra todos."""
    return np.abs(a.formas.conj().T @ b.formas)


def emparejar(a: Ventana, b: Ventana) -> pd.DataFrame:
    """Pares 1 a 1 que maximizan la similitud total (rectangular si difieren)."""
    matriz = np.atleast_2d(similitudes(a, b))
    if matriz.size == 0:
        return pd.DataFrame(columns=list(PARES_COLUMNS))
    filas, columnas = linear_sum_assignment(-matriz)
    return pd.DataFrame(
        {
            "ventana": b.nombre,
            "i": filas,
            "j": columnas,
            "similitud": matriz[filas, columnas],
        }
    )


def emparejamientos(ventanas: list[Ventana] | tuple[Ventana, ...]) -> pd.DataFrame:
    """Pares de cada ventana con la anterior, en orden; no dependen del umbral."""
    partes = [emparejar(a, b) for a, b in zip(ventanas, ventanas[1:])]
    if not partes:
        return pd.DataFrame(columns=list(PARES_COLUMNS))
    return pd.concat(partes, ignore_index=True)[list(PARES_COLUMNS)]


class Preparado(NamedTuple):
    """Resultado cacheable por campaña: ventanas normalizadas y sus pares."""

    ventanas: tuple[Ventana, ...]
    pares: pd.DataFrame


def cargar(
    datos: dict[str, tuple[np.ndarray, np.ndarray]],
    series: tuple[str, ...] = config.ALL_SERIES,
) -> Preparado:
    """Ventanas en el orden de `datos` (test al final) y sus emparejamientos."""
    ventanas = tuple(
        preparar(nombre, K, U, series) for nombre, (K, U) in datos.items()
    )
    return Preparado(ventanas, emparejamientos(ventanas))
