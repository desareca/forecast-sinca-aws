"""Dinámica de las redes `rl-*` en formato DMD (design 3).

Por modelo visible (`<carpeta>` y `<carpeta>@x5`), solo semilla 0 y corte final
(30), por ventana:
- Koopman HP: modos del bloque lineal `A` del estado aumentado
  `z = [V_rᵀx ; enc(x)]`; la forma en las series es `Φ = V_r · W[:64, :]`,
  con `Im(λ) ≥ 0`.
- AE: solo `A` del latente, sin `V_r` ni Φ.

Los artefactos conservan el formato del precálculo DMD y se leen con
`familias` y `modes`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from ...train import config, dmdc, koopman_hp, partition, zona_frame
from ...train import modos as train_modos
from . import atribucion, campaigns, familias, modes, precalc

# Semilla y corte final que se precaculan.
SEMILLA = 0
CORTE = atribucion.CORTE_FINAL
# Series de MP (salidas) y dimensión de `V_r`.
SERIES = atribucion.SALIDAS
D_V = koopman_hp.D_V
# Artefactos de dinámica por familia de modelo.
ARCHIVOS_KOOPMAN: tuple[str, ...] = (
    precalc.VENTANAS_FILE,
    precalc.PARES_FILE,
    precalc.FORMAS_FILE,
    precalc.ENERGIA_FILE,
    precalc.REPARTO_FILE,
    precalc.CONDICION_FILE,
)
ARCHIVOS_AE: tuple[str, ...] = (
    precalc.ENERGIA_FILE,
    precalc.REPARTO_FILE,
    precalc.CONDICION_FILE,
)


def ventanas() -> list[str]:
    """Las 37 ventanas del precálculo: las 36 de valid y `test` al final."""
    return [*partition.windows(), partition.TEST_WINDOW]


def archivos(directory, clave: str) -> tuple[str, ...]:
    """Artefactos de dinámica que corresponden a una clave visible."""
    campana = atribucion.info_campana(directory, clave)
    return ARCHIVOS_KOOPMAN if campana.modelo == "koopman_hp" else ARCHIVOS_AE


def _normalizar(formas: np.ndarray) -> np.ndarray:
    """Cada columna a norma 1; las nulas quedan en cero."""
    normas = np.linalg.norm(formas, axis=0, keepdims=True)
    return np.divide(formas, normas, out=np.zeros_like(formas), where=normas > 0)


# --- Modos de Koopman en formato DMD (design 3) -------------------------------
def eigen_ordenados(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`λ` y `W` (columnas) de `A` en el orden de `train.modos.ordered_indices`."""
    valores, vectores = np.linalg.eig(np.asarray(A, dtype=float))
    orden = train_modos.ordered_indices(valores)
    return valores[orden], vectores[:, orden]


def koopman(
    A: np.ndarray, V: np.ndarray, nombre: str = ""
) -> tuple[familias.Ventana, np.ndarray, np.ndarray]:
    """Ventana de Koopman con `Φ` y pesos; devuelve también `λ` y `W` ordenados.

    `λ, W = eig(A)` en el orden de `train.modos.ordered_indices`; se conservan
    los modos con `Im(λ) ≥ 0` (`k` guarda su posición). `Φ = V_r · W[:64]`,
    cada columna a norma 1, y pesos por serie con `train.modos.pesos_serie`.
    """
    lambdas, vectores = eigen_ordenados(A)
    phi = np.asarray(V, dtype=float) @ vectores[:D_V, :]
    k = np.arange(len(lambdas))
    mascara = lambdas.imag >= 0
    formas = _normalizar(phi[:, mascara])
    ventana = familias.Ventana(
        nombre=nombre,
        lambdas=lambdas[mascara],
        k=k[mascara],
        pesos=train_modos.pesos_serie(formas, SERIES),
        formas=formas,
    )
    return ventana, lambdas, vectores
