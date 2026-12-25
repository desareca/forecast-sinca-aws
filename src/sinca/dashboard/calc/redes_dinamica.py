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


# --- Amplitudes y energía (design 3) ------------------------------------------
def codificar(red, x: np.ndarray, lote: int = atribucion.LOTE) -> np.ndarray:
    """`z = red.encode(x)` por lotes, en float64 y sin gradiente."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("se espera una matriz (filas, coordenadas)")
    if len(x) == 0:
        with torch.no_grad():
            prueba = torch.zeros((1, x.shape[1]), dtype=torch.float32)
            salidas = int(red.encode(prueba).shape[1])
        return np.zeros((0, salidas), dtype=float)
    partes: list[np.ndarray] = []
    with torch.no_grad():
        for ini in range(0, len(x), int(lote)):
            xb = torch.as_tensor(x[ini : ini + lote], dtype=torch.float32)
            partes.append(red.encode(xb).to(torch.float64).cpu().numpy())
    return np.concatenate(partes, axis=0)


def amplitudes(
    lambdas: np.ndarray, W: np.ndarray, z0: np.ndarray, horario
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`k`, energía GEC y resto por modo con `Im(λ) ≥ 0` del estado `z0`.

    `b = W⁻¹ z0` (`train.modos.amplitudes`); `|b|²` se reparte en GEC y resto
    por hora local (`train.modos.gec_flags`).
    """
    lambdas = np.asarray(lambdas, dtype=complex)
    amplitudes_ = train_modos.amplitudes(W, z0)
    gec = train_modos.gec_flags(horario)
    dentro, fuera = train_modos.season_energy(amplitudes_, gec)
    mascara = lambdas.imag >= 0
    k = np.arange(len(lambdas))[mascara]
    return k, dentro[mascara], fuera[mascara]


def filas_modos(
    nombre: str,
    lambdas: np.ndarray,
    k: np.ndarray,
    pesos: np.ndarray | None = None,
    series: tuple[str, ...] = config.ALL_SERIES,
) -> pd.DataFrame:
    """Frame interno de modos con `replica = 0` y `k` ordenado, como `modos`."""
    lambdas = np.asarray(lambdas, dtype=complex)
    k = np.asarray(k, dtype=int)
    if len(lambdas) != len(k):
        raise ValueError("lambdas y k deben coincidir")
    datos: dict = {
        "ventana": nombre,
        "replica": 0,
        "k": k,
        "lambda_re": lambdas.real,
        "lambda_im": lambdas.imag,
        "modulo": np.abs(lambdas),
        "periodo_h": train_modos.periodos(lambdas),
    }
    if pesos is not None:
        pesos = np.asarray(pesos, dtype=float)
        if pesos.shape != (len(series), len(lambdas)):
            raise ValueError("pesos no calzan con series y modos")
        for i, serie in enumerate(series):
            datos[f"peso_{serie}"] = pesos[i]
    return pd.DataFrame(datos)


def filas_temporada(
    nombre: str, k: np.ndarray, gec: np.ndarray, resto: np.ndarray
) -> pd.DataFrame:
    """Frame interno de energía por temporada con `replica = 0`."""
    return pd.DataFrame(
        {
            "ventana": nombre,
            "replica": 0,
            "k": np.asarray(k, dtype=int),
            "energia_gec": np.asarray(gec, dtype=float),
            "energia_resto": np.asarray(resto, dtype=float),
        }
    )


def tabla_energia(frame: pd.DataFrame, temporada: pd.DataFrame) -> pd.DataFrame:
    """Energía GEC/resto del modo elegido por (banda, modo) y ventana."""
    filas: list[pd.DataFrame] = []
    for banda in modes.BANDAS:
        for modo in range(1, modes.cuantos_modos(frame, banda) + 1):
            tabla = modes.energia_modo(frame, temporada, banda, modo)
            filas.append(tabla.assign(banda=banda, modo=modo))
    columnas = ["banda", "modo", *modes.ENERGIA_COLUMNS]
    filas = [tabla for tabla in filas if not tabla.empty]
    if not filas:
        return pd.DataFrame(columns=columnas)
    return pd.concat(filas, ignore_index=True)[columnas]


def energia_reparto(
    frame: pd.DataFrame, temporada: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """`energia.parquet` y `reparto.parquet` con las funciones de `modes`."""
    return (
        tabla_energia(frame, temporada),
        modes.reparto_ventanas(frame, temporada),
    )
