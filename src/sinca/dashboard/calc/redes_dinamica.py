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

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ...ingest.store import Store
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


# --- Cálculo completo (design 3) ----------------------------------------------
def _frame(directory: Path, campana: atribucion.Campana, frames: dict | None):
    """`ZonaFrame` de la campaña, compartido entre modelos con las mismas entradas."""
    clave = ("redes", tuple(campana.entradas))
    frame = None if frames is None else frames.get(clave)
    if frame is None:
        frame = zona_frame.load(
            Store(str(directory)), entradas=list(campana.entradas)
        )
        if frames is not None:
            frames[clave] = frame
    return frame


def _meteo_test(campana: atribucion.Campana) -> pd.DataFrame | None:
    """Meteo guardada del test por el job, si existe y la campaña usa meteo."""
    if "meteo" not in campana.entradas:
        return None
    camino = (
        campana.carpeta / campaigns.ZONA_DIR / campaigns.METEO_TEST_FILE
    )
    if not camino.is_file():
        return None
    return pd.read_parquet(camino)


def _ventana_datos(frame, nombre: str, meteo_test: pd.DataFrame | None):
    if nombre == campaigns.VENTANA_TEST and meteo_test is not None:
        return zona_frame.ventana_data(frame, nombre, meteo=meteo_test)
    return zona_frame.ventana_data(frame, nombre)


def calcular(
    directory: str | Path,
    clave: str,
    frames: dict | None = None,
    ventanas_lista: list[str] | tuple[str, ...] | None = None,
) -> dict[str, object]:
    """Artefactos de dinámica de una clave visible, en el formato DMD.

    Koopman HP escribe `ventanas`, `pares`, `formas`, `energia`, `reparto` y
    `condicion`; AE solo `energia`, `reparto` y `condicion`. Las amplitudes
    salen de los pares de `train` de cada ventana (sin quitar bloques de D65) y
    `z0 = encode(x0)` de la red de la semilla 0.
    """
    directory = Path(directory)
    campana = atribucion.info_campana(directory, clave)
    nombres = ventanas() if ventanas_lista is None else list(ventanas_lista)
    frame = _frame(directory, campana, frames)
    meteo_test = _meteo_test(campana)
    es_koopman = campana.modelo == "koopman_hp"
    ventanas_obj: list[familias.Ventana] = []
    partes_modos: list[pd.DataFrame] = []
    partes_temporada: list[pd.DataFrame] = []
    condicion: dict[str, float] = {}
    for nombre in nombres:
        ventana = _ventana_datos(frame, nombre, meteo_test)
        red = atribucion.cargar_semilla(campana, nombre, semilla=SEMILLA)
        A = red["A"]
        if es_koopman:
            obj, lambdas, W = koopman(A, red["V"], nombre)
            ventanas_obj.append(obj)
            mascara = lambdas.imag >= 0
            partes_modos.append(
                filas_modos(nombre, lambdas[mascara], obj.k, obj.pesos)
            )
        else:
            lambdas, W = eigen_ordenados(A)
            mascara = lambdas.imag >= 0
            k_modos = np.arange(len(lambdas))[mascara]
            partes_modos.append(
                filas_modos(nombre, lambdas[mascara], k_modos)
            )
        pares = dmdc.train_pairs(ventana, campana.h, m=campana.m)
        if len(pares.pos):
            horario = ventana.index[pares.pos - 1]
        else:
            horario = ventana.index[:0]
        z0 = codificar(red["red"], pares.x0)
        k, gec, resto = amplitudes(lambdas, W, z0, horario)
        partes_temporada.append(filas_temporada(nombre, k, gec, resto))
        condicion[nombre] = float(modes.condicion(A))
    frame_modos = pd.concat(partes_modos, ignore_index=True)
    temporada = pd.concat(partes_temporada, ignore_index=True)
    energia, reparto = energia_reparto(frame_modos, temporada)
    salida: dict[str, object] = {
        precalc.ENERGIA_FILE: energia,
        precalc.REPARTO_FILE: reparto,
        precalc.CONDICION_FILE: condicion,
    }
    if es_koopman:
        salida[precalc.VENTANAS_FILE] = familias.tabla_ventanas(ventanas_obj)
        salida[precalc.PARES_FILE] = familias.emparejamientos(ventanas_obj)
        salida[precalc.FORMAS_FILE] = familias.formas_npz(ventanas_obj)
    return salida


def fuentes(directory: str | Path, clave: str) -> dict:
    """Huellas de las redes usadas por la dinámica (semilla 0 por ventana)."""
    directory = Path(directory)
    campana = atribucion.info_campana(directory, clave)
    zona = campana.carpeta / campaigns.ZONA_DIR
    rutas: dict[str, Path] = {}
    for nombre in ventanas():
        archivo = atribucion.archivo_red(campana, nombre, SEMILLA)
        rutas[f"red_{nombre}_{SEMILLA}"] = zona / "redes" / archivo
    rutas["operadores"] = zona / campaigns.OPERADORES_FILE
    return precalc.fuentes(directory, rutas)
