"""Modos del DMD: contrato de `modos.parquet`, peso por temporada y bootstrap.

Modulo independiente del DMD (design 7): recibe autovalores y modos de
cualquier ajuste, junto con la columna `semilla`, para que AE+DMD lo reutilice.
No importa `dmd.py`.

- `mode_rows`: filas del contrato (una por modo) a partir de los autovalores de
  `K` y los modos proyectados `Phi = U_r W`;
- `season_rows`: energia media de la amplitud `|b_k|^2` en la ventana GEC y en
  el resto, sobre los estados del `train`;
- `bootstrap_indices`: bloques de horas para el bootstrap con reposicion.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..features.build import GEC_END, GEC_START

# Familia de los modos de este change; AE+DMD usara otro valor (spec `modos`).
FAMILIA = "dmd"

# Bloque del bootstrap por bloques: 7 dias de 24 h.
BLOCK_HOURS = 168

MODE_COLUMNS: tuple[str, ...] = (
    "ventana",
    "familia",
    "semilla",
    "replica",
    "k",
    "lambda_re",
    "lambda_im",
    "modulo",
    "periodo_h",
    "vida_media_h",
)

SEASON_COLUMNS: tuple[str, ...] = (
    "ventana",
    "familia",
    "semilla",
    "replica",
    "k",
    "energia_gec",
    "energia_resto",
)


# --- Autovalores y modos (design 7) -------------------------------------------
def ordered_indices(lambdas: np.ndarray) -> np.ndarray:
    """Orden fijo de los modos: modulo descendente y, a igual modulo, angulo."""
    lambdas = np.asarray(lambdas, dtype=complex)
    return np.lexsort((np.angle(lambdas), -np.abs(lambdas)))


def periodos(lambdas: np.ndarray) -> np.ndarray:
    """`periodo_h = 2*pi/|arg lambda|`; nulo si el autovalor es real positivo."""
    angulo = np.abs(np.angle(np.asarray(lambdas, dtype=complex)))
    out = np.full(len(angulo), np.nan)
    definido = angulo > 0
    out[definido] = 2.0 * np.pi / angulo[definido]
    return out


def vidas_medias(lambdas: np.ndarray) -> np.ndarray:
    """`vida_media_h = -ln2/ln|lambda|`; nulo si `arg = 0` o `|lambda| >= 1`."""
    lambdas = np.asarray(lambdas, dtype=complex)
    modulo = np.abs(lambdas)
    angulo = np.abs(np.angle(lambdas))
    out = np.full(len(lambdas), np.nan)
    definido = (angulo > 0) & (modulo < 1.0) & (modulo > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        out[definido] = -np.log(2.0) / np.log(modulo[definido])
    return out


def pesos_serie(modos: np.ndarray, n_series: int) -> np.ndarray:
    """Peso de cada serie en cada modo: `|Phi[s,k]|^2` sobre la suma en `s`.

    Devuelve `(series, modos)`; la columna de un modo suma 1 (o 0 si el modo
    no tiene energia). Usa las `n_series` filas del instante actual.
    """
    potencia = np.abs(np.asarray(modos, dtype=complex))[:n_series, :] ** 2
    total = potencia.sum(axis=0, keepdims=True)
    return np.divide(
        potencia, total, out=np.zeros_like(potencia), where=total > 0
    )


def mode_rows(
    ventana: str,
    lambdas: np.ndarray,
    modos: np.ndarray,
    slugs: tuple[str, ...] | list[str],
    familia: str = FAMILIA,
    semilla: int = 0,
    replica: int = 0,
) -> pd.DataFrame:
    """Filas de `modos.parquet`: una por modo, con peso por serie."""
    lambdas = np.asarray(lambdas, dtype=complex)
    modos = np.asarray(modos, dtype=complex)
    if modos.ndim != 2 or modos.shape[1] != len(lambdas):
        raise ValueError("modos y autovalores deben coincidir en cantidad")
    orden = ordered_indices(lambdas)
    lambdas = lambdas[orden]
    modos = modos[:, orden]
    pesos = pesos_serie(modos, len(slugs))

    data: dict = {
        "ventana": ventana,
        "familia": familia,
        "semilla": int(semilla),
        "replica": int(replica),
        "k": np.arange(len(lambdas)),
        "lambda_re": lambdas.real,
        "lambda_im": lambdas.imag,
        "modulo": np.abs(lambdas),
        "periodo_h": periodos(lambdas),
        "vida_media_h": vidas_medias(lambdas),
    }
    for i, slug in enumerate(slugs):
        data[f"peso_{slug}"] = pesos[i, :]
    return pd.DataFrame(data)


def empty_mode_rows(slugs: tuple[str, ...] | list[str]) -> pd.DataFrame:
    """`modos.parquet` vacio con todas las columnas del contrato."""
    return pd.DataFrame(
        columns=[*MODE_COLUMNS, *(f"peso_{slug}" for slug in slugs)]
    )


# --- Peso por temporada (design 7) --------------------------------------------
def gec_flags(index: pd.DatetimeIndex) -> np.ndarray:
    """Booleano por hora: ventana GEC (1-abr a 15-sep, hora local)."""
    index = pd.DatetimeIndex(index)
    mes_dia = index.month * 100 + index.day
    ini = GEC_START[0] * 100 + GEC_START[1]
    fin = GEC_END[0] * 100 + GEC_END[1]
    return np.asarray((mes_dia >= ini) & (mes_dia <= fin), dtype=bool)


def amplitudes(W: np.ndarray, states: np.ndarray) -> np.ndarray:
    """Amplitud de cada modo por estado: `b = W^-1 x~`, `(n, k)` complejo."""
    estados = np.asarray(states, dtype=float)
    inversa = np.linalg.inv(np.asarray(W))
    return estados @ inversa.T


def season_energy(
    amplitudes_: np.ndarray, gec: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Energia media de `|b_k|^2` en horas GEC y en las demas, por modo."""
    energia = np.abs(np.asarray(amplitudes_, dtype=complex)) ** 2
    gec = np.asarray(gec, dtype=bool)
    if len(energia) != len(gec):
        raise ValueError("se espera una marca GEC por estado")
    modos = energia.shape[1]
    dentro = np.full(modos, np.nan)
    fuera = np.full(modos, np.nan)
    if gec.any():
        dentro = energia[gec].mean(axis=0)
    if (~gec).any():
        fuera = energia[~gec].mean(axis=0)
    return dentro, fuera


def season_rows(
    ventana: str,
    lambdas: np.ndarray,
    amplitudes_: np.ndarray,
    gec: np.ndarray,
    familia: str = FAMILIA,
    semilla: int = 0,
    replica: int = 0,
) -> pd.DataFrame:
    """Filas de `modos_temporada.parquet`, con el `k` del contrato de modos."""
    lambdas = np.asarray(lambdas, dtype=complex)
    orden = ordered_indices(lambdas)
    amp = np.asarray(amplitudes_, dtype=complex)[:, orden]
    dentro, fuera = season_energy(amp, gec)
    return pd.DataFrame(
        {
            "ventana": ventana,
            "familia": familia,
            "semilla": int(semilla),
            "replica": int(replica),
            "k": np.arange(len(orden)),
            "energia_gec": dentro,
            "energia_resto": fuera,
        }
    )


def empty_season_rows() -> pd.DataFrame:
    """`modos_temporada.parquet` vacio con todas sus columnas."""
    return pd.DataFrame(columns=list(SEASON_COLUMNS))


# --- Bootstrap (design 7) ------------------------------------------------------
def bootstrap_indices(
    pos: np.ndarray,
    n_boot: int,
    seed: int,
    block: int = BLOCK_HOURS,
) -> list[np.ndarray]:
    """Indices de los pares de cada replica: bloques de `block` horas.

    `pos` son las horas de cada par; los bloques se arman sobre su rango. Cada
    replica sortea tantos bloques como hay, con reposicion, y devuelve los
    indices de los pares ordenados. Misma semilla, mismas replicas.
    """
    pos = np.asarray(pos)
    if len(pos) == 0 or n_boot <= 0:
        return []
    bloque = (pos - pos.min()) // block
    ids, inversa = np.unique(bloque, return_inverse=True)
    grupos = [np.flatnonzero(inversa == i) for i in range(len(ids))]
    rng = np.random.default_rng(seed)
    replicas: list[np.ndarray] = []
    for _ in range(int(n_boot)):
        elegidos = rng.integers(0, len(ids), size=len(ids))
        replicas.append(np.sort(np.concatenate([grupos[i] for i in elegidos])))
    return replicas
