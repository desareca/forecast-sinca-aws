"""Modos del DMD: bandas, modo elegido y energía (design 3-5, D34/D35).

Puro y sin streamlit. Entra `modos.parquet` (una fila por modo y ventana) y
`modos_temporada.parquet`; sale lo que grafican las páginas y la pestaña DMD.

Bandas por ángulo de `lambda` (Im >= 0, D34): período `2*pi/|angulo|`. Diario
22-26 h, semidiario 11-13 h, lento `> 72 h` o `lambda` real positivo; lo demás,
"otras". Un `lambda` real negativo (ángulo `pi`, período 2 h) es "otras". El
número de modo es un orden dentro de la banda, por `|lambda|` descendente.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

DIARIO = "diario"
SEMIDIARIO = "semidiario"
LENTO = "lento"
OTRAS = "otras"
BANDAS: tuple[str, ...] = (DIARIO, SEMIDIARIO, LENTO, OTRAS)

DIARIO_RANGO = (22.0, 26.0)
SEMIDIARIO_RANGO = (11.0, 13.0)
LENTO_MIN = 72.0


# --- Bandas (design 3) --------------------------------------------------------
def periodos(lambda_re, lambda_im) -> np.ndarray:
    """`2*pi/|angulo|`; infinito en un `lambda` real positivo."""
    re = np.asarray(lambda_re, dtype=float)
    im = np.asarray(lambda_im, dtype=float)
    angulo = np.abs(np.arctan2(im, re))
    with np.errstate(divide="ignore"):
        periodo = np.where(angulo == 0.0, np.inf, 2.0 * np.pi / angulo)
    return periodo


def bandas(lambda_re, lambda_im) -> np.ndarray:
    """Banda de cada `lambda`, vectorizado."""
    periodo = periodos(lambda_re, lambda_im)
    out = np.full(periodo.shape, OTRAS, dtype=object)
    out[periodo > LENTO_MIN] = LENTO
    out[(periodo >= DIARIO_RANGO[0]) & (periodo <= DIARIO_RANGO[1])] = DIARIO
    out[(periodo >= SEMIDIARIO_RANGO[0]) & (periodo <= SEMIDIARIO_RANGO[1])] = (
        SEMIDIARIO
    )
    return out


def banda(lambda_re: float, lambda_im: float) -> str:
    """Banda de un solo `lambda`."""
    return str(bandas(np.array([lambda_re]), np.array([lambda_im]))[0])


def con_banda(frame: pd.DataFrame) -> pd.DataFrame:
    """Copia del frame con la banda y la marca de inestabilidad (`|lambda| > 1`)."""
    out = frame.copy()
    out["banda"] = bandas(out["lambda_re"], out["lambda_im"])
    out["inestable"] = out["modulo"] > 1.0
    return out


def de_ventana(frame: pd.DataFrame, ventana: str, replica: int = 0) -> pd.DataFrame:
    """Modos de una ventana y réplica."""
    filtro = (frame["ventana"] == ventana) & (frame["replica"] == replica)
    return frame[filtro].reset_index(drop=True)


def modos_banda(frame: pd.DataFrame, nombre: str) -> pd.DataFrame:
    """Modos de una banda, solo Im >= 0 (el conjugado no se cuenta dos veces)."""
    trabajo = con_banda(frame)
    trabajo = trabajo[(trabajo["banda"] == nombre) & (trabajo["lambda_im"] >= 0)]
    return trabajo.sort_values("modulo", ascending=False, kind="stable").reset_index(
        drop=True
    )


def modo_banda(
    frame: pd.DataFrame, nombre: str, posicion: int = 1
) -> pd.Series | None:
    """El modo `posicion` (1-based) de la banda, o `None` si no hay."""
    trabajo = modos_banda(frame, nombre)
    if posicion < 1 or len(trabajo) < posicion:
        return None
    return trabajo.iloc[posicion - 1]


# --- Bootstrap (design 3) -----------------------------------------------------
@dataclass(frozen=True)
class Intervalo:
    """Banda p5-p95; NaN si no hay réplicas."""

    bajo: float
    alto: float


@dataclass(frozen=True)
class Bootstrap:
    """p5-p95 del modo elegido en las réplicas y cuántas lo traen."""

    modulo: Intervalo
    periodo: Intervalo
    n: int


def _intervalo(valores: list[float]) -> Intervalo:
    if not valores:
        return Intervalo(float("nan"), float("nan"))
    bajo, alto = np.nanpercentile(np.asarray(valores, dtype=float), [5.0, 95.0])
    return Intervalo(float(bajo), float(alto))


def bootstrap(
    frame: pd.DataFrame, nombre: str, posicion: int = 1
) -> Bootstrap:
    """p5-p95 del modo `posicion` de la banda en las réplicas 1..N.

    Se aplica la misma regla a cada réplica; las que no traen ese modo se
    omiten y `n` cuenta las que sí.
    """
    modulos: list[float] = []
    periodos: list[float] = []
    replicas = sorted(int(r) for r in pd.unique(frame["replica"]) if int(r) > 0)
    for replica in replicas:
        fila = modo_banda(frame[frame["replica"] == replica], nombre, posicion)
        if fila is None:
            continue
        modulos.append(float(fila["modulo"]))
        if not pd.isna(fila["periodo_h"]):
            periodos.append(float(fila["periodo_h"]))
    return Bootstrap(_intervalo(modulos), _intervalo(periodos), len(modulos))
