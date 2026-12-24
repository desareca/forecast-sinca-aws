"""Modos de AE a partir de `zona/operadores.npz` (design 4 y 6).

Los autovalores de la matriz `A` de cada ventana y semilla se pasan al formato
de `hp_modos` (`ventana`, `semilla`, `r`, `theta`) y por `hp_modos.preparar`,
que agrega banda, período y vida media con las mismas reglas.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from . import hp_modos

_COLS: tuple[str, ...] = ("ventana", "semilla", "r", "theta")
_PATRON = re.compile(r"^(?P<ventana>.+)_s(?P<semilla>\d+)_A$")


def autovalores(datos: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Autovalores de cada `A` (`<ventana>_s<semilla>_A`) en formato largo."""
    filas: list[dict] = []
    for clave, matriz in datos.items():
        match = _PATRON.match(str(clave))
        if match is None:
            continue
        valores = np.linalg.eigvals(np.asarray(matriz, dtype=float))
        for valor in np.atleast_1d(valores):
            filas.append(
                {
                    "ventana": match.group("ventana"),
                    "semilla": int(match.group("semilla")),
                    "r": float(abs(valor)),
                    "theta": float(np.angle(valor)),
                }
            )
    return pd.DataFrame(filas, columns=list(_COLS))


def preparar(datos: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """Modos de AE con `banda`, `periodo_h` y `vida_media_h` vía `hp_modos`."""
    return hp_modos.preparar(autovalores(datos))


def leer(path: str | Path) -> pd.DataFrame:
    """Modos de AE desde un `operadores.npz`."""
    with np.load(path) as data:
        datos = {clave: data[clave] for clave in data.files}
    return preparar(datos)
