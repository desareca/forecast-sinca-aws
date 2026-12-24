"""Modos de Koopman HP: `hp_modos.parquet` a `lambda`, bandas y vida media.

Puro y sin streamlit. `hp_modos.parquet` trae `r` y `theta` por autovalor;
aquí se convierten a `lambda = r * e^(i theta)`, período, vida media y banda
(D34), y se ordena el modo por `r` descendente dentro de la banda y la ventana.
Solo se miran los `theta >= 0` (el conjugado no se cuenta dos veces).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import modes

COLS_AGRUPO: tuple[str, ...] = (
    "ventana",
    "semilla",
    "combo",
    "corte",
    "momento",
    "banda",
)

ESTABILIDAD_COLUMNS: tuple[str, ...] = (
    "ventana",
    "modulo",
    "periodo",
    "vida_media",
)


def preparar(frame: pd.DataFrame) -> pd.DataFrame:
    """Copia de `hp_modos` con `lambda`, período, vida media, banda y modo.

    Deja solo `theta >= 0`; `modo` es el orden por `r` descendente (1-based)
    dentro de la banda y la ventana (y semilla, combo, corte y momento si
    están). `vida_media_h` queda vacía con `r >= 1`.
    """
    out = frame.copy()
    out["r"] = pd.to_numeric(out["r"], errors="coerce").astype(float)
    out["theta"] = pd.to_numeric(out["theta"], errors="coerce").astype(float)
    out = out[out["theta"] >= 0].reset_index(drop=True)

    r = out["r"].to_numpy(dtype=float)
    theta = out["theta"].to_numpy(dtype=float)
    out["lambda_re"] = r * np.cos(theta)
    out["lambda_im"] = r * np.sin(theta)
    out["modulo"] = r
    with np.errstate(divide="ignore", invalid="ignore"):
        periodo = np.where(np.abs(theta) == 0.0, np.inf, 2.0 * np.pi / np.abs(theta))
    out["periodo_h"] = periodo
    with np.errstate(divide="ignore", invalid="ignore"):
        vida = np.log(0.5) / np.log(r)
    out["vida_media_h"] = np.where((r > 0.0) & (r < 1.0), vida, np.nan)
    out["banda"] = modes.bandas(out["lambda_re"], out["lambda_im"])
    out["inestable"] = out["modulo"] > 1.0
    out["replica"] = 0

    agrupo = [columna for columna in COLS_AGRUPO if columna in out.columns]
    out = out.sort_values(
        [*agrupo, "r"],
        ascending=[True] * len(agrupo) + [False],
        kind="stable",
    )
    if agrupo:
        out["modo"] = out.groupby(agrupo, sort=False).cumcount() + 1
    else:
        out["modo"] = np.arange(1, len(out) + 1)
    return out.reset_index(drop=True)


def final(frame: pd.DataFrame) -> pd.DataFrame:
    """Corte final (mayor `corte` y su `momento`) y primera semilla."""
    out = frame
    if out is None or out.empty:
        return out
    if "corte" in out.columns:
        cortes = pd.to_numeric(out["corte"], errors="coerce")
        if cortes.notna().any():
            maximo = float(cortes.max())
            out = out[cortes == maximo]
            if "momento" in out.columns:
                valores = out["momento"].astype(str)
                momentos = list(dict.fromkeys(valores))
                preferido = (
                    str(int(maximo)) if maximo.is_integer() else str(maximo)
                )
                if len(momentos) > 1:
                    elegido = (
                        preferido if preferido in momentos else momentos[0]
                    )
                    out = out[valores == elegido]
    if "semilla" in out.columns:
        semillas = pd.to_numeric(out["semilla"], errors="coerce")
        if semillas.notna().any():
            out = out[semillas == semillas.min()]
    return out.reset_index(drop=True)


def estabilidad(
    frame: pd.DataFrame, banda: str, posicion: int = 1
) -> pd.DataFrame:
    """Modo elegido por ventana: |lambda|, período y vida media."""
    nan = float("nan")
    filas: list[dict] = []
    for ventana in modes.ventanas(frame):
        base = frame[frame["ventana"] == ventana]
        fila = modes.modo_banda(base, banda, posicion)
        if fila is None:
            filas.append(
                {
                    "ventana": ventana,
                    "modulo": nan,
                    "periodo": nan,
                    "vida_media": nan,
                }
            )
            continue
        filas.append(
            {
                "ventana": ventana,
                "modulo": float(fila["modulo"]),
                "periodo": float(fila["periodo_h"]),
                "vida_media": float(fila["vida_media_h"]),
            }
        )
    return pd.DataFrame(filas, columns=list(ESTABILIDAD_COLUMNS))
