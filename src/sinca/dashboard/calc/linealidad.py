"""Linealidad de Koopman HP: ρ(k) y brecha train/test (design P8).

Puro y sin streamlit. Lee `zona/hp_linealidad.parquet` y `zona/hp_corte.parquet`
del run `zona` (livianos, escritos por el job).

ρ(k) = √(Σ `num_lin` / Σ `quieto`) sobre las filas de los filtros elegidos,
sumando ventanas. `den_lin` se muestra como referencia contra 0 y no decide.
La brecha es `gap = rmse_eval / rmse_train` por ventana, tramo y corte (con
semilla o combo si hay más de uno).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...train import partition

TRAMOS: tuple[str, ...] = ("valid", "test")
ZONAS: tuple[str, ...] = ("gec", "fuera")
VARIANTES: tuple[str, ...] = ("aprendida", "ridge")
COLUMNAS_RHO: tuple[str, ...] = (
    "k",
    "variante",
    "rho",
    "den_lin",
    "num_lin",
    "quieto",
    "n",
)
COLUMNAS_BRECHA: tuple[str, ...] = (
    "ventana",
    "tramo",
    "corte",
    "rmse_train",
    "rmse_eval",
    "gap",
)
NOTA_PRE = "`pre` no se guarda en `hp_linealidad.parquet`: no se grafica."


def _orden_ventanas(presentes) -> list[str]:
    presentes = {str(valor) for valor in presentes}
    orden = [*partition.windows(), partition.TEST_WINDOW]
    base = [nombre for nombre in orden if nombre in presentes]
    extras = sorted(presentes - set(orden))
    return [*base, *extras]


def opciones_tramo(frame: pd.DataFrame) -> list[str]:
    if frame is None or frame.empty or "tramo" not in frame.columns:
        return []
    presentes = {str(valor) for valor in frame["tramo"].dropna()}
    orden = [valor for valor in TRAMOS if valor in presentes]
    return orden or sorted(presentes)


def opciones_zona(frame: pd.DataFrame) -> list[str]:
    if frame is None or frame.empty or "zona" not in frame.columns:
        return []
    presentes = {str(valor) for valor in frame["zona"].dropna()}
    orden = [valor for valor in ZONAS if valor in presentes]
    return orden or sorted(presentes)


def opciones_variante(frame: pd.DataFrame) -> list[str]:
    if frame is None or frame.empty or "variante" not in frame.columns:
        return []
    presentes = {str(valor) for valor in frame["variante"].dropna()}
    orden = [valor for valor in VARIANTES if valor in presentes]
    extras = sorted(presentes - set(orden))
    return [*orden, *extras]


def tiene_pre(frame: pd.DataFrame) -> bool:
    """`pre` está en las variantes del archivo."""
    return "pre" in opciones_variante(frame)


def opciones_semilla(frame: pd.DataFrame) -> list[int]:
    if frame is None or frame.empty or "semilla" not in frame.columns:
        return []
    return sorted(int(valor) for valor in pd.unique(frame["semilla"].dropna()))


def opciones_corte(frame: pd.DataFrame) -> list[int]:
    if frame is None or frame.empty or "corte" not in frame.columns:
        return []
    return sorted(int(valor) for valor in pd.unique(frame["corte"].dropna()))


def filtrar(
    frame: pd.DataFrame,
    *,
    tramo: str | None = None,
    zona: str | None = None,
    variantes=None,
    semilla: int | None = None,
    corte: int | None = None,
) -> pd.DataFrame:
    """Copia filtrada por los selectores; `None` no filtra."""
    out = frame
    if out is None or out.empty:
        return out
    if tramo is not None and "tramo" in out.columns:
        out = out[out["tramo"].astype(str) == str(tramo)]
    if zona is not None and "zona" in out.columns:
        out = out[out["zona"].astype(str) == str(zona)]
    if variantes is not None and "variante" in out.columns:
        if isinstance(variantes, str):
            lista = [variantes]
        else:
            lista = [str(valor) for valor in variantes]
        out = out[out["variante"].astype(str).isin(set(lista))]
    if semilla is not None and "semilla" in out.columns:
        out = out[pd.to_numeric(out["semilla"], errors="coerce") == int(semilla)]
    if corte is not None and "corte" in out.columns:
        out = out[pd.to_numeric(out["corte"], errors="coerce") == int(corte)]
    return out.reset_index(drop=True)


def rho(
    frame: pd.DataFrame,
    *,
    tramo: str,
    zona: str,
    variantes=None,
    semilla: int | None = None,
    corte: int | None = None,
) -> pd.DataFrame:
    """ρ(k) por variante sumando ventanas (`sqrt(Σ num_lin / Σ quieto)`)."""
    columnas = list(COLUMNAS_RHO)
    if frame is None or frame.empty or "k" not in frame.columns:
        return pd.DataFrame(columns=columnas)
    sel = filtrar(
        frame,
        tramo=tramo,
        zona=zona,
        variantes=variantes,
        semilla=semilla,
        corte=corte,
    )
    if sel.empty:
        return pd.DataFrame(columns=columnas)
    for columna in ("k", "num_lin", "den_lin", "quieto", "n"):
        if columna in sel.columns:
            sel[columna] = pd.to_numeric(sel[columna], errors="coerce")
    agrupado = sel.groupby(["variante", "k"], as_index=False, sort=False)[
        ["num_lin", "den_lin", "quieto", "n"]
    ].sum(min_count=1)
    num = agrupado["num_lin"].to_numpy(dtype=float)
    quieto = agrupado["quieto"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        valores = np.where(
            np.isfinite(num) & np.isfinite(quieto) & (quieto > 0),
            np.sqrt(np.maximum(num, 0.0) / quieto),
            np.nan,
        )
    agrupado["rho"] = valores
    agrupado["k"] = agrupado["k"].astype(int)
    agrupado["variante"] = agrupado["variante"].astype(str)
    orden = {
        variante: indice
        for indice, variante in enumerate(opciones_variante(sel))
    }
    agrupado["_orden"] = (
        agrupado["variante"].map(orden).fillna(len(orden)).astype(int)
    )
    agrupado = agrupado.sort_values(["_orden", "k"], kind="stable")
    return agrupado.drop(columns="_orden")[columnas].reset_index(drop=True)


def brecha(
    frame: pd.DataFrame,
    *,
    semilla: int | None = None,
    corte: int | None = None,
) -> pd.DataFrame:
    """`gap = rmse_eval / rmse_train` por ventana, tramo y corte.

    Suma semilla o combo como claves si hay más de un valor en la selección.
    """
    columnas = list(COLUMNAS_BRECHA)
    if frame is None or frame.empty:
        return pd.DataFrame(columns=columnas)
    out = frame.copy()
    if semilla is not None and "semilla" in out.columns:
        out = out[
            pd.to_numeric(out["semilla"], errors="coerce") == int(semilla)
        ]
    if corte is not None and "corte" in out.columns:
        out = out[pd.to_numeric(out["corte"], errors="coerce") == int(corte)]
    if out.empty:
        return pd.DataFrame(columns=columnas)
    for columna in ("rmse_train", "rmse_eval"):
        if columna not in out.columns:
            out[columna] = np.nan
        out[columna] = pd.to_numeric(out[columna], errors="coerce")
    train = out["rmse_train"].to_numpy(dtype=float)
    evalua = out["rmse_eval"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["gap"] = np.where(
            np.isfinite(train) & np.isfinite(evalua) & (train > 0),
            evalua / train,
            np.nan,
        )
    claves = [
        columna
        for columna in ("ventana", "tramo", "corte")
        if columna in out.columns
    ]
    extras = [
        columna
        for columna in ("semilla", "combo")
        if columna in out.columns and out[columna].nunique(dropna=True) > 1
    ]
    grupo = [*claves, *extras]
    if not grupo:
        return pd.DataFrame(columns=columnas)
    resumen = (
        out.groupby(grupo, as_index=False, dropna=False, sort=False)[
            ["rmse_train", "rmse_eval", "gap"]
        ]
        .mean()
        .reset_index(drop=True)
    )
    orden = {
        ventana: indice
        for indice, ventana in enumerate(_orden_ventanas(resumen["ventana"]))
    }
    resumen["_orden"] = (
        resumen["ventana"].astype(str).map(orden).fillna(len(orden)).astype(int)
    )
    orden_columnas = ["_orden", "tramo", *extras, "corte"]
    orden_columnas = [col for col in orden_columnas if col in resumen.columns]
    resumen = resumen.sort_values(orden_columnas, kind="stable")
    salida = [*grupo, "rmse_train", "rmse_eval", "gap"]
    return resumen[salida].reset_index(drop=True)
