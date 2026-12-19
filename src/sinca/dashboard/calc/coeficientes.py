"""Coeficientes de calibración `a`, `b` y `c` (design P6).

Puro y sin streamlit: lee `zona/calibracion.json` (V0 y G2) y
`zona/calibracion_v241.json` de los roles resueltos por
`calc/calibracion.py`. G1 se muestra por ventana; G2, por época.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ...train import config, partition
from . import calibracion as calc_calibracion
from . import campaigns as calc_campaigns

FUENTES: tuple[str, ...] = ("v0", "v241", "g2")
ETIQUETAS_FUENTE: dict[str, str] = {
    "v0": "V0",
    "v241": "V2+V4+V1",
    "g2": "G2 · por época",
}
ARCHIVOS: dict[str, str] = {
    "v0": "calibracion.json",
    "v241": "calibracion_v241.json",
    "g2": "calibracion.json",
}
ROLES_FUENTE: dict[str, str] = {
    "v0": "g1_v0",
    "v241": "g1_v241",
    "g2": "g2_calibrado",
}
B_REFERENCIAS: tuple[float, ...] = (1.0, 2.0)
COLUMNAS_BASE: tuple[str, ...] = ("ventana", "serie", "a", "b", "c", "n")
COLUMNAS_OPCIONALES: tuple[str, ...] = ("semilla", "combo", "corte", "epoca")


@dataclass(frozen=True)
class Fuente:
    """Filas de coeficientes de una calibración disponible."""

    clave: str
    etiqueta: str
    por_epoca: bool
    filas: pd.DataFrame


def _numero(valor) -> float:
    try:
        return float(valor)
    except (TypeError, ValueError):
        return float("nan")


def normalizar_filas(doc: dict, fuente: str) -> pd.DataFrame:
    """Transforma `doc["filas"]` en DataFrame con `a`, `b`, `c` y `n`."""
    filas = doc.get("filas") if isinstance(doc, dict) else None
    if not isinstance(filas, list) or not filas:
        columnas = list(COLUMNAS_BASE)
        if fuente == "g2":
            columnas.append("epoca")
        return pd.DataFrame(columns=columnas)
    frame = pd.DataFrame(filas)
    frame["ventana"] = frame["ventana"].astype(str)
    frame["serie"] = frame["serie"].astype(str)
    if "c" not in frame.columns:
        frame["c"] = 0.0
    for columna in ("a", "b", "c"):
        frame[columna] = frame[columna].map(_numero).astype(float)
    if "n" in frame.columns:
        frame["n"] = pd.to_numeric(frame["n"], errors="coerce").fillna(0).astype(int)
    else:
        frame["n"] = 0
    if "semilla" in frame.columns:
        frame["semilla"] = (
            pd.to_numeric(frame["semilla"], errors="coerce").astype("Int64")
        )
    if "combo" in frame.columns:
        frame["combo"] = frame["combo"].astype(str)
    if "corte" in frame.columns:
        frame["corte"] = pd.to_numeric(frame["corte"], errors="coerce").astype("Int64")
    if "epoca" in frame.columns:
        frame["epoca"] = pd.to_numeric(frame["epoca"], errors="coerce").astype("Int64")
    orden = [
        *COLUMNAS_BASE,
        *(col for col in COLUMNAS_OPCIONALES if col in frame.columns),
    ]
    return frame[orden].reset_index(drop=True)


def _leer_json(path: Path) -> dict:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def fuentes_modelo(directory: str | Path, modelo_id: str) -> dict[str, Fuente]:
    """Fuentes disponibles de un modelo, en el orden de `FUENTES`."""
    roles = calc_calibracion.resolver_roles(directory)[calc_calibracion.definicion(modelo_id).id]
    salida: dict[str, Fuente] = {}
    for clave in FUENTES:
        campana = roles.get(ROLES_FUENTE[clave])
        if campana is None:
            continue
        folder = calc_campaigns.carpeta(directory, campana) / calc_campaigns.ZONA_DIR
        path = folder / ARCHIVOS[clave]
        if not path.is_file():
            continue
        doc = _leer_json(path)
        if not doc:
            continue
        filas = normalizar_filas(doc, clave)
        por_epoca = clave == "g2" or str(doc.get("modo") or "") == "epoca"
        salida[clave] = Fuente(
            clave=clave,
            etiqueta=ETIQUETAS_FUENTE.get(clave, clave),
            por_epoca=bool(por_epoca),
            filas=filas,
        )
    return salida


def _orden_ventanas(presentes) -> list[str]:
    presentes = {str(value) for value in presentes}
    orden = [*partition.windows(), partition.TEST_WINDOW]
    base = [nombre for nombre in orden if nombre in presentes]
    extras = sorted(presentes - set(orden))
    return [*base, *extras]


def opciones_ventana(frame: pd.DataFrame) -> list[str]:
    if frame is None or frame.empty or "ventana" not in frame.columns:
        return []
    return _orden_ventanas(frame["ventana"].unique())


def opciones_serie(frame: pd.DataFrame) -> list[str]:
    if frame is None or frame.empty or "serie" not in frame.columns:
        return []
    presentes = {str(value) for value in frame["serie"].unique()}
    orden = [
        serie
        for serie in (*config.ALL_SERIES, *sorted(presentes))
        if serie in presentes
    ]
    return list(dict.fromkeys(orden))


def opciones_semilla(frame: pd.DataFrame) -> list[int]:
    if frame is None or frame.empty or "semilla" not in frame.columns:
        return []
    return sorted(
        int(valor)
        for valor in pd.unique(frame["semilla"].dropna())
    )


def opciones_combo(frame: pd.DataFrame) -> list[str]:
    if frame is None or frame.empty or "combo" not in frame.columns:
        return []
    return sorted(str(valor) for valor in pd.unique(frame["combo"].dropna()))


def opciones_corte(frame: pd.DataFrame) -> list[int]:
    if frame is None or frame.empty or "corte" not in frame.columns:
        return []
    return sorted(int(valor) for valor in pd.unique(frame["corte"].dropna()))


def filtrar(
    frame: pd.DataFrame,
    *,
    ventana: str | None = None,
    serie: str | None = None,
    semilla: object = None,
    combo: str | None = None,
    corte: int | None = None,
    epoca: int | None = None,
) -> pd.DataFrame:
    """Copia filtrada por los selectores; `None` no filtra."""
    out = frame
    if out is None or out.empty:
        return out
    if ventana is not None and "ventana" in out.columns:
        out = out[out["ventana"].astype(str) == str(ventana)]
    if serie is not None and "serie" in out.columns:
        out = out[out["serie"].astype(str) == str(serie)]
    if semilla is not None and "semilla" in out.columns:
        out = out[pd.to_numeric(out["semilla"], errors="coerce") == int(semilla)]
    if combo is not None and "combo" in out.columns:
        out = out[out["combo"].astype(str) == str(combo)]
    if corte is not None and "corte" in out.columns:
        out = out[pd.to_numeric(out["corte"], errors="coerce") == int(corte)]
    if epoca is not None and "epoca" in out.columns:
        out = out[pd.to_numeric(out["epoca"], errors="coerce") == int(epoca)]
    return out.reset_index(drop=True)


def por_ventana(
    frame: pd.DataFrame,
    serie: str,
    *,
    semilla: object = None,
    combo: str | None = None,
    corte: int | None = None,
) -> pd.DataFrame:
    """`a`, `b`, `c` por ventana de una serie (G1)."""
    filtrado = filtrar(
        frame, serie=serie, semilla=semilla, combo=combo, corte=corte
    )
    if filtrado is None or filtrado.empty:
        return pd.DataFrame(columns=["ventana", "a", "b", "c"])
    out = (
        filtrado.groupby("ventana", as_index=False)[["a", "b", "c"]]
        .mean()
        .reset_index(drop=True)
    )
    orden = {nombre: i for i, nombre in enumerate(_orden_ventanas(out["ventana"]))}
    out["_orden"] = out["ventana"].map(orden).fillna(len(orden)).astype(int)
    return out.sort_values("_orden").drop(columns="_orden").reset_index(drop=True)


def por_epoca(
    frame: pd.DataFrame,
    ventana: str,
    serie: str,
    *,
    semilla: object = None,
    combo: str | None = None,
    corte: int | None = None,
) -> pd.DataFrame:
    """`a`, `b`, `c` por época de una serie en una ventana (G2)."""
    if frame is None or frame.empty or "epoca" not in frame.columns:
        return pd.DataFrame(columns=["epoca", "a", "b", "c"])
    filtrado = filtrar(
        frame,
        ventana=ventana,
        serie=serie,
        semilla=semilla,
        combo=combo,
        corte=corte,
    )
    if filtrado is None or filtrado.empty:
        return pd.DataFrame(columns=["epoca", "a", "b", "c"])
    out = (
        filtrado.groupby("epoca", as_index=False)[["a", "b", "c"]]
        .mean()
        .reset_index(drop=True)
    )
    out["epoca"] = pd.to_numeric(out["epoca"], errors="coerce").astype(int)
    return out.sort_values("epoca").reset_index(drop=True)
