"""Coeficientes de calibración `a`, `b` y `c` por modelo (design 5).

Puro y sin streamlit: lee `zona/calibracion_v0.json` (V0) y
`zona/calibracion_v241.json` (V2+V4+V1) de cada modelo visible. En Koopman, el
combo queda fijo por entrada: `x5_sigmoide` con `@x5`, `x1_sigmoide` sin él.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ...train import config, partition
from . import campaigns as calc_campaigns
from . import visibles

FUENTES: tuple[str, ...] = ("v0", "v241")
ETIQUETAS_FUENTE: dict[str, str] = {
    "v0": "V0",
    "v241": "V2+V4+V1",
}
ARCHIVOS: dict[str, str] = {
    "v0": "calibracion_v0.json",
    "v241": "calibracion_v241.json",
}
B_REFERENCIAS: tuple[float, ...] = (1.0, 2.0)
COLUMNAS_BASE: tuple[str, ...] = ("ventana", "serie", "a", "b", "c", "n")
COLUMNAS_OPCIONALES: tuple[str, ...] = ("semilla", "combo", "corte")


@dataclass(frozen=True)
class Fuente:
    """Filas de coeficientes de una versión del modelo."""

    clave: str
    etiqueta: str
    filas: pd.DataFrame


def _numero(valor) -> float:
    try:
        return float(valor)
    except (TypeError, ValueError):
        return float("nan")


def combo_fijo(modelo: visibles.Modelo) -> str:
    """Combo que usa la entrada visible (`@x5` o no)."""
    return "x5_sigmoide" if modelo.x5 else "x1_sigmoide"


def normalizar_filas(doc: dict) -> pd.DataFrame:
    """Transforma `doc["filas"]` en DataFrame con `a`, `b`, `c` y `n`."""
    filas = doc.get("filas") if isinstance(doc, dict) else None
    if not isinstance(filas, list) or not filas:
        return pd.DataFrame(columns=list(COLUMNAS_BASE))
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


def _filtrar_combo(frame: pd.DataFrame, modelo: visibles.Modelo) -> pd.DataFrame:
    """Deja solo las filas del combo fijo del modelo, si el archivo los trae."""
    if frame.empty or "combo" not in frame.columns:
        return frame
    fijo = combo_fijo(modelo)
    mascara = frame["combo"].astype(str) == fijo
    if not bool(mascara.any()):
        return frame
    return frame[mascara].reset_index(drop=True)


def fuentes_modelo(directory: str | Path, modelo_id: str) -> dict[str, Fuente]:
    """Fuentes disponibles de un modelo, en el orden de `FUENTES`."""
    modelo = visibles.buscar(directory, modelo_id)
    if modelo is None:
        raise KeyError(f"modelo de calibración desconocido: {modelo_id!r}")
    zona = Path(modelo.carpeta) / calc_campaigns.ZONA_DIR
    salida: dict[str, Fuente] = {}
    for clave in FUENTES:
        path = zona / ARCHIVOS[clave]
        if not path.is_file():
            continue
        doc = _leer_json(path)
        if not doc:
            continue
        filas = _filtrar_combo(normalizar_filas(doc), modelo)
        salida[clave] = Fuente(
            clave=clave,
            etiqueta=ETIQUETAS_FUENTE.get(clave, clave),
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
    return out.reset_index(drop=True)


def por_ventana(
    frame: pd.DataFrame,
    serie: str,
    *,
    ventana: str | None = None,
    semilla: object = None,
    combo: str | None = None,
    corte: int | None = None,
) -> pd.DataFrame:
    """`a`, `b`, `c` por ventana de una serie."""
    filtrado = filtrar(
        frame,
        ventana=ventana,
        serie=serie,
        semilla=semilla,
        combo=combo,
        corte=corte,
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
