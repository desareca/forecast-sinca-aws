"""Series observadas y calibradas de la sección Calibración (design 5).

Puro y sin streamlit: combina las predicciones de las tres versiones del modelo
(sin calibrar, V0 y V2+V4+V1), por ventana y serie. Los timestamps que falten
en una versión quedan como `NaN` (outer join).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ...train import compare, config, descartes, gec, metrics, partition
from . import calibracion as calc_calibracion
from . import visibles

CLAVES: tuple[str, ...] = ("ventana", "tramo", "serie", "timestamp")
COLUMNAS_PARQUET: tuple[str, ...] = (
    "ventana",
    "tramo",
    "timestamp",
    "y_true",
    "y_pred",
)
COLUMNA_VERSION: dict[str, str] = {
    visibles.SIN_CALIBRAR: "y_sin_calibrar",
    visibles.V0: "y_v0",
    visibles.V241: "y_v241",
}
COLUMNAS: tuple[str, ...] = (
    "ventana",
    "tramo",
    "serie",
    "timestamp",
    "y_true",
    "y_sin_calibrar",
    "y_v0",
    "y_v241",
)
COLUMNAS_SERIE: tuple[str, ...] = (
    "timestamp",
    "y_true",
    "y_sin_calibrar",
    "y_v0",
    "y_v241",
)


@dataclass(frozen=True)
class SerieModelo:
    """Series combinadas de un modelo y sus tres versiones."""

    id: str
    nombre: str
    campanas: dict[str, str | None]
    datos: pd.DataFrame


def _prep(frame: pd.DataFrame | None, columna: str) -> pd.DataFrame | None:
    if frame is None or frame.empty:
        return None
    out = frame[list(CLAVES) + ["y_true", "y_pred"]].copy()
    out["ventana"] = out["ventana"].astype(str)
    out["tramo"] = out["tramo"].astype(str)
    out["serie"] = out["serie"].astype(str)
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    return out.rename(
        columns={"y_true": f"y_true_{columna}", "y_pred": columna}
    )


def combinar(por_version: dict[str, pd.DataFrame | None]) -> pd.DataFrame:
    """Outer join de las versiones por `(ventana, tramo, serie, timestamp)`."""
    partes: list[pd.DataFrame] = []
    for version, columna in COLUMNA_VERSION.items():
        preparado = _prep(por_version.get(version), columna)
        if preparado is not None:
            partes.append(preparado)
    if not partes:
        return pd.DataFrame(columns=list(COLUMNAS))
    unido = partes[0]
    for derecha in partes[1:]:
        unido = unido.merge(derecha, on=list(CLAVES), how="outer")
    verdaderos = [f"y_true_{columna}" for columna in COLUMNA_VERSION.values()]
    presentes = [col for col in verdaderos if col in unido.columns]
    y_true = unido[presentes[0]]
    for columna in presentes[1:]:
        y_true = y_true.combine_first(unido[columna])
    unido["y_true"] = y_true
    for columna in COLUMNA_VERSION.values():
        if columna not in unido.columns:
            unido[columna] = np.nan
    return (
        unido[list(COLUMNAS)]
        .sort_values(["ventana", "tramo", "serie", "timestamp"])
        .reset_index(drop=True)
    )


def ventanas() -> list[str]:
    """Las 37 ventanas posibles: las 36 de valid y el test."""
    return [*partition.windows(), partition.TEST_WINDOW]


def _archivo(sufijo: str) -> str:
    return compare.ALTERNAS[sufijo] if sufijo else "predictions.parquet"


def _leer_version(
    folder: Path, archivo: str, serie: str, ventana: str, tramo: str
) -> pd.DataFrame | None:
    """Parquet de una versión, filtrado por ventana y tramo en pyarrow."""
    path = folder / serie / archivo
    if not path.is_file():
        return None
    try:
        frame = pq.read_table(
            path,
            columns=list(COLUMNAS_PARQUET),
            filters=[
                ("ventana", "==", str(ventana)),
                ("tramo", "==", str(tramo)),
            ],
        ).to_pandas()
    except Exception:  # versión ilegible: se muestra como faltante
        return None
    frame["serie"] = serie
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame if not frame.empty else None


def cargar_serie(
    directory: str | Path, modelo_id: str, ventana: str, serie: str
) -> SerieModelo:
    """Predicciones de una serie y un tramo (las tres versiones)."""
    modelo = visibles.buscar(directory, modelo_id)
    if modelo is None:
        raise KeyError(f"modelo de calibración desconocido: {modelo_id!r}")
    campanas = calc_calibracion.claves_version(modelo)
    folder = Path(modelo.carpeta)
    tramo = tramo_de(ventana)
    try:
        desc = descartes.load(folder)
    except (OSError, ValueError):
        desc = descartes.empty()
    descartadas = descartes.runs_descartados(desc)
    por_version: dict[str, pd.DataFrame | None] = {}
    for version in visibles.CALIBRACIONES:
        if serie in descartadas or (
            not modelo.con_selector and version != visibles.SIN_CALIBRAR
        ):
            por_version[version] = None
            continue
        sufijo = (
            visibles.sufijo(modelo, version)
            if modelo.con_selector
            else visibles.sufijo(modelo, visibles.SIN_CALIBRAR)
        )
        por_version[version] = _leer_version(
            folder, _archivo(sufijo), serie, ventana, tramo
        )
    return SerieModelo(
        id=modelo.id,
        nombre=modelo.id,
        campanas={
            version: campanas.get(version) for version in visibles.CALIBRACIONES
        },
        datos=combinar(por_version),
    )


def tramo_de(ventana: str) -> str:
    """`test` para la ventana test; `valid` para el resto."""
    return "test" if str(ventana) == partition.TEST_WINDOW else "valid"


def recortar(datos: pd.DataFrame, ventana: str, serie: str) -> pd.DataFrame:
    """Serie de una ventana (valid o test): observado y las tres versiones."""
    if datos is None or datos.empty:
        return pd.DataFrame(columns=list(COLUMNAS_SERIE))
    mask = (
        (datos["ventana"].astype(str) == str(ventana))
        & (datos["tramo"].astype(str) == tramo_de(ventana))
        & (datos["serie"].astype(str) == str(serie))
    )
    out = datos[mask].sort_values("timestamp")
    return out[list(COLUMNAS_SERIE)].reset_index(drop=True)


def umbral(serie: str) -> float:
    """Umbral del contaminante (concentración del ancla ICAP 100)."""
    return float(metrics.icap_threshold(config.SERIES[str(serie)][1]))


def mascara_gec(timestamps) -> np.ndarray:
    """Máscara GEC sobre los timestamps (hora local)."""
    return gec.zone_mask(timestamps)


def franjas_gec(timestamps) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Franjas contiguas en GEC como `(inicio, fin)` con los timestamps dados."""
    idx = pd.DatetimeIndex(pd.to_datetime(pd.Series(timestamps)).dropna())
    if len(idx) == 0:
        return []
    ordenado = idx.sort_values()
    mask = gec.zone_mask(ordenado)
    franjas: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    inicio = None
    previo = None
    for stamp, en_gec in zip(ordenado, mask):
        if bool(en_gec):
            if inicio is None:
                inicio = stamp
            previo = stamp
        elif inicio is not None:
            franjas.append((inicio, previo))
            inicio = None
            previo = None
    if inicio is not None:
        franjas.append((inicio, previo))
    return franjas
