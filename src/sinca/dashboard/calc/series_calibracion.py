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

from ...train import config, gec, metrics, partition
from . import calibracion as calc_calibracion
from . import visibles

CLAVES: tuple[str, ...] = ("ventana", "tramo", "serie", "timestamp")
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


def cargar_modelo(directory: str | Path, modelo_id: str) -> SerieModelo:
    """Predicciones sin calibrar, V0 y V2+V4+V1 del modelo."""
    modelo = visibles.buscar(directory, modelo_id)
    if modelo is None:
        raise KeyError(f"modelo de calibración desconocido: {modelo_id!r}")
    campanas = calc_calibracion.claves_version(modelo)

    def _cargar(nombre: str | None) -> pd.DataFrame | None:
        if nombre is None:
            return None
        try:
            return calc_calibracion.cargar_predicciones(directory, nombre)
        except Exception:  # versión ilegible: se muestra como faltante
            return None

    por_version = {
        version: _cargar(campanas.get(version))
        for version in visibles.CALIBRACIONES
    }
    return SerieModelo(
        id=modelo.id,
        nombre=modelo.id,
        campanas={version: campanas.get(version) for version in visibles.CALIBRACIONES},
        datos=combinar(por_version),
    )


def _orden_ventanas(presentes) -> list[str]:
    presentes = {str(value) for value in presentes}
    validas = [nombre for nombre in partition.windows() if nombre in presentes]
    extras = sorted(presentes - set(partition.windows()) - {partition.TEST_WINDOW})
    salida = [*validas, *extras]
    if partition.TEST_WINDOW in presentes:
        salida.append(partition.TEST_WINDOW)
    return salida


def opciones_ventana(datos: pd.DataFrame) -> list[str]:
    if datos is None or datos.empty or "ventana" not in datos.columns:
        return []
    return _orden_ventanas(datos["ventana"].unique())


def opciones_serie(datos: pd.DataFrame) -> list[str]:
    if datos is None or datos.empty or "serie" not in datos.columns:
        return []
    presentes = {str(value) for value in datos["serie"].unique()}
    orden = [
        serie
        for serie in (*config.ALL_SERIES, *sorted(presentes))
        if serie in presentes
    ]
    return list(dict.fromkeys(orden))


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
