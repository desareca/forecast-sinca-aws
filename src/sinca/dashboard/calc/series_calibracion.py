"""Series observadas, `@bc` y calibradas de la sección Calibración (P6).

Puro y sin streamlit: combina las predicciones de la alternativa (`@bc`) y de
la campaña calibrada G1 del modelo, por ventana y serie. Los timestamps que
falten en una de las dos quedan como `NaN` (outer join).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ...train import config, gec, metrics, partition
from . import calibracion as calc_calibracion

CLAVES: tuple[str, ...] = ("ventana", "tramo", "serie", "timestamp")
COLUMNAS: tuple[str, ...] = (
    "ventana",
    "tramo",
    "serie",
    "timestamp",
    "y_true",
    "y_bc",
    "y_calibrado",
)
COLUMNAS_SERIE: tuple[str, ...] = (
    "timestamp",
    "y_true",
    "y_bc",
    "y_calibrado",
)


@dataclass(frozen=True)
class SerieModelo:
    """Series combinadas de un modelo y las campañas de sus dos roles."""

    id: str
    nombre: str
    campana_bc: str | None
    campana_calibrada: str | None
    datos: pd.DataFrame


def _prep(frame: pd.DataFrame | None, columna: str) -> pd.DataFrame:
    salida = pd.DataFrame(columns=[*CLAVES, f"y_true_{columna}", columna])
    if frame is None or frame.empty:
        return salida
    out = frame[list(CLAVES) + ["y_true", "y_pred"]].copy()
    out["ventana"] = out["ventana"].astype(str)
    out["tramo"] = out["tramo"].astype(str)
    out["serie"] = out["serie"].astype(str)
    out["timestamp"] = pd.to_datetime(out["timestamp"])
    return out.rename(
        columns={"y_true": f"y_true_{columna}", "y_pred": columna}
    )


def combinar(
    bc: pd.DataFrame | None, calibrada: pd.DataFrame | None
) -> pd.DataFrame:
    """Outer join de `@bc` y calibrada por `(ventana, tramo, serie, timestamp)`."""
    izquierda = _prep(bc, "y_bc")
    derecha = _prep(calibrada, "y_calibrado")
    if izquierda.empty and derecha.empty:
        return pd.DataFrame(columns=list(COLUMNAS))
    if izquierda.empty:
        out = derecha.rename(columns={"y_true_y_calibrado": "y_true"})
        out["y_bc"] = np.nan
        return out[list(COLUMNAS)].reset_index(drop=True)
    if derecha.empty:
        out = izquierda.rename(columns={"y_true_y_bc": "y_true"})
        out["y_calibrado"] = np.nan
        return out[list(COLUMNAS)].reset_index(drop=True)
    unido = izquierda.merge(
        derecha,
        on=list(CLAVES),
        how="outer",
    )
    unido["y_true"] = unido["y_true_y_bc"].combine_first(
        unido["y_true_y_calibrado"]
    )
    unido = unido[list(COLUMNAS)]
    return unido.sort_values(["ventana", "tramo", "serie", "timestamp"]).reset_index(
        drop=True
    )


def cargar_modelo(directory: str | Path, modelo_id: str) -> SerieModelo:
    """Predicciones de `@bc` y de la campaña calibrada G1 del modelo."""
    defn = calc_calibracion.definicion(modelo_id)
    roles = calc_calibracion.resolver_roles(directory)[defn.id]
    rol_bc = roles.get("alternativa")
    rol_cal = roles.get("g1_v0")

    def _cargar(nombre: str | None) -> pd.DataFrame | None:
        if nombre is None:
            return None
        try:
            return calc_calibracion.cargar_predicciones(directory, nombre)
        except Exception:  # rol ilegible: se muestra como faltante
            return None

    datos = combinar(_cargar(rol_bc), _cargar(rol_cal))
    return SerieModelo(
        id=defn.id,
        nombre=defn.nombre,
        campana_bc=rol_bc,
        campana_calibrada=rol_cal,
        datos=datos,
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
    """Serie de una ventana (valid o test) con timestamp, observado, @bc y calibrada."""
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
