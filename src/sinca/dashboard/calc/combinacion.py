"""Combinación por época (design 6).

Puro y sin streamlit: recibe las predicciones de la campaña **A** (pensada
para GEC) y de la **B** (fuera de GEC), arma la combinada sobre las horas
comunes de ambas (`compare.common_keys`, `check_target`) y, con
`gec.zone_mask`, toma `y_pred` de A en las filas GEC (1 abr–15 sep por hora
local) y de B en las demás.

Devuelve las métricas de la combinada, de A sola y de B sola **sobre esas
mismas horas**, con `compare.campaign_rows` (por serie) y `gec.campaign_rows`
(por zona y tramo). No se guarda nada.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd

from ...train import compare, config, gec

COMBINADA = "combinada"
ETIQUETAS: tuple[str, ...] = (COMBINADA, "A", "B")


class Resultado(NamedTuple):
    """Tablas de la combinación y de A y B solas sobre las horas comunes."""

    tabla: pd.DataFrame
    gec: pd.DataFrame
    comunes: int = 0
    error: str | None = None


def _pollutants(frame: pd.DataFrame) -> dict[str, str]:
    """Contaminante por serie, del mapa del job (`config.SERIES`)."""
    series = set(frame["serie"]) if "serie" in frame else set()
    return {
        serie: config.SERIES[serie][1]
        for serie in config.ALL_SERIES
        if serie in series
    }


def _campaign(nombre: str, frame: pd.DataFrame) -> compare.Campaign:
    return compare.Campaign(
        campana=nombre,
        predictions=frame[list(compare.KEYS) + list(compare.VALUE_COLUMNS)].reset_index(
            drop=True
        ),
        pollutants=_pollutants(frame),
        metricas=None,
    )


def combinar(
    predicciones_a: pd.DataFrame, predicciones_b: pd.DataFrame
) -> tuple[dict[str, pd.DataFrame], int]:
    """Combinada, A y B sobre sus horas comunes; `y_pred` de A en GEC."""
    a = _campaign("A", predicciones_a)
    b = _campaign("B", predicciones_b)
    keys = compare.common_keys([a, b])
    compare.check_target([a, b], keys)

    comunes_a = compare.common_predictions(a, keys)
    comunes_b = compare.common_predictions(b, keys)
    izquierda = comunes_a.set_index(list(compare.KEYS))
    derecha = comunes_b.set_index(list(compare.KEYS)).loc[izquierda.index]
    mascara = gec.zone_mask(izquierda.index.get_level_values("timestamp"))

    combinada = izquierda.copy()
    combinada["y_pred"] = np.where(
        mascara,
        izquierda["y_pred"].to_numpy(dtype=float),
        derecha["y_pred"].to_numpy(dtype=float),
    )
    frames = {
        COMBINADA: combinada.reset_index(),
        "A": comunes_a,
        "B": comunes_b,
    }
    return frames, int(len(keys))


def tabla(
    predicciones_a: pd.DataFrame, predicciones_b: pd.DataFrame
) -> Resultado:
    """Métricas por serie y por zona de la combinada, A y B."""
    try:
        frames, comunes = combinar(predicciones_a, predicciones_b)
    except compare.CompareError as exc:
        return Resultado(pd.DataFrame(columns=list(compare.COLUMNS)), pd.DataFrame(columns=list(gec.COLUMNS)), error=str(exc))

    filas: list[dict] = []
    filas_gec: list[dict] = []
    for etiqueta in ETIQUETAS:
        frame = frames[etiqueta]
        pollutants = _pollutants(frame)
        filas.extend(
            compare.campaign_rows(
                etiqueta, compare.COMUNES, frame, pollutants
            )
        )
        filas_gec.extend(gec.campaign_rows(etiqueta, frame, pollutants))
    return Resultado(
        tabla=pd.DataFrame(filas, columns=list(compare.COLUMNS)),
        gec=pd.DataFrame(filas_gec, columns=list(gec.COLUMNS)),
        comunes=comunes,
    )
