"""Ventanas de validación de Modelos (design 5).

Puro y sin streamlit: recibe la tabla larga de `dashboard/models.py`
(`campana, base, serie, ventana, tramo, metrica, valor, n`).

- `serie_por_ventana`: valor de una serie (o del promedio) en las 36 ventanas
  valid, una columna por campaña.
- `gec_spans`: tramos consecutivos de ventanas dentro de la ventana GEC de
  `sinca.features.build` (1 abril - 15 septiembre).
- `mayor_error`: las `top` ventanas con mayor error por campaña; en los sesgos
  el orden usa el valor absoluto.
"""
from __future__ import annotations

import pandas as pd

from ...features.build import GEC_END, GEC_START
from ...train import aggregate, config, partition

PROMEDIO = aggregate.CAMPANA_SERIES
SERIES: tuple[str, ...] = (*config.ALL_SERIES, PROMEDIO)
WINDOWS: tuple[str, ...] = tuple(partition.windows())
SESGOS: tuple[str, ...] = ("sesgo", "sesgo_picos")
ERROR_COLUMNS: tuple[str, ...] = ("campana", "ventana", "valor")


def serie_por_ventana(
    tabla: pd.DataFrame, metrica: str, serie: str = PROMEDIO
) -> pd.DataFrame:
    """Valor de `serie` y `metrica` en las 36 ventanas valid, por campaña."""
    work = tabla[
        (tabla["serie"] == serie)
        & (tabla["metrica"] == metrica)
        & (tabla["tramo"] == "valid")
        & (tabla["ventana"].isin(WINDOWS))
    ]
    campanas = [str(name) for name in pd.unique(work["campana"])]
    if work.empty:
        return pd.DataFrame(index=pd.Index(WINDOWS, name="ventana"))
    wide = work.pivot_table(
        index="ventana", columns="campana", values="valor", aggfunc="first"
    )
    return wide.reindex(WINDOWS)[campanas]


def en_gec(ventana: str) -> bool:
    """La ventana cae en los meses de la ventana GEC (abril a septiembre)."""
    month = int(str(ventana).split("-")[1])
    return GEC_START[0] <= month <= GEC_END[0]


def gec_spans(ventanas=None) -> list[tuple[str, str]]:
    """Tramos consecutivos de ventanas dentro de GEC, como `(primera, última)`."""
    names = list(WINDOWS if ventanas is None else ventanas)
    spans: list[tuple[str, str]] = []
    ini: str | None = None
    prev = ""
    for name in names:
        if en_gec(name):
            if ini is None:
                ini = str(name)
            prev = str(name)
        elif ini is not None:
            spans.append((ini, prev))
            ini = None
    if ini is not None:
        spans.append((ini, prev))
    return spans


def mayor_error(
    tabla: pd.DataFrame,
    metrica: str,
    serie: str = PROMEDIO,
    top: int = 5,
) -> pd.DataFrame:
    """Las `top` ventanas de mayor error por campaña, de mayor a menor."""
    wide = serie_por_ventana(tabla, metrica, serie)
    rows: list[dict] = []
    for campana in wide.columns:
        valores = wide[campana].dropna()
        if valores.empty:
            continue
        ranking = valores.abs() if metrica in SESGOS else valores
        for ventana in ranking.sort_values(ascending=False).head(top).index:
            rows.append(
                {
                    "campana": str(campana),
                    "ventana": str(ventana),
                    "valor": float(wide.loc[ventana, campana]),
                }
            )
    return pd.DataFrame(rows, columns=list(ERROR_COLUMNS))
