"""Cálculos de meteo SINCA para la página Meteo (design 4).

Funciones puras, sin streamlit: huecos de más de 4 h por (estación, variable),
su resumen por serie, estado completo del DMDc por ventana y la máscara de MP.
"""
from __future__ import annotations

import pandas as pd

from ...ingest.config import MET_VARS
from . import to_long
from .quality import GAP_COLUMNS, target_gaps

RESUMEN_COLUMNS = ("serie", "n_huecos", "horas_en_huecos", "hueco_max_horas")


def meteo_variables(sinca: pd.DataFrame) -> list[str]:
    """Variables de meteo de SINCA presentes en el dataframe."""
    return [name for name, _ in MET_VARS.values() if name in sinca.columns]


def huecos_meteo(
    sinca: pd.DataFrame,
    span: tuple[pd.Timestamp, pd.Timestamp],
    min_horas: int = 5,
) -> pd.DataFrame:
    """Huecos de más de 4 h de las series de meteo, dentro de `span`."""
    long = to_long(sinca, meteo_variables(sinca))
    if long.empty:
        return pd.DataFrame(columns=GAP_COLUMNS)
    long = long[long["valor"].notna()]
    if long.empty:
        return pd.DataFrame(columns=GAP_COLUMNS)
    huecos = target_gaps(long, top=None, span=span)
    out = huecos[huecos["horas"] >= min_horas]
    return out.sort_values(["serie", "inicio"]).reset_index(drop=True)


def resumen_huecos(huecos: pd.DataFrame, series) -> pd.DataFrame:
    """Por serie: cantidad, horas en huecos y hueco mayor (ceros si no hay)."""
    series = list(series)
    if huecos is None or huecos.empty:
        return pd.DataFrame(
            {
                "serie": series,
                "n_huecos": 0,
                "horas_en_huecos": 0,
                "hueco_max_horas": 0,
            }
        )[list(RESUMEN_COLUMNS)]
    agg = (
        huecos.groupby("serie")["horas"]
        .agg(["size", "sum", "max"])
        .rename(
            columns={
                "size": "n_huecos",
                "sum": "horas_en_huecos",
                "max": "hueco_max_horas",
            }
        )
    )
    out = pd.DataFrame({"serie": series}).set_index("serie").join(agg)
    out = out.fillna(0).astype(int).reset_index()
    return out[list(RESUMEN_COLUMNS)]
