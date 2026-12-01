"""Cálculos de meteo SINCA para la página Meteo (design 4).

Funciones puras, sin streamlit: huecos de más de 4 h por (estación, variable),
su resumen por serie, estado completo del DMDc por ventana y la máscara de MP.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from ...ingest.config import MET_VARS
from ...train import partition, zona_frame
from . import to_long
from .quality import GAP_COLUMNS, target_gaps

RESUMEN_COLUMNS = ("serie", "n_huecos", "horas_en_huecos", "hueco_max_horas")
VENTANA_COLUMNS = ("ventana", "ini", "fin", "horas", "completas", "pct")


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


# --- Estado completo del DMDc (design 4) -------------------------------------
def con_imputacion(zona: zona_frame.ZonaFrame, imp) -> zona_frame.ZonaFrame:
    """`ZonaFrame` con `meteo` reconstruida desde `imp.valores` (design 14).

    Toma las mismas series de `zona.meteo` desde lo imputado, reindexa a la
    grilla y vuelve a aplicar `interpolate_gaps` (≤ 4 h), como en `build`.
    `values`, `observado` y el resto del frame no cambian; sin datos devuelve
    `zona` tal cual.
    """
    if (
        zona.meteo is None
        or zona.meteo.empty
        or imp is None
        or imp.valores is None
        or imp.valores.empty
    ):
        return zona
    cols = [col for col in zona.meteo.columns if col in imp.valores.columns]
    if not cols:
        return zona
    index = zona.meteo.index
    meteo = pd.DataFrame(
        {
            col: zona_frame.interpolate_gaps(
                imp.valores[col].reindex(index).to_numpy(dtype=float)
            )
            for col in cols
        },
        index=index,
    )
    return replace(zona, meteo=meteo)


def completo_mask(
    meteo: pd.DataFrame | None,
    series,
    retardos: int = 24,
) -> pd.Series:
    """Hora `t` completa si cada serie elegida tiene valor finito en `t-23 … t`."""
    if meteo is None or meteo.empty:
        index = pd.DatetimeIndex([]) if meteo is None else meteo.index
        return pd.Series(False, index=index, dtype=bool)
    cols = [serie for serie in series if serie in meteo.columns]
    if not cols:
        return pd.Series(False, index=meteo.index, dtype=bool)
    mask = None
    for col in cols:
        finito = pd.Series(
            np.isfinite(meteo[col].to_numpy(dtype=float)), index=meteo.index
        )
        ok = finito.rolling(retardos, min_periods=retardos).sum().eq(retardos)
        mask = ok if mask is None else (mask & ok)
    return mask.fillna(False).astype(bool)


def mp_mask(
    values: pd.DataFrame | None,
    observado,
    h: int,
) -> pd.Series:
    """Hora `t` usable para MP: estado finito en `t-h+1 … t` y `t` observada.

    Es la regla estricta de D28 (`dmd.state_mask`) sin armar la matriz de
    estados: `values` son las 6 series interpoladas y `observado` su máscara.
    """
    if values is None or values.empty:
        index = pd.DatetimeIndex([]) if values is None else values.index
        return pd.Series(False, index=index, dtype=bool)
    mask = None
    for col in values.columns:
        finito = pd.Series(
            np.isfinite(values[col].to_numpy(dtype=float)), index=values.index
        )
        ok = finito.rolling(h, min_periods=h).sum().eq(h)
        mask = ok if mask is None else (mask & ok)
    observadas = pd.Series(
        np.asarray(observado, dtype=bool).all(axis=1), index=values.index
    )
    return (mask.fillna(False) & observadas).astype(bool)


def _estado_mask(meteo, series, mp) -> pd.Series:
    """Máscara de hora completa: solo meteo o meteo combinada con MP."""
    mask = completo_mask(meteo, series)
    if mp is None:
        return mask
    values, observado, h = mp
    extra = mp_mask(values, observado, h)
    if len(mask) == 0:
        return extra
    return mask & extra.reindex(mask.index).fillna(False).astype(bool)


def _tramo_rango(
    ventana: str, tramo: str
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Rango (`ini`, `fin` inclusivos) de una ventana según el tramo pedido."""
    rangos = partition.window_ranges(ventana)
    if tramo == "train":
        return rangos["train"]
    if tramo != "eval":
        raise ValueError(f"tramo desconocido: {tramo!r} (usar 'eval' o 'train')")
    return rangos["test"] if ventana == partition.TEST_WINDOW else rangos["valid"]


def _pct(mask: pd.Series, ini: pd.Timestamp, fin: pd.Timestamp):
    """Horas del rango y completas; las horas fuera de la grilla no cuentan."""
    horas = len(pd.date_range(ini, fin, freq="h"))
    completas = int(mask.loc[(mask.index >= ini) & (mask.index <= fin)].sum())
    return horas, completas, (completas / horas if horas else 0.0)


def por_ventana(
    meteo: pd.DataFrame | None,
    series,
    tramo: str = "eval",
    mp=None,
) -> pd.DataFrame:
    """% de horas con estado completo por ventana (36 valid + test).

    Con `mp = (values, observado, h)` la hora debe cumplir además la máscara
    estricta de MP: es el % de horas con estado del DMDc completo.
    """
    mask = _estado_mask(meteo, series, mp)
    rows: list[dict] = []
    for ventana in [*partition.windows(), partition.TEST_WINDOW]:
        ini, fin = _tramo_rango(ventana, tramo)
        horas, completas, pct = _pct(mask, ini, fin)
        rows.append(
            {
                "ventana": ventana,
                "ini": ini,
                "fin": fin,
                "horas": horas,
                "completas": completas,
                "pct": pct,
            }
        )
    return pd.DataFrame(rows, columns=list(VENTANA_COLUMNS))


def por_serie_ventana(
    meteo: pd.DataFrame | None,
    series,
    tramo: str = "eval",
    mp=None,
) -> pd.DataFrame:
    """Matriz serie × ventana con el % de cada serie sola (misma definición y mp)."""
    ventanas = [*partition.windows(), partition.TEST_WINDOW]
    cols = (
        [serie for serie in series if serie in meteo.columns]
        if meteo is not None
        else []
    )
    if not cols:
        return pd.DataFrame(index=pd.Index([], name="serie"), columns=ventanas)
    filas = {
        serie: por_ventana(meteo, [serie], tramo, mp=mp).set_index("ventana")["pct"]
        for serie in cols
    }
    out = pd.DataFrame(filas).T
    out.index.name = "serie"
    return out[list(ventanas)]
