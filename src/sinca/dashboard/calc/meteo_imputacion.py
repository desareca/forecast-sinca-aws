"""Calidad de la imputación de meteo en huecos artificiales (design 13, D41).

Puro, sin streamlit. Arma el `ancho` de las 12 series `Estacion|variable` desde
el frame de SINCA, lo devuelve a la forma de `sinca` con lo imputado, borra
huecos artificiales sobre corridas observadas y mide el error de cada método
de `imputar_meteo` contra la interpolación lineal de referencia.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...features.imputacion import IMPUTABLES, SERIE_SEP, imputar_meteo
from ...ingest.config import STATIONS
from ...train import data

# Tres estaciones de SINCA y las cuatro variables que imputa el módulo.
ESTACIONES: tuple[str, ...] = tuple(STATIONS)
VARIABLES: tuple[str, ...] = IMPUTABLES

# Tramos de largo de los huecos artificiales (horas, inclusive).
LARGOS: dict[str, tuple[int, int]] = {
    "5-12": (5, 12),
    "13-24": (13, 24),
    "25-48": (25, 48),
    "49-168": (49, 168),
    "169-720": (169, 720),
}
TRAMOS: tuple[str, ...] = tuple(LARGOS)

# Huecos de una misma serie, separados al menos 8 días.
SEPARACION_HORAS = 8 * 24
# Tope de horas observadas que se pueden borrar en una serie.
TOPE_FRACCION = 0.10

HUECO_COLUMNS: tuple[str, ...] = ("serie", "tramo", "ini", "fin", "horas")


def _variable(serie: str) -> str:
    """`Estacion|variable` -> variable ('' si no hay separador)."""
    return str(serie).rsplit(SERIE_SEP, 1)[1] if SERIE_SEP in str(serie) else ""


def _columna(estacion: str, variable: str) -> str:
    return f"{estacion}{SERIE_SEP}{variable}"


def ancho_meteo(sinca: pd.DataFrame) -> pd.DataFrame:
    """DataFrame horario con las 12 series `Estacion|variable` de SINCA.

    Cada serie sale de `train.data.values_series` (solo lectura) y se reindexa a
    la grilla horaria común; lo que no existe queda en NaN.
    """
    if sinca is None or sinca.empty:
        return pd.DataFrame()
    series: dict[str, pd.Series] = {}
    for estacion in ESTACIONES:
        for variable in VARIABLES:
            if variable not in sinca.columns:
                continue
            series[_columna(estacion, variable)] = data.values_series(
                sinca, estacion, variable
            )
    if not series:
        return pd.DataFrame()
    con_datos = [serie for serie in series.values() if len(serie)]
    if not con_datos:
        return pd.DataFrame(columns=list(series), index=pd.DatetimeIndex([]))
    ini = min(serie.index.min() for serie in con_datos)
    fin = max(serie.index.max() for serie in con_datos)
    index = pd.date_range(ini, fin, freq="h", tz=con_datos[0].index.tz)
    return pd.DataFrame(
        {name: serie.reindex(index) for name, serie in series.items()}, index=index
    )


def sinca_imputado(sinca: pd.DataFrame, imp) -> pd.DataFrame:
    """Frame con la forma de `sinca` y las variables imputadas con `imp.valores`.

    `rain`, `glob` y el resto de columnas quedan igual, y también los valores
    observados (sólo cambian las horas que `imp` llenó). Fila sin hora en la
    grilla de `imp` queda como está.
    """
    if sinca is None:
        return pd.DataFrame()
    out = sinca.copy()
    if (
        out.empty
        or imp is None
        or imp.valores is None
        or imp.valores.empty
    ):
        return out
    timestamps = pd.DatetimeIndex(pd.to_datetime(out["timestamp"]))
    for estacion in ESTACIONES:
        filas = (out["estacion"] == estacion).to_numpy()
        if not filas.any():
            continue
        for variable in VARIABLES:
            col = _columna(estacion, variable)
            if variable not in out.columns or col not in imp.valores.columns:
                continue
            valores = imp.valores[col].reindex(timestamps).to_numpy()
            out.loc[filas, variable] = valores[filas]
    return out


# --- Huecos artificiales (design 13) -----------------------------------------
def _inicio(
    obs: np.ndarray,
    ocupado: np.ndarray,
    bloqueado: np.ndarray,
    largo: int,
    rng: np.random.Generator,
) -> int | None:
    """Inicio aleatorio de una corrida válida de `largo` horas, o `None`.

    La corrida debe estar completamente observada, con la hora previa y la
    posterior observadas, sin ocupar horas ya tomadas por otra serie de la
    ronda y fuera del bloqueo de separación de la propia serie.
    """
    total = len(obs)
    ini, fin = 1, total - largo - 1
    if fin < ini:
        return None
    starts = np.arange(ini, fin + 1)
    cum_obs = np.concatenate(([0], np.cumsum(obs)))
    cum_ocu = np.concatenate(([0], np.cumsum(ocupado)))
    cum_blo = np.concatenate(([0], np.cumsum(bloqueado)))
    lleno = (cum_obs[starts + largo] - cum_obs[starts]) == largo
    bordes = obs[starts - 1] & obs[starts + largo]
    libre = (cum_ocu[starts + largo] - cum_ocu[starts]) == 0
    separado = (cum_blo[starts + largo] - cum_blo[starts]) == 0
    validos = starts[lleno & bordes & libre & separado]
    if len(validos) == 0:
        return None
    return int(rng.choice(validos))


def huecos_artificiales(
    ancho: pd.DataFrame,
    rondas: int = 5,
    por_ronda: int = 3,
    semilla: int = 0,
) -> list[pd.DataFrame]:
    """Huecos sintéticos sobre corridas observadas, uno por ronda.

    Por ronda y por serie de las 4 variables se intenta `por_ronda` huecos en
    cada tramo de largo; quedan a ≥ 8 días entre sí en la misma serie, sin
    solape entre series de la ronda y sin borrar más del 10 % de las horas
    observadas de la serie. Columnas `serie, tramo, ini, fin, horas` con
    posiciones de la grilla de `ancho` (inclusive). Con la misma semilla el
    resultado es el mismo.
    """
    if ancho is None or ancho.empty:
        return []
    series = [col for col in ancho.columns if _variable(col) in IMPUTABLES]
    if not series:
        return []
    rng = np.random.default_rng(semilla)
    total = len(ancho)
    obs = {serie: np.isfinite(ancho[serie].to_numpy(dtype=float)) for serie in series}
    tope = {
        serie: int(np.floor(TOPE_FRACCION * obs[serie].sum())) for serie in series
    }
    tareas = [
        (serie, tramo, k)
        for serie in series
        for tramo in TRAMOS
        for k in range(por_ronda)
    ]
    salida: list[pd.DataFrame] = []
    for _ in range(rondas):
        ocupado = np.zeros(total, dtype=bool)
        bloqueado = {serie: np.zeros(total, dtype=bool) for serie in series}
        usado = {serie: 0 for serie in series}
        rows: list[dict] = []
        for pos in rng.permutation(len(tareas)):
            serie, tramo, _ = tareas[pos]
            lo, hi = LARGOS[tramo]
            largo = int(rng.integers(lo, hi + 1))
            if usado[serie] + largo > tope[serie]:
                continue
            m = _inicio(obs[serie], ocupado, bloqueado[serie], largo, rng)
            if m is None:
                continue
            ocupado[m : m + largo] = True
            desde = max(0, m - SEPARACION_HORAS)
            bloqueado[serie][desde : m + largo + SEPARACION_HORAS] = True
            usado[serie] += largo
            rows.append(
                {
                    "serie": serie,
                    "tramo": tramo,
                    "ini": m,
                    "fin": m + largo - 1,
                    "horas": largo,
                }
            )
        salida.append(pd.DataFrame(rows, columns=list(HUECO_COLUMNS)))
    return salida
