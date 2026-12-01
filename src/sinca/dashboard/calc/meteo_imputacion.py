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


# --- Calidad de la imputacion (design 13) ------------------------------------
CALIDAD_COLUMNS: tuple[str, ...] = (
    "variable",
    "metodo",
    "largo",
    "n_huecos",
    "n",
    "cobertura",
    "rmse",
    "mae",
    "sesgo",
    "rmse_interp",
)

# Metodos que se miden por variable (`regla` es la cascada por defecto).
METODOS_EVAL: dict[str, tuple[str, ...]] = {
    "pres": ("vecina",),
    "temp": ("vecina", "perfil", "regla"),
    "wspd": ("vecina", "perfil", "regla"),
    "rhum": ("rocio",),
}

# Metodos forzados en `imputar_meteo` para cada corrida de la evaluacion.
_FORZADOS: dict[str, dict[str, str] | None] = {
    "vecina": {"pres": "vecina", "temp": "vecina", "wspd": "vecina"},
    "perfil": {"temp": "perfil", "wspd": "perfil"},
    "rocio": {"rhum": "rocio"},
    "regla": None,
}


def _vacio() -> dict:
    return {
        "n_huecos": 0,
        "horas": 0,
        "n": 0,
        "sse": 0.0,
        "sae": 0.0,
        "sesgo": 0.0,
        "sse_interp": 0.0,
    }


def _sumar(total: dict, parte: dict) -> None:
    for clave, valor in parte.items():
        total[clave] += valor


def _fila(variable: str, metodo: str, largo: str, acc: dict) -> dict:
    n = int(acc["n"])
    horas = int(acc["horas"])
    return {
        "variable": variable,
        "metodo": metodo,
        "largo": largo,
        "n_huecos": int(acc["n_huecos"]),
        "n": n,
        "cobertura": (n / horas) if horas else 0.0,
        "rmse": float(np.sqrt(acc["sse"] / n)) if n else np.nan,
        "mae": float(acc["sae"] / n) if n else np.nan,
        "sesgo": float(acc["sesgo"] / n) if n else np.nan,
        "rmse_interp": float(np.sqrt(acc["sse_interp"] / n)) if n else np.nan,
    }


def _borrar(ancho: pd.DataFrame, filas: pd.DataFrame) -> pd.DataFrame:
    """Copia de `ancho` con las horas de los huecos en NaN."""
    out = ancho.copy()
    for row in filas.itertuples(index=False):
        if row.serie not in out.columns:
            continue
        col = out.columns.get_loc(row.serie)
        out.iloc[row.ini : row.fin + 1, col] = np.nan
    return out


def _interpolar(ancho: pd.DataFrame, filas: pd.DataFrame) -> pd.DataFrame:
    """Referencia: interpolación lineal entre los bordes de cada hueco."""
    out = ancho.copy()
    total = len(out)
    for row in filas.itertuples(index=False):
        if row.serie not in out.columns or row.ini < 1 or row.fin + 1 >= total:
            continue
        col = out.columns.get_loc(row.serie)
        izq = out.iat[row.ini - 1, col]
        der = out.iat[row.fin + 1, col]
        paso = np.arange(1, row.horas + 1) / (row.horas + 1)
        out.iloc[row.ini : row.fin + 1, col] = izq + (der - izq) * paso
    return out


def evaluar(
    ancho: pd.DataFrame,
    fit: tuple[pd.Timestamp, pd.Timestamp] | None = None,
    rondas: int = 5,
    por_ronda: int = 3,
    semilla: int = 0,
    huecos: list[pd.DataFrame] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Error de la imputación en huecos artificiales y la tabla de ajustes.

    Por ronda borra los huecos, corre `imputar_meteo` con cada método forzado
    (`vecina`, `perfil`, `rocio`) y con la regla por defecto (`regla`), y
    compara con el valor real. `rmse_interp` mide la interpolación lineal entre
    bordes en las mismas horas que imputó el método. La tabla trae una fila por
    variable, método y tramo, más `largo = "todos"` (ponderado por hora). Los
    ajustes son los del `ancho` completo.
    """
    if ancho is None or ancho.empty:
        return pd.DataFrame(columns=list(CALIDAD_COLUMNS)), pd.DataFrame()
    if huecos is None:
        huecos = huecos_artificiales(
            ancho, rondas=rondas, por_ronda=por_ronda, semilla=semilla
        )
    variables = [
        variable
        for variable in METODOS_EVAL
        if any(_variable(col) == variable for col in ancho.columns)
    ]
    columnas = {
        variable: [col for col in ancho.columns if _variable(col) == variable]
        for variable in variables
    }
    real = ancho.to_numpy(dtype=float)
    acumulado: dict[tuple[str, str, str], dict] = {}
    for filas in huecos:
        if filas is None or filas.empty:
            continue
        filas = filas[filas["serie"].isin(ancho.columns)]
        if filas.empty:
            continue
        borrado = _borrar(ancho, filas)
        referencia = _interpolar(ancho, filas).to_numpy(dtype=float)
        mascara = {}
        for tramo in TRAMOS:
            marcado = np.zeros(ancho.shape, dtype=bool)
            for row in filas[filas["tramo"] == tramo].itertuples(index=False):
                marcado[
                    row.ini : row.fin + 1, ancho.columns.get_loc(row.serie)
                ] = True
            mascara[tramo] = marcado
        for metodo, forzados in _FORZADOS.items():
            res = imputar_meteo(borrado, fit=fit, metodos=forzados)
            valores = res.valores.reindex(
                index=ancho.index, columns=ancho.columns
            ).to_numpy(dtype=float)
            for variable in variables:
                if metodo not in METODOS_EVAL[variable]:
                    continue
                pos = [ancho.columns.get_loc(col) for col in columnas[variable]]
                for tramo in TRAMOS:
                    sub = filas[
                        (filas["tramo"] == tramo)
                        & filas["serie"].isin(columnas[variable])
                    ]
                    if sub.empty:
                        continue
                    ok = mascara[tramo][:, pos] & np.isfinite(valores[:, pos])
                    ok &= np.isfinite(real[:, pos])
                    parte = _vacio()
                    parte["n_huecos"] = len(sub)
                    parte["horas"] = int(sub["horas"].sum())
                    n = int(ok.sum())
                    parte["n"] = n
                    if n:
                        error = (valores[:, pos] - real[:, pos])[ok]
                        error_interp = (referencia[:, pos] - real[:, pos])[ok]
                        parte["sse"] = float(np.sum(error**2))
                        parte["sae"] = float(np.sum(np.abs(error)))
                        parte["sesgo"] = float(np.sum(error))
                        parte["sse_interp"] = float(np.sum(error_interp**2))
                    total = acumulado.setdefault(
                        (variable, metodo, tramo), _vacio()
                    )
                    _sumar(total, parte)

    rows: list[dict] = []
    for variable in variables:
        for metodo in METODOS_EVAL[variable]:
            total = _vacio()
            for tramo in TRAMOS:
                parte = acumulado.get((variable, metodo, tramo)) or _vacio()
                rows.append(_fila(variable, metodo, tramo, parte))
                _sumar(total, parte)
            rows.append(_fila(variable, metodo, "todos", total))
    tabla = pd.DataFrame(rows, columns=list(CALIDAD_COLUMNS))
    ajustes = imputar_meteo(ancho, fit=fit).ajustes
    return tabla, ajustes
