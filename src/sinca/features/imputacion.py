"""Imputacion de huecos internos de meteo SINCA (design 10-12, D41).

Modulo compartido (no importa `train/` ni `dashboard/`). Recibe un `ancho`
horario con columnas `Estacion|variable` y rellena los huecos internos de
`pres`, `temp`, `wspd` y `rhum` con las reglas por variable del design:
vecina de otra estacion (offset en `pres`, regresion en `temp` y `wspd`),
perfil horario de los 7 dias previos (en `temp` ajustado a los bordes) y punto
de rocio (en `rhum`). Solo se imputan los huecos de 5 a 720 h (vecina) y de 5 a
48 h (perfil y rocio); los de 4 h o menos los interpola `interpolate_gaps` y los
de mas de 720 h no se tocan. `rain`, `glob`, MP y cualquier otra columna salen
igual. Ningun valor observado cambia y un valor imputado nunca se usa como dato
para imputar otro (salvo el borde del perfil de `temp`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Separador de la etiqueta de serie (mismo formato que `features/build.py`).
SERIE_SEP = "|"

# Variables que se imputan y metodos aceptados por variable.
IMPUTABLES: tuple[str, ...] = ("pres", "temp", "wspd", "rhum")
METODOS: dict[str, frozenset[str]] = {
    "pres": frozenset({"vecina"}),
    "temp": frozenset({"vecina", "perfil"}),
    "wspd": frozenset({"vecina", "perfil"}),
    "rhum": frozenset({"rocio"}),
}

# Horas minimas para ajustar una vecina.
MIN_AJUSTE_HORAS = 500

# Magnus: punto de rocio (a, b en el design 11).
MAGNUS_A = 17.62
MAGNUS_B = 243.12

AJUSTE_COLUMNS: tuple[str, ...] = (
    "serie",
    "vecina",
    "n",
    "r",
    "pendiente",
    "intercepto",
    "offset",
    "rmse",
    "elegida",
    "usa_vecina",
)


@dataclass
class Imputacion:
    """Resultado de `imputar_meteo`.

    `valores` tiene la forma del `ancho` reindexado a la grilla horaria, con lo
    imputado; `imputado` marca las horas que antes eran NaN y ya no lo son;
    `metodo` dice `""`, `vecina`, `perfil` o `rocio` por hora; `ajustes` trae una
    fila por serie y vecina candidata.
    """

    valores: pd.DataFrame
    imputado: pd.DataFrame
    metodo: pd.DataFrame
    ajustes: pd.DataFrame


@dataclass
class _Vecina:
    """Ajuste de una serie contra una estacion vecina."""

    variable: str
    serie: str
    vecina: str
    n: int
    r: float
    pendiente: float
    intercepto: float
    offset: float
    rmse: float
    elegida: bool = False
    usa_vecina: bool = False

    def aplicar(self, x: float) -> float:
        if self.variable == "pres":
            return x + self.offset
        return self.intercepto + self.pendiente * x


# --- Helpers -----------------------------------------------------------------
def _split(serie: str) -> tuple[str, str]:
    """`Estacion|variable` -> (estacion, variable); sin separador, variable ''."""
    if SERIE_SEP not in serie:
        return str(serie), ""
    estacion, variable = str(serie).rsplit(SERIE_SEP, 1)
    return estacion, variable


def _grid(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    if len(index) == 0:
        return index
    return pd.date_range(index.min(), index.max(), freq="h", tz=index.tz)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Corridas `[i, j)` de True internas (con False a ambos lados)."""
    out: list[tuple[int, int]] = []
    total = len(mask)
    i = 0
    while i < total:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < total and mask[j]:
            j += 1
        if i > 0 and j < total:
            out.append((i, j))
        i = j
    return out


def _runs_all(mask: np.ndarray) -> list[tuple[int, int]]:
    """Corridas `[i, j)` de True, incluidas las del borde inicial y final."""
    out: list[tuple[int, int]] = []
    total = len(mask)
    i = 0
    while i < total:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j < total and mask[j]:
            j += 1
        out.append((i, j))
        i = j
    return out


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) == 0 or np.std(y) == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _estadisticas(variable: str, y: np.ndarray, x: np.ndarray) -> dict:
    """Estadisticas del ajuste de `y` (serie) sobre `x` (vecina)."""
    r = _corr(x, y)
    if variable == "pres":
        offset = float(np.mean(y - x))
        resid = (y - x) - offset
        return {
            "r": r,
            "pendiente": np.nan,
            "intercepto": np.nan,
            "offset": offset,
            "rmse": float(np.sqrt(np.mean(resid**2))),
        }
    var = float(np.var(x))
    if not np.isfinite(var) or var <= 0:
        pendiente, intercepto = 0.0, float(np.mean(y))
    else:
        pendiente = float(np.mean((x - x.mean()) * (y - y.mean())) / var)
        intercepto = float(np.mean(y) - pendiente * np.mean(x))
    resid = y - (intercepto + pendiente * x)
    return {
        "r": r,
        "pendiente": pendiente,
        "intercepto": intercepto,
        "offset": np.nan,
        "rmse": float(np.sqrt(np.mean(resid**2))),
    }


def _ajuste(
    variable: str,
    serie: str,
    vecina: str,
    base: pd.DataFrame,
    observado: pd.DataFrame,
    fit: tuple[pd.Timestamp, pd.Timestamp] | None,
) -> _Vecina:
    """Ajusta la serie contra una vecina con las horas observadas del `fit`."""
    mask = observado[serie] & observado[vecina]
    index = base.index
    if fit is not None:
        ini, fin = fit
        mask = mask & (index >= ini) & (index <= fin)
    y = base.loc[mask, serie].to_numpy(dtype=float)
    x = base.loc[mask, vecina].to_numpy(dtype=float)
    n = len(y)
    if n < 2:
        return _Vecina(
            variable, serie, vecina, n, np.nan, np.nan, np.nan, np.nan, np.nan
        )
    stats = _estadisticas(variable, y, x)
    return _Vecina(variable, serie, vecina, n, **stats)


# --- Reglas de imputacion -----------------------------------------------------
def _perfil_horario(
    base: np.ndarray,
    horas: np.ndarray,
    i: int,
    dias: int,
    min_dias: int,
) -> dict[int, float] | None:
    """Perfil por hora del dia de los `dias` previos a la posicion `i`.

    Solo valores observados (`base` con NaN donde falta) y al menos `min_dias`
    dias con dato en cada hora; si falta una hora, no hay perfil.
    """
    ini = max(0, i - 24 * dias)
    valores = base[ini:i]
    ok = np.isfinite(valores)
    if not ok.any():
        return None
    frame = pd.DataFrame({"h": horas[ini:i][ok], "v": valores[ok]})
    agg = frame.groupby("h")["v"].agg(["count", "mean"])
    if len(agg) < 24 or (agg["count"] < min_dias).any():
        return None
    return {int(h): float(v) for h, v in agg["mean"].items()}


def _rellenar_vecina(
    serie: str,
    variable: str,
    frame: pd.DataFrame,
    base: pd.DataFrame,
    vecinas: list[_Vecina],
    imputado: pd.DataFrame,
    metodo: pd.DataFrame,
    col_pos: int,
    min_horas: int,
    max_horas: int,
) -> None:
    col = frame[serie].to_numpy(dtype=float, copy=True)
    fuentes = [(v, base[v.vecina].to_numpy(dtype=float)) for v in vecinas]
    for i, j in _runs(np.isnan(col)):
        n = j - i
        if n < min_horas or n > max_horas:
            continue
        for pos in range(i, j):
            for vecina, valores in fuentes:
                x = valores[pos]
                if not np.isfinite(x):
                    continue
                valor = vecina.aplicar(float(x))
                if variable == "wspd":
                    valor = max(0.0, valor)
                if not np.isfinite(valor):
                    continue
                col[pos] = valor
                imputado.iat[pos, col_pos] = True
                metodo.iat[pos, col_pos] = "vecina"
                break
    frame[serie] = col


def _rellenar_vecina_causal(
    serie: str,
    variable: str,
    frame: pd.DataFrame,
    base: pd.DataFrame,
    vecinas: list[_Vecina],
    imputado: pd.DataFrame,
    metodo: pd.DataFrame,
    col_pos: int,
    max_horas: int,
) -> None:
    """Vecina causal (D42): cada hora faltante con vecina observada en esa hora.

    Vale para huecos abiertos e iniciales y sin largo minimo; se corta en
    `max_horas` contadas desde la primera hora faltante de la serie observada
    (lo imputado no corre el inicio). No mira datos posteriores a la hora.
    """
    col = frame[serie].to_numpy(dtype=float, copy=True)
    fuentes = [(v, base[v.vecina].to_numpy(dtype=float)) for v in vecinas]
    faltantes = np.isnan(base[serie].to_numpy(dtype=float))
    for i, j in _runs_all(faltantes):
        fin = min(j, i + max_horas)
        for pos in range(i, fin):
            for vecina, valores in fuentes:
                x = valores[pos]
                if not np.isfinite(x):
                    continue
                valor = vecina.aplicar(float(x))
                if variable == "wspd":
                    valor = max(0.0, valor)
                if not np.isfinite(valor):
                    continue
                col[pos] = valor
                imputado.iat[pos, col_pos] = True
                metodo.iat[pos, col_pos] = "vecina"
                break
    frame[serie] = col


def _rellenar_perfil(
    serie: str,
    variable: str,
    frame: pd.DataFrame,
    base: pd.DataFrame,
    horas: np.ndarray,
    imputado: pd.DataFrame,
    metodo: pd.DataFrame,
    col_pos: int,
    min_horas: int,
    max_horas: int,
    dias: int,
    min_dias: int,
) -> None:
    """Perfil horario sobre las corridas residuales 5..max_horas."""
    col = frame[serie].to_numpy(dtype=float, copy=True)
    previos = base[serie].to_numpy(dtype=float)
    for i, j in _runs(np.isnan(col)):
        n = j - i
        if n < min_horas or n > max_horas:
            continue
        perfil = _perfil_horario(previos, horas, i, dias, min_dias)
        if perfil is None:
            continue
        if variable == "temp":
            izq, der = col[i - 1], col[j]
            if not (np.isfinite(izq) and np.isfinite(der)):
                continue
            desvio_izq = izq - perfil[int(horas[i - 1])]
            desvio_der = der - perfil[int(horas[j])]
            for k in range(n):
                pos = i + k
                desvio = desvio_izq + (desvio_der - desvio_izq) * (k + 1) / (n + 1)
                col[pos] = perfil[int(horas[pos])] + desvio
                imputado.iat[pos, col_pos] = True
                metodo.iat[pos, col_pos] = "perfil"
        else:
            for k in range(n):
                pos = i + k
                col[pos] = max(0.0, perfil[int(horas[pos])])
                imputado.iat[pos, col_pos] = True
                metodo.iat[pos, col_pos] = "perfil"
    frame[serie] = col


def _punto_rocio(temp: float, rhum: float) -> float:
    """Punto de rocio (Magnus) desde `temp` (C) y `rhum` (%)."""
    if not np.isfinite(temp) or not np.isfinite(rhum) or rhum <= 0:
        return np.nan
    gamma = np.log(rhum / 100.0) + MAGNUS_A * temp / (MAGNUS_B + temp)
    return MAGNUS_B * gamma / (MAGNUS_A - gamma)


def _humedad(temp: float, td: float) -> float:
    """`rhum` (%) desde `temp` y punto de rocio, acotada a 0-100."""
    if not np.isfinite(temp) or not np.isfinite(td):
        return np.nan
    rh = 100.0 * np.exp(
        MAGNUS_A * td / (MAGNUS_B + td) - MAGNUS_A * temp / (MAGNUS_B + temp)
    )
    return float(min(100.0, max(0.0, rh)))


def _rellenar_rocio(
    serie: str,
    frame: pd.DataFrame,
    observado: pd.DataFrame,
    base: pd.DataFrame,
    imputado: pd.DataFrame,
    metodo: pd.DataFrame,
    col_pos: int,
    min_horas: int,
    max_horas: int,
) -> None:
    """Punto de rocio para `rhum` (5..max_horas) con la `temp` observada."""
    estacion, _ = _split(serie)
    temp_col = f"{estacion}{SERIE_SEP}temp"
    if temp_col not in base.columns:
        return
    col = frame[serie].to_numpy(dtype=float, copy=True)
    temp = base[temp_col].to_numpy(dtype=float)
    temp_obs = observado[temp_col].to_numpy(dtype=bool)
    for i, j in _runs(np.isnan(col)):
        n = j - i
        if n < min_horas or n > max_horas:
            continue
        li, ri = i - 1, j
        if not (temp_obs[li] and temp_obs[ri]):
            continue
        td_izq = _punto_rocio(temp[li], col[li])
        td_der = _punto_rocio(temp[ri], col[ri])
        if not (np.isfinite(td_izq) and np.isfinite(td_der)):
            continue
        for k in range(n):
            pos = i + k
            if not temp_obs[pos]:
                continue
            td = td_izq + (td_der - td_izq) * (k + 1) / (n + 1)
            valor = _humedad(temp[pos], td)
            if not np.isfinite(valor):
                continue
            col[pos] = valor
            imputado.iat[pos, col_pos] = True
            metodo.iat[pos, col_pos] = "rocio"
    frame[serie] = col


# --- API ---------------------------------------------------------------------
def _validar_metodos(metodos: dict[str, str]) -> None:
    for variable, nombre in metodos.items():
        if variable not in METODOS:
            raise ValueError(f"variable sin imputacion: {variable!r}")
        if nombre not in METODOS[variable]:
            raise ValueError(
                f"metodo {nombre!r} no valido para {variable!r} "
                f"(usar {sorted(METODOS[variable])})"
            )


def _ajustes_frame(vecinas_por_serie: dict[str, list[_Vecina]]) -> pd.DataFrame:
    rows = []
    for vecinas in vecinas_por_serie.values():
        for vecina in vecinas:
            rows.append(
                {
                    "serie": vecina.serie,
                    "vecina": vecina.vecina,
                    "n": vecina.n,
                    "r": vecina.r,
                    "pendiente": vecina.pendiente,
                    "intercepto": vecina.intercepto,
                    "offset": vecina.offset,
                    "rmse": vecina.rmse,
                    "elegida": vecina.elegida,
                    "usa_vecina": vecina.usa_vecina,
                }
            )
    return pd.DataFrame(rows, columns=list(AJUSTE_COLUMNS))


def imputar_meteo(
    ancho: pd.DataFrame,
    fit: tuple[pd.Timestamp, pd.Timestamp] | None = None,
    metodos: dict[str, str] | None = None,
    min_horas: int = 5,
    max_horas_vecina: int = 720,
    max_horas_local: int = 48,
    r_min: float = 0.7,
    dias_perfil: int = 7,
    min_dias: int = 3,
    causal: bool = False,
) -> Imputacion:
    """Rellena los huecos internos de `pres`, `temp`, `wspd` y `rhum`.

    `ancho` trae una columna por serie `Estacion|variable` en indice horario.
    `fit = (ini, fin)` limita las horas del ajuste de la vecina; `metodos`
    (`{variable: vecina|perfil|rocio}`) fuerza un metodo por variable. Con
    `causal`, la vecina imputa tambien huecos abiertos o iniciales, sin largo
    minimo y hasta `max_horas_vecina` desde el inicio del hueco (D42).
    """
    metodos = dict(metodos or {})
    _validar_metodos(metodos)

    if ancho is None or ancho.empty:
        empty = pd.DataFrame() if ancho is None else ancho.copy()
        return Imputacion(
            valores=empty,
            imputado=empty.astype(bool),
            metodo=empty.astype(str),
            ajustes=pd.DataFrame(columns=list(AJUSTE_COLUMNS)),
        )

    work = ancho.copy()
    work.index = pd.DatetimeIndex(work.index)
    work = work.sort_index()
    work = work[~work.index.duplicated()]
    work = work.reindex(_grid(work.index))

    base = work.copy()
    frame = work.copy()
    observado = base.notna()
    columnas = list(frame.columns)
    posiciones = {color: k for k, color in enumerate(columnas)}
    imputado = pd.DataFrame(False, index=frame.index, columns=columnas)
    metodo = pd.DataFrame("", index=frame.index, columns=columnas)

    # Ajustes de vecina por serie (pres, temp, wspd).
    ajustes: dict[str, list[_Vecina]] = {}
    for serie in columnas:
        _, variable = _split(serie)
        if variable not in {"pres", "temp", "wspd"}:
            continue
        candidatas = [
            _ajuste(variable, serie, otra, base, observado, fit)
            for otra in columnas
            if otra != serie and _split(otra)[1] == variable
        ]
        forced = metodos.get(variable)
        validas = [
            c for c in candidatas if c.n >= MIN_AJUSTE_HORAS and np.isfinite(c.rmse)
        ]
        if variable == "wspd" and forced != "vecina":
            validas = [c for c in validas if c.r >= r_min]
        validas.sort(key=lambda c: c.rmse)
        elegidas = validas[:2]
        usa = forced != "perfil"
        for candidata in elegidas:
            candidata.elegida = True
            candidata.usa_vecina = usa
        ajustes[serie] = candidatas

    horas = frame.index.hour.to_numpy()

    for serie in columnas:
        _, variable = _split(serie)
        if variable not in IMPUTABLES:
            continue
        forced = metodos.get(variable)
        k = posiciones[serie]
        if variable == "rhum":
            _rellenar_rocio(
                serie,
                frame,
                observado,
                base,
                imputado,
                metodo,
                k,
                min_horas,
                max_horas_local,
            )
            continue
        if forced != "perfil":
            vecinas = [c for c in ajustes.get(serie, []) if c.usa_vecina]
            if vecinas:
                if causal:
                    _rellenar_vecina_causal(
                        serie,
                        variable,
                        frame,
                        base,
                        vecinas,
                        imputado,
                        metodo,
                        k,
                        max_horas_vecina,
                    )
                else:
                    _rellenar_vecina(
                        serie,
                        variable,
                        frame,
                        base,
                        vecinas,
                        imputado,
                        metodo,
                        k,
                        min_horas,
                        max_horas_vecina,
                    )
        if variable in {"temp", "wspd"} and forced != "vecina":
            _rellenar_perfil(
                serie,
                variable,
                frame,
                base,
                horas,
                imputado,
                metodo,
                k,
                min_horas,
                max_horas_local,
                dias_perfil,
                min_dias,
            )

    return Imputacion(
        valores=frame,
        imputado=imputado,
        metodo=metodo,
        ajustes=_ajustes_frame(ajustes),
    )
