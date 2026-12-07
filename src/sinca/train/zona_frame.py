"""Frame multiserie de las 6 series de MP para el DMD (design 2, D28).

Una fila por hora en la grilla completa y una columna por slug, con la
concentracion (`values`) y el target de `build_features` (`targets`, el mismo
de los demas modelos). Los huecos internos de hasta `MAX_GAP_HOURS` se
interpolan linealmente y quedan marcados en `observado`; los de mas horas y
los del borde quedan enteros en NaN. El target nunca se interpola.

El z-score por ventana (design 3) usa la media y la desviacion de los valores
observados del `train` de la ventana; ningun dato de `valid` ni del test entra
en esas cifras.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..features.build import calendar_features, holiday_dates
from ..features.imputacion import imputar_meteo
from ..ingest.store import Store
from . import config, data, entradas as entradas_mod, metrics, partition

# Un hueco interno de hasta estas horas se interpola; uno mayor queda entero.
MAX_GAP_HOURS = 4

# Horas de control que se calculan despues del fin de la grilla (rollout de 24).
CONTROL_EXTRA_HOURS = 23

# Relleno con el ultimo valor de la meteo (D42): horas consecutivas tras el.
METEO_FFILL_LIMIT = 4

# Metodos de imputacion de la meteo por ventana (solo vecina, D42).
METEO_METODOS: dict[str, str] = {"pres": "vecina", "temp": "vecina", "wspd": "vecina"}


@dataclass
class ZonaFrame:
    """Grilla horaria multiserie: valores interpolados, mascara y targets.

    `meteo` y `calendario` son opcionales (DMDc): sin entradas quedan en `None`
    y el frame es el de 009. `meteo` es la matriz interpolada de las series de
    meteo sobre la misma grilla y `meteo_observado` su mascara. `meteo_ancho`
    trae las 9 series `pres`, `temp` y `wspd` de las 3 estaciones sin
    interpolar (las usa la imputacion por ventana). `calendario` cubre la grilla
    y `CONTROL_EXTRA_HOURS` horas mas al final.
    """

    values: pd.DataFrame
    observado: pd.DataFrame
    targets: pd.DataFrame
    meteo: pd.DataFrame | None = None
    meteo_observado: pd.DataFrame | None = None
    meteo_ancho: pd.DataFrame | None = None
    calendario: pd.DataFrame | None = None

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.values.index

    @property
    def slugs(self) -> tuple[str, ...]:
        return tuple(self.values.columns)

    @property
    def meteo_series(self) -> tuple[str, ...]:
        return () if self.meteo is None else tuple(self.meteo.columns)


# --- Interpolacion ------------------------------------------------------------
def interpolate_gaps(values: np.ndarray, max_gap: int = MAX_GAP_HOURS) -> np.ndarray:
    """Rellena linealmente los huecos internos de hasta `max_gap` horas.

    Un hueco del borde (sin valor real a un lado) queda en NaN. No toca los
    valores reales.
    """
    out = np.asarray(values, dtype=float).copy()
    total = len(out)
    i = 0
    while i < total:
        if not np.isnan(out[i]):
            i += 1
            continue
        j = i
        while j < total and np.isnan(out[j]):
            j += 1
        largo = j - i
        if i > 0 and j < total and largo <= max_gap:
            ini, fin = float(out[i - 1]), float(out[j])
            paso = (fin - ini) / (largo + 1)
            out[i:j] = ini + paso * np.arange(1, largo + 1)
        i = j
    return out


# --- Construccion -------------------------------------------------------------
def _grid(series: list[pd.Series]) -> pd.DatetimeIndex:
    """Grilla horaria desde el primer hasta el ultimo timestamp de las series."""
    index = series[0].index
    ini = min(serie.index.min() for serie in series)
    fin = max(serie.index.max() for serie in series)
    return pd.date_range(ini, fin, freq="h", tz=index.tz)


def build(
    values: dict[str, pd.Series],
    targets: dict[str, pd.Series],
    meteo: dict[str, pd.Series] | None = None,
    feriado_dates: set | None = None,
    calendario: bool = False,
    meteo_ancho: dict[str, pd.Series] | None = None,
) -> ZonaFrame:
    """Arma el frame: grilla comun, interpolacion y mascara.

    `values` es la concentracion real de cada serie (huecos en NaN) y
    `targets` el target de `build_features`. `meteo` agrega la matriz de meteo
    (interpolada igual que las series) y `calendario` el control de la grilla
    mas `CONTROL_EXTRA_HOURS` horas. `meteo_ancho` agrega las series de meteo
    sin interpolar (entrada de la imputacion por ventana).
    """
    if not values:
        raise ValueError("sin series para el frame multiserie")
    slugs = list(values)
    index = _grid([*values.values(), *targets.values()])
    real = pd.DataFrame(
        {slug: values[slug].reindex(index) for slug in slugs}, index=index
    )
    filled = pd.DataFrame(
        {
            slug: interpolate_gaps(real[slug].to_numpy())
            for slug in slugs
        },
        index=index,
    )
    target = pd.DataFrame(
        {slug: targets[slug].reindex(index) for slug in slugs}, index=index
    )

    meteo_filled = meteo_observado = None
    if meteo:
        meteo_real = pd.DataFrame(
            {name: meteo[name].reindex(index) for name in meteo}, index=index
        )
        meteo_filled = pd.DataFrame(
            {
                name: interpolate_gaps(meteo_real[name].to_numpy())
                for name in meteo
            },
            index=index,
        )
        meteo_observado = meteo_real.notna()

    ancho = None
    if meteo_ancho:
        ancho = pd.DataFrame(
            {name: meteo_ancho[name].reindex(index) for name in meteo_ancho},
            index=index,
        )

    control = None
    if calendario:
        fin = index[-1] + pd.Timedelta(hours=CONTROL_EXTRA_HOURS)
        extended = pd.date_range(index[0], fin, freq="h", tz=index.tz)
        control = calendar_features(extended, feriado_dates or set())

    return ZonaFrame(
        values=filled,
        observado=real.notna(),
        targets=target,
        meteo=meteo_filled,
        meteo_observado=meteo_observado,
        meteo_ancho=ancho,
        calendario=control,
    )


def _meteo_series(
    sinca: pd.DataFrame, seleccion: list[tuple[str, str]]
) -> dict[str, pd.Series]:
    """`{estacion|variable: serie}` de SINCA, en el orden de la seleccion."""
    return {
        f"{estacion}|{variable}": data.values_series(sinca, estacion, variable)
        for estacion, variable in seleccion
    }


def _ancho_seleccion(slugs: tuple[str, ...]) -> list[tuple[str, str]]:
    """Las 9 series `pres`, `temp` y `wspd` de las estaciones de `slugs`."""
    estaciones: list[str] = []
    for slug in slugs:
        estacion = config.SERIES[slug][0]
        if estacion not in estaciones:
            estaciones.append(estacion)
    return [
        (estacion, variable)
        for estacion in estaciones
        for variable in entradas_mod.METEO_ANCHO_VARIABLES
    ]


def from_validated(
    sinca: pd.DataFrame,
    open_meteo: pd.DataFrame | None,
    feriados: pd.DataFrame | None,
    slugs: tuple[str, ...] = config.ALL_SERIES,
    entradas: tuple[str, ...] | list[str] = (),
    series_meteo: str = "fijas",
) -> ZonaFrame:
    """Frame de las series pedidas desde los datasets validados.

    El target sale de `data.series_frame`; el valor, de la serie SINCA validada
    (`series_frame` descarta las filas sin target y perderia horas reales del
    estado). Con `meteo`, `series_meteo` elige las 5 fijas (`"fijas"`, D42) o
    las de la regla B (`"regla_b"`, dashboard); `meteo_ancho` trae siempre las
    9 series `pres`, `temp` y `wspd`. Con `calendario`, el control.
    """
    if series_meteo not in {"fijas", "regla_b"}:
        raise ValueError(
            f"series_meteo desconocido: {series_meteo!r} (usar 'fijas' o 'regla_b')"
        )
    values: dict[str, pd.Series] = {}
    targets: dict[str, pd.Series] = {}
    frames: dict[str, pd.DataFrame] = {}
    for slug in slugs:
        estacion, pollutant = config.SERIES[slug]
        frame = data.series_frame(sinca, open_meteo, feriados, estacion, pollutant)
        values[slug] = data.values_series(sinca, estacion, pollutant)
        targets[slug] = frame["target"]
        frames[slug] = frame

    meteo = ancho = None
    if "meteo" in entradas:
        seleccion = (
            list(entradas_mod.SERIES_METEO)
            if series_meteo == "fijas"
            else entradas_mod.series_meteo(frames)
        )
        meteo = _meteo_series(sinca, seleccion)
        ancho = _meteo_series(sinca, _ancho_seleccion(slugs))
    return build(
        values,
        targets,
        meteo=meteo,
        feriado_dates=holiday_dates(feriados),
        calendario="calendario" in entradas,
        meteo_ancho=ancho,
    )


def load(
    store: Store,
    slugs: tuple[str, ...] = config.ALL_SERIES,
    entradas: tuple[str, ...] | list[str] = (),
    series_meteo: str = "fijas",
) -> ZonaFrame:
    """Lee `validated/` y arma el frame multiserie."""
    estaciones = sorted({config.SERIES[slug][0] for slug in slugs})
    sinca, open_meteo, feriados = data.load_validated(store, estaciones)
    return from_validated(
        sinca,
        open_meteo,
        feriados,
        slugs=slugs,
        entradas=entradas,
        series_meteo=series_meteo,
    )


# --- Z-score por ventana (design 3) -------------------------------------------
def stats(
    frame: ZonaFrame, ini: pd.Timestamp, fin: pd.Timestamp
) -> tuple[pd.Series, pd.Series]:
    """Media y desviacion por serie de los valores observados del rango.

    Desviacion 0 (o sin valores) se reemplaza por 1.
    """
    mask = (frame.index >= ini) & (frame.index <= fin)
    observado = frame.values.loc[mask].where(frame.observado.loc[mask])
    media = observado.mean()
    desv = observado.std(ddof=0)
    return media, desv.where(desv > 0, 1.0)


def window_stats(frame: ZonaFrame, ventana: str) -> tuple[pd.Series, pd.Series]:
    """Media y desviacion del `train` de la ventana."""
    ini, fin = partition.window_ranges(ventana)["train"]
    return stats(frame, ini, fin)


def window_stats_all(frame: ZonaFrame) -> dict[str, tuple[pd.Series, pd.Series]]:
    """Media y desviacion de las 37 ventanas (36 + test)."""
    return {
        ventana: window_stats(frame, ventana)
        for ventana in [*partition.windows(), partition.TEST_WINDOW]
    }


def standardize(
    values: pd.DataFrame, media: pd.Series, desv: pd.Series
) -> pd.DataFrame:
    """Z-score de la grilla completa con la media y la desviacion de una ventana."""
    return (values - media) / desv


# --- Ventana normalizada (design 3 y 5) --------------------------------------
@dataclass
class Ventana:
    """Grilla normalizada de una ventana con las posiciones de sus tramos.

    `z` y `raw` cubren la grilla completa (horas, series); `tramos` da `(ini,
    fin)` inclusivos en posiciones de la grilla; `observado` y `target` van
    completos. La usa la busqueda del DMD. Con entradas, `meteo` es la matriz de
    meteo en z-score (y su mascara) y `c` el control en z-score, que cubre la
    grilla y `CONTROL_EXTRA_HOURS` horas mas.
    """

    nombre: str
    index: pd.DatetimeIndex
    z: np.ndarray
    raw: np.ndarray
    observado: np.ndarray
    target: np.ndarray
    media: np.ndarray
    desv: np.ndarray
    umbrales: np.ndarray
    tramos: dict[str, tuple[int, int]]
    meteo: np.ndarray | None = None
    meteo_observado: np.ndarray | None = None
    meteo_media: np.ndarray | None = None
    meteo_desv: np.ndarray | None = None
    c: np.ndarray | None = None
    c_media: np.ndarray | None = None
    c_desv: np.ndarray | None = None
    transformacion: str = "ninguna"
    tope: np.ndarray | None = None


def _stats(
    values: pd.DataFrame, observado: pd.DataFrame, ini: pd.Timestamp, fin: pd.Timestamp
) -> tuple[pd.Series, pd.Series]:
    """Media y desviacion de las filas observadas del rango; desviacion 0 -> 1."""
    mask = (values.index >= ini) & (values.index <= fin)
    observado_block = values.loc[mask].where(observado.loc[mask])
    media = observado_block.mean()
    desv = observado_block.std(ddof=0)
    return media, desv.where(desv > 0, 1.0)


def _meteo_imputada(
    frame: ZonaFrame, ventana: str, train_ini: pd.Timestamp, train_fin: pd.Timestamp
) -> pd.DataFrame:
    """Meteo de la ventana imputada con la vecina y con ffill corto (D42).

    Una imputacion por ventana: se cachea por nombre de ventana y frame.
    """
    global _METEO_CACHE
    if _METEO_CACHE.get("frame") is not frame:
        _METEO_CACHE = {"frame": frame, "ventanas": {}}
    cache = _METEO_CACHE["ventanas"]
    if ventana in cache:
        return cache[ventana]

    ancho = frame.meteo_ancho
    imputada = imputar_meteo(
        ancho,
        fit=(train_ini, train_fin),
        metodos=dict(METEO_METODOS),
        causal=True,
    ).valores
    columnas = [c for c in frame.meteo.columns if c in imputada.columns]
    valores = imputada[columnas].ffill(limit=METEO_FFILL_LIMIT)
    valores = valores.reindex(columns=list(frame.meteo.columns))
    cache[ventana] = valores
    return valores


# Cache de la meteo imputada del frame en uso (una entrada por ventana).
_METEO_CACHE: dict = {"frame": None, "ventanas": {}}


def ventana_data(
    frame: ZonaFrame,
    ventana: str,
    meteo: pd.DataFrame | None = None,
    transformacion: str = "ninguna",
) -> Ventana:
    """Ventana normalizada con su `train` y las posiciones de cada tramo.

    Un rango se recorta a la grilla: `build_features` quita las filas sin
    target (las ultimas 24 h) y el primer dato puede empezar despues del borde
    de la ventana. Con `meteo_ancho`, la meteo se imputa una vez por ventana.
    Con `meteo`, esa matriz ya en z-score se usa tal cual y no se imputa (la
    guardo el job en `zona/meteo_test.parquet`).

    Con `transformacion = "log1p"` (D51), los valores interpolados en ug/m3
    pasan por `log1p` antes del z-score; la media y la desviacion salen de los
    observados del `train` en log y `tope` es `log1p(2 * maximo observado del
    train)` por serie. `raw`, `target`, `umbrales` y `observado` no cambian.
    """
    if transformacion not in ("ninguna", "log1p"):
        raise ValueError(f"transformacion desconocida: {transformacion!r}")
    train_ini, train_fin = partition.window_ranges(ventana)["train"]
    log = transformacion == "log1p"
    valores = np.log1p(frame.values) if log else frame.values
    media, desv = _stats(valores, frame.observado, train_ini, train_fin)
    tope = None
    if log:
        mask = (frame.index >= train_ini) & (frame.index <= train_fin)
        observados = frame.values.loc[mask].where(frame.observado.loc[mask])
        maximo = observados.max().fillna(np.inf)
        tope = np.log1p(2.0 * maximo.to_numpy(dtype=float))

    umbrales = np.array(
        [metrics.icap_threshold(config.SERIES[slug][1]) for slug in frame.slugs]
    )
    index = frame.index
    tramos: dict[str, tuple[int, int]] = {}
    for tramo, (ini, fin) in partition.window_ranges(ventana).items():
        ini_pos = max(int(index.searchsorted(ini, side="left")), 0)
        fin_pos = min(int(index.searchsorted(fin, side="right")), len(index)) - 1
        tramos[tramo] = (ini_pos, fin_pos)

    meteo_arr = meteo_observado = meteo_media = meteo_desv = None
    if meteo is not None:
        meteo_arr = meteo.reindex(frame.index).to_numpy(dtype=float)
    elif frame.meteo is not None:
        meteo_media_s, meteo_desv_s = _stats(
            frame.meteo, frame.meteo_observado, train_ini, train_fin
        )
        meteo_raw = (
            frame.meteo
            if frame.meteo_ancho is None
            else _meteo_imputada(frame, ventana, train_ini, train_fin)
        )
        meteo_arr = standardize(meteo_raw, meteo_media_s, meteo_desv_s).to_numpy(
            dtype=float
        )
        meteo_observado = frame.meteo_observado.to_numpy(dtype=bool)
        meteo_media = meteo_media_s.to_numpy(dtype=float)
        meteo_desv = meteo_desv_s.to_numpy(dtype=float)

    control = c_media = c_desv = None
    if frame.calendario is not None:
        vacio = pd.DataFrame(
            True, index=frame.calendario.index, columns=frame.calendario.columns
        )
        c_media_s, c_desv_s = _stats(frame.calendario, vacio, train_ini, train_fin)
        control = standardize(frame.calendario, c_media_s, c_desv_s).to_numpy(
            dtype=float
        )
        c_media = c_media_s.to_numpy(dtype=float)
        c_desv = c_desv_s.to_numpy(dtype=float)

    return Ventana(
        nombre=ventana,
        index=frame.index,
        z=standardize(valores, media, desv).to_numpy(dtype=float),
        raw=frame.values.to_numpy(dtype=float),
        observado=frame.observado.to_numpy(dtype=bool),
        target=frame.targets.to_numpy(dtype=float),
        media=media.to_numpy(dtype=float),
        desv=desv.to_numpy(dtype=float),
        umbrales=umbrales,
        tramos=tramos,
        meteo=meteo_arr,
        meteo_observado=meteo_observado,
        meteo_media=meteo_media,
        meteo_desv=meteo_desv,
        c=control,
        c_media=c_media,
        c_desv=c_desv,
        transformacion=transformacion,
        tope=tope,
    )
