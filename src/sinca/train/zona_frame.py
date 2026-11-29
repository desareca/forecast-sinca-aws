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

from ..ingest.store import Store
from . import config, data, metrics, partition

# Un hueco interno de hasta estas horas se interpola; uno mayor queda entero.
MAX_GAP_HOURS = 4


@dataclass
class ZonaFrame:
    """Grilla horaria multiserie: valores interpolados, mascara y targets."""

    values: pd.DataFrame
    observado: pd.DataFrame
    targets: pd.DataFrame

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.values.index

    @property
    def slugs(self) -> tuple[str, ...]:
        return tuple(self.values.columns)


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


def build(values: dict[str, pd.Series], targets: dict[str, pd.Series]) -> ZonaFrame:
    """Arma el frame: grilla comun, interpolacion y mascara.

    `values` es la concentracion real de cada serie (huecos en NaN) y
    `targets` el target de `build_features`.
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
    return ZonaFrame(values=filled, observado=real.notna(), targets=target)


def from_validated(
    sinca: pd.DataFrame,
    open_meteo: pd.DataFrame | None,
    feriados: pd.DataFrame | None,
    slugs: tuple[str, ...] = config.ALL_SERIES,
) -> ZonaFrame:
    """Frame de las series pedidas desde los datasets validados.

    El target sale de `data.series_frame`; el valor, de la serie SINCA validada
    (`series_frame` descarta las filas sin target y perderia horas reales del
    estado).
    """
    values: dict[str, pd.Series] = {}
    targets: dict[str, pd.Series] = {}
    for slug in slugs:
        estacion, pollutant = config.SERIES[slug]
        frame = data.series_frame(sinca, open_meteo, feriados, estacion, pollutant)
        values[slug] = data.values_series(sinca, estacion, pollutant)
        targets[slug] = frame["target"]
    return build(values, targets)


def load(store: Store, slugs: tuple[str, ...] = config.ALL_SERIES) -> ZonaFrame:
    """Lee `validated/` y arma el frame multiserie."""
    estaciones = sorted({config.SERIES[slug][0] for slug in slugs})
    sinca, open_meteo, feriados = data.load_validated(store, estaciones)
    return from_validated(sinca, open_meteo, feriados, slugs=slugs)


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
    completos. La usa la busqueda del DMD.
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


def ventana_data(frame: ZonaFrame, ventana: str) -> Ventana:
    """Ventana normalizada con su `train` y las posiciones de cada tramo.

    Un rango se recorta a la grilla: `build_features` quita las filas sin
    target (las ultimas 24 h) y el primer dato puede empezar despues del borde
    de la ventana.
    """
    media, desv = window_stats(frame, ventana)
    umbrales = np.array(
        [metrics.icap_threshold(config.SERIES[slug][1]) for slug in frame.slugs]
    )
    index = frame.index
    tramos: dict[str, tuple[int, int]] = {}
    for tramo, (ini, fin) in partition.window_ranges(ventana).items():
        ini_pos = max(int(index.searchsorted(ini, side="left")), 0)
        fin_pos = min(int(index.searchsorted(fin, side="right")), len(index)) - 1
        tramos[tramo] = (ini_pos, fin_pos)
    return Ventana(
        nombre=ventana,
        index=frame.index,
        z=standardize(frame.values, media, desv).to_numpy(dtype=float),
        raw=frame.values.to_numpy(dtype=float),
        observado=frame.observado.to_numpy(dtype=bool),
        target=frame.targets.to_numpy(dtype=float),
        media=media.to_numpy(dtype=float),
        desv=desv.to_numpy(dtype=float),
        umbrales=umbrales,
        tramos=tramos,
    )
