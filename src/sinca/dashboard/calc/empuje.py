"""Empuje del calendario (design 8): peso del control frente al estado.

Por ventana (36 valid + `test`), sobre las horas usables del tramo `valid` (el
`test` para la 37ª), calcula la razón `‖B̃·c_t‖ / ‖Ã·x̃_t‖` en el estado
reducido, con `x̃ = Uᵀx`, `c` en z-score y el paso 1 del rollout
(`x̃_{t+1} = Ãx̃_t + B̃·c_t`). Devuelve mediana y p5-p95 por ventana.

Lee `data/validated/` con el código del job; una ventana sin horas usables
queda con `horas = 0` y cifras NaN. Sin calendario no hay empuje.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ...ingest.store import Store
from ...train import dmd, dmdc, partition, zona_frame
from .campaigns import METEO_TEST_FILE, OPERADORES_FILE, zona_info

COLUMNS: tuple[str, ...] = ("ventana", "horas", "mediana", "p05", "p95")
PARES: tuple[float, float] = (5.0, 95.0)


def ventanas() -> tuple[str, ...]:
    """Las 36 ventanas valid y el test, en el orden de la partición."""
    return (*partition.windows(), partition.TEST_WINDOW)


def _tramo(nombre: str) -> str:
    """Tramo de la ventana: `test` en la 37ª y `valid` en las demás."""
    return partition.TEST_WINDOW if nombre == partition.TEST_WINDOW else "valid"


def razones(
    ventana: zona_frame.Ventana,
    h: int,
    K: np.ndarray,
    U: np.ndarray,
    B: np.ndarray,
    m: int | None = None,
) -> pd.Series:
    """Razón por hora usable del tramo, indexada por timestamp."""
    m = dmdc.METEO_DELAYS if m is None else int(m)
    ini, fin = ventana.tramos[_tramo(ventana.nombre)]
    meteo_lo = m - 1 if ventana.meteo is not None else 0
    lo = max(ini, int(h) - 1, meteo_lo)
    if lo > fin:
        return pd.Series(dtype=float)
    estados = dmdc.states_in(ventana, int(h), lo, fin, m)
    mask = dmd.state_mask(estados, ventana.observado[lo : fin + 1])
    if not mask.any():
        return pd.Series(dtype=float)
    estados = estados[mask]
    control = ventana.c[lo : fin + 1][mask]
    numerador = np.linalg.norm(control @ np.asarray(B, dtype=float).T, axis=1)
    reducido = (estados @ np.asarray(U, dtype=float)) @ np.asarray(K, dtype=float).T
    denominador = np.linalg.norm(reducido, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        razon = np.where(denominador > 0, numerador / denominador, np.nan)
    return pd.Series(razon, index=ventana.index[lo : fin + 1][mask])


def _fila(nombre: str, serie: pd.Series) -> dict:
    limpios = np.asarray(serie, dtype=float)
    limpios = limpios[np.isfinite(limpios)]
    if not len(limpios):
        return {"ventana": nombre, "horas": 0, "mediana": np.nan, "p05": np.nan, "p95": np.nan}
    p05, mediana, p95 = np.percentile(limpios, [PARES[0], 50.0, PARES[1]])
    return {
        "ventana": nombre,
        "horas": int(len(limpios)),
        "mediana": float(mediana),
        "p05": float(p05),
        "p95": float(p95),
    }


def calcular(
    store: Store,
    zona_dir: str | Path,
    ventanas_seleccion: tuple[str, ...] | None = None,
    frame: zona_frame.ZonaFrame | None = None,
) -> pd.DataFrame:
    """Mediana y p5-p95 de la razón por ventana; sin `_B`, tabla vacía.

    Si `zona/meteo_test.parquet` existe, la ventana `test` usa esa meteo (la
    del job) y no la reimputa; las demás ventanas siguen imputando (design 8).
    Con `frame`, usa ese `ZonaFrame` ya leído (lo comparte el precálculo con el
    SHAP, así la meteo se imputa una vez por ventana).
    """
    zona_dir = Path(zona_dir)
    info = zona_info(zona_dir.parent)
    nombres = tuple(ventanas_seleccion or ventanas())
    if frame is None:
        frame = zona_frame.load(store, entradas=info.entradas)
    meteo_test = None
    path_meteo = zona_dir / METEO_TEST_FILE
    if "meteo" in info.entradas and path_meteo.is_file():
        meteo_test = pd.read_parquet(path_meteo)
    series = len(frame.slugs)
    filas: list[dict] = []
    with np.load(zona_dir / OPERADORES_FILE) as data:
        for nombre in nombres:
            claves = (f"{nombre}_K", f"{nombre}_U", f"{nombre}_B")
            if any(clave not in data.files for clave in claves):
                continue
            K = np.asarray(data[f"{nombre}_K"], dtype=float)
            U = np.asarray(data[f"{nombre}_U"], dtype=float)
            B = np.asarray(data[f"{nombre}_B"], dtype=float)
            meteo = (
                0
                if frame.meteo is None
                else info.retardos_meteo * frame.meteo.shape[1]
            )
            h = int(info.h) if info.h > 0 else max(int(U.shape[0] - meteo) // series, 0)
            guardada = meteo_test if nombre == partition.TEST_WINDOW else None
            ventana = zona_frame.ventana_data(frame, nombre, meteo=guardada)
            filas.append(
                _fila(
                    nombre,
                    razones(ventana, h, K, U, B, m=info.retardos_meteo),
                )
            )
    return pd.DataFrame(filas, columns=list(COLUMNS))
