"""Resumen de DMD: una fila por campaña con las cifras del test (design 6).

Puro y sin streamlit. Las cifras son las del modelo final (ventana `test`), sin
medianas ni promedios: configuración elegida, modo 1 diario (`|lambda|`, vida
media y período), número de modos diarios, número de modos con `|lambda| > 1`,
condición de `W` y energía GEC/resto del modo 1. Fila extra: rango mín-máx de
`|lambda|` del modo 1 diario en las ventanas valid.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from ...train import partition
from . import modes
from .campaigns import ZonaInfo

GUION = "—"

ENTRADAS = "Entradas"
H = "h"
DIM_ESTADO = "dim_estado"
CONFIG = "Configuración (test)"
LAMBDA = "|λ| modo 1 diario (test)"
VIDA = "Vida media del modo 1 (h, test)"
PERIODO = "Período del modo 1 (h, test)"
DIARIOS = "Modos diarios (test)"
INESTABLES = "Modos con |λ| > 1 (test)"
CONDICION = "Condición de W (test)"
ENERGIA = "Energía GEC / resto del modo 1 (test)"
RANGO = "|λ| modo 1 diario (valid, mín–máx)"

FILAS: tuple[str, ...] = (
    ENTRADAS,
    H,
    DIM_ESTADO,
    CONFIG,
    LAMBDA,
    VIDA,
    PERIODO,
    DIARIOS,
    INESTABLES,
    CONDICION,
    ENERGIA,
    RANGO,
)


@dataclass(frozen=True)
class Cifras:
    """Lo que trae una campaña para el resumen."""

    modos: pd.DataFrame
    temporada: pd.DataFrame
    configs: dict
    condicion: dict[str, float]
    info: ZonaInfo = ZonaInfo()


def _entradas(info: ZonaInfo) -> str:
    """`ninguna`, `meteo`, `calendario` o `meteo + calendario`."""
    return " + ".join(info.entradas) if info.entradas else "ninguna"


def _num(valor, formato: str = ".2f") -> str:
    if valor is None or pd.isna(valor):
        return GUION
    return format(float(valor), formato)


def _configuracion(configs: dict) -> str:
    elegida = (configs or {}).get("elegida") or {}
    if not elegida:
        return GUION
    return f"h={elegida.get('h')} · r={elegida.get('r')} · {elegida.get('control')}"


def _rango(valores: list[float]) -> str:
    limpios = [valor for valor in valores if not pd.isna(valor)]
    if not limpios:
        return GUION
    return f"{min(limpios):.2f}–{max(limpios):.2f}"


def _columnas_autovalores(replica0: pd.DataFrame) -> dict[str, str]:
    """Las columnas que salen de los autovalores de los modos."""
    test = modes.de_ventana(replica0, partition.TEST_WINDOW)
    elegido = modes.modo_banda(test, modes.DIARIO, 1)
    valid: list[float] = []
    for ventana in partition.windows():
        fila = modes.modo_banda(
            modes.de_ventana(replica0, ventana), modes.DIARIO, 1
        )
        if fila is not None:
            valid.append(float(fila["modulo"]))
    inestables = int(
        ((test["lambda_im"] >= 0) & (test["modulo"] > 1.0)).sum()
    )
    return {
        LAMBDA: _num(None if elegido is None else elegido["modulo"]),
        VIDA: _num(
            None if elegido is None else elegido["vida_media_h"], ".1f"
        ),
        PERIODO: _num(
            None if elegido is None else elegido["periodo_h"], ".1f"
        ),
        DIARIOS: str(len(modes.modos_banda(test, modes.DIARIO))),
        INESTABLES: str(inestables),
        RANGO: _rango(valid),
    }


def valores(cifras: Cifras) -> dict[str, str]:
    """Las cifras de una campaña, ya formateadas para la tabla."""
    replica0 = cifras.modos[cifras.modos["replica"] == 0]
    elegido = modes.modo_banda(
        modes.de_ventana(replica0, partition.TEST_WINDOW),
        modes.DIARIO,
        1,
    )
    energia = (
        modes.gec_resto(cifras.temporada, partition.TEST_WINDOW, int(elegido["k"]))
        if elegido is not None
        else None
    )
    return {
        ENTRADAS: _entradas(cifras.info),
        H: str(cifras.info.h),
        DIM_ESTADO: str(cifras.info.dim_estado),
        CONFIG: _configuracion(cifras.configs),
        CONDICION: _num(cifras.condicion.get(partition.TEST_WINDOW), ".3g"),
        ENERGIA: GUION if energia is None else f"{energia[0]:.3g} / {energia[1]:.3g}",
        **_columnas_autovalores(replica0),
    }


def valores_modos(modos_frame: pd.DataFrame) -> dict[str, str]:
    """Fila de Koopman o AE: solo columnas de autovalores; el resto, `GUION`."""
    fila = {nombre: GUION for nombre in FILAS}
    if modos_frame is None or modos_frame.empty:
        return fila
    replica0 = (
        modos_frame[modos_frame["replica"] == 0]
        if "replica" in modos_frame.columns
        else modos_frame
    )
    fila.update(_columnas_autovalores(replica0))
    return fila


def frame(filas: dict[str, dict[str, str]]) -> pd.DataFrame:
    """Tabla del Resumen desde cifras ya formateadas (`resumen.json`)."""
    tabla = pd.DataFrame.from_dict(filas, orient="index", columns=list(FILAS))
    tabla.index.name = "Campaña"
    return tabla


def resumen(campanas: dict[str, Cifras]) -> pd.DataFrame:
    """Tabla con una fila por campaña y las cifras de `FILAS` en las columnas."""
    return frame({nombre: valores(cifras) for nombre, cifras in campanas.items()})
