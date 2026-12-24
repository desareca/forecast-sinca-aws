"""Resumen de Modelos: media y sd de valid, test y mejor por fila (design 5).

Puro y sin streamlit: recibe la tabla larga de `dashboard/models.py`
(`campana, base, serie, ventana, tramo, metrica, valor, n`).

- Por serie: `valid` es la media de las ventanas valid con valor y `sd` su
  desviación muestral (`ddof=1`); `test` sale de la fila del test.
- Fila promedio ("x (k/6)"): media de las series con valor en cada ventana y,
  en test, media de las series con valor. `k` es el número de series que
  aportaron y la sd, la desviación de las medias por ventana.
- Mejor por fila y tramo: el menor en las métricas de error y el más cercano
  a 0 en los sesgos.
- `icap_zona`: `rmse`, `f1`, `fn`, `fp`, `recall` y `precision`, sin `ref`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ...train import aggregate, compare, config, partition

METRICAS: tuple[str, ...] = compare.METRICAS_MD
SESGOS: tuple[str, ...] = ("sesgo", "sesgo_picos")
PROMEDIO = aggregate.CAMPANA_SERIES
ICAP = aggregate.ICAP_SERIES
ICAP_METRICAS: tuple[str, ...] = ("rmse", "f1", "fn", "fp", "recall", "precision")
SERIES: tuple[str, ...] = (*config.ALL_SERIES, PROMEDIO)
TRAMOS: tuple[str, ...] = ("valid", "test")
RESUMEN_COLUMNS: tuple[str, ...] = (
    "campana",
    "serie",
    "valid",
    "sd",
    "test",
    "k_valid",
    "k_test",
)
ICAP_COLUMNS: tuple[str, ...] = ("campana", "metrica", "valid", "sd", "test")

_WINDOWS = set(partition.windows())


def sd(valores) -> float:
    """Desviación muestral (`ddof=1`); NaN con menos de dos valores."""
    limpios = [float(valor) for valor in valores if not pd.isna(valor)]
    if len(limpios) < 2:
        return float("nan")
    return float(np.std(limpios, ddof=1))


def _media(valores) -> float:
    limpios = [float(valor) for valor in valores if not pd.isna(valor)]
    return float(np.mean(limpios)) if limpios else float("nan")


def _fila(campana, serie, valid, desvio, test, k_valid, k_test) -> dict:
    return {
        "campana": str(campana),
        "serie": str(serie),
        "valid": valid,
        "sd": desvio,
        "test": test,
        "k_valid": int(k_valid),
        "k_test": int(k_test),
    }


def _por_ventana(tabla: pd.DataFrame, campana: str, metrica: str) -> dict[str, dict[str, float]]:
    """`{serie: {ventana: valor}}` de las ventanas valid de una campaña."""
    work = tabla[
        (tabla["campana"] == campana)
        & (tabla["metrica"] == metrica)
        & (tabla["tramo"] == "valid")
        & (tabla["serie"].isin(config.ALL_SERIES))
        & (tabla["ventana"].isin(_WINDOWS))
    ]
    out: dict[str, dict[str, float]] = {}
    for row in work.itertuples(index=False):
        out.setdefault(str(row.serie), {})[str(row.ventana)] = row.valor
    return out


def _valor(tabla: pd.DataFrame, campana, serie, metrica, ventana, tramo) -> float:
    rows = tabla[
        (tabla["campana"] == campana)
        & (tabla["serie"] == serie)
        & (tabla["metrica"] == metrica)
        & (tabla["ventana"] == ventana)
        & (tabla["tramo"] == tramo)
    ]
    return float(rows.iloc[0]["valor"]) if len(rows) else float("nan")


def _test(tabla: pd.DataFrame, campana, serie, metrica) -> float:
    return _valor(tabla, campana, serie, metrica, partition.TEST_WINDOW, "test")


def resumen(tabla: pd.DataFrame, metrica: str) -> pd.DataFrame:
    """Filas de las 6 series y del promedio, por campaña y métrica."""
    rows: list[dict] = []
    for campana in pd.unique(tabla["campana"]):
        por_serie = _por_ventana(tabla, campana, metrica)
        ventanas: dict[str, list[float]] = {}
        tests: list[float] = []
        con_valid = 0
        for serie in config.ALL_SERIES:
            valores = por_serie.get(serie, {})
            validos = [valor for valor in valores.values() if not pd.isna(valor)]
            test = _test(tabla, campana, serie, metrica)
            if validos:
                con_valid += 1
            if not pd.isna(test):
                tests.append(test)
            rows.append(
                _fila(campana, serie, _media(validos), sd(validos), test, len(validos), int(not pd.isna(test)))
            )
            for ventana, valor in valores.items():
                if not pd.isna(valor):
                    ventanas.setdefault(ventana, []).append(float(valor))
        medias = [float(np.mean(valor)) for valor in ventanas.values()]
        rows.append(
            _fila(campana, PROMEDIO, _media(medias), sd(medias), _media(tests), con_valid, len(tests))
        )
    return pd.DataFrame(rows, columns=list(RESUMEN_COLUMNS))


def mejor(tabla: pd.DataFrame, metrica: str) -> dict[tuple[str, str], str]:
    """Campaña mejor por serie y tramo: menor error o sesgo más cercano a 0."""
    cercano = metrica in SESGOS
    out: dict[tuple[str, str], str] = {}
    for serie in pd.unique(tabla["serie"]):
        subset = tabla[tabla["serie"] == serie]
        for tramo in TRAMOS:
            candidatos = [
                (abs(valor) if cercano else valor, campana)
                for campana, valor in zip(subset["campana"], subset[tramo])
                if not pd.isna(valor)
            ]
            if candidatos:
                out[(str(serie), tramo)] = str(min(candidatos)[1])
    return out


def diferencia(
    tabla: pd.DataFrame,
    campana: str,
    referencia: str,
    tramo: str = "test",
    serie: str = PROMEDIO,
) -> float | None:
    """Diferencia de una fila del resumen contra la campaña de referencia."""
    def valor(nombre) -> float:
        rows = tabla[(tabla["campana"] == nombre) & (tabla["serie"] == serie)]
        return float(rows.iloc[0][tramo]) if len(rows) else float("nan")

    actual, base = valor(campana), valor(referencia)
    if pd.isna(actual) or pd.isna(base):
        return None
    return actual - base


def icap_resumen(tabla: pd.DataFrame) -> pd.DataFrame:
    """`rmse`, `recall` y `precision` de `icap_zona`, sin `ref`."""
    rows: list[dict] = []
    for campana in pd.unique(tabla["campana"]):
        for metrica in ICAP_METRICAS:
            if metrica == "rmse":
                valid = _valor(tabla, campana, ICAP, metrica, aggregate.MEDIA, "valid")
                desvio = _valor(tabla, campana, ICAP, metrica, aggregate.SD, "valid")
            else:
                valid = _valor(tabla, campana, ICAP, metrica, aggregate.TOTAL, "valid")
                desvio = float("nan")
            rows.append(
                {
                    "campana": str(campana),
                    "metrica": metrica,
                    "valid": valid,
                    "sd": desvio,
                    "test": _valor(tabla, campana, ICAP, metrica, partition.TEST_WINDOW, "test"),
                }
            )
    return pd.DataFrame(rows, columns=list(ICAP_COLUMNS))
