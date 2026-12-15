"""Funciones puras del analisis local de `koopman-hp-sp` (design 9).

Reutiliza `metrics`, `dmdc._icap_counts`/`_tramo_metrics`, `dmd.common_rows` y
`gec.zone_mask`; no toca el job ni recalcula el entrenamiento.

- `filas_comunes_par`: filas con prediccion finita en las 6 series del par.
- `metricas_tramo`: metricas de un tramo sobre las filas pedidas.
- `agregar_metricas`: suma conteos del `ICAP_zona` y promedia las metricas de
  series entre ventanas.
- `leer_regla`: lectura de D61 por corte y factor.
- `resumir_semillas`: media y rango entre semillas de cada metrica.
"""
from __future__ import annotations

import numpy as np

from . import dmd, dmdc, metrics

CORTES: tuple[int, ...] = (15, 30, 45, 60)
FACTORES_REGLA: tuple[float, ...] = (1.0, 5.0)
FP_MAX = 20
MIN_CORTES = 3
METRICAS_SEMILLAS: tuple[str, ...] = (
    "tp",
    "fp",
    "fn",
    "tn",
    "dias",
    "sesgo",
    "sesgo_picos",
    "rmse_pond",
    "f1",
)


def _media_finitos(valores) -> float:
    finitos = [float(v) for v in valores if v is not None and np.isfinite(v)]
    return float(np.mean(finitos)) if finitos else float("nan")


def filas_comunes_par(pred_a, pred_b) -> np.ndarray:
    """Filas finitas en las 6 series de las dos predicciones del par."""
    return dmd.common_rows([pred_a, pred_b])


def metricas_tramo(ventana, pred, filas=None, tramo: str = "valid") -> dict:
    """Metricas de un tramo sobre `filas` (o todas si es None).

    `pred` cubre el rango del tramo (posiciones `ventana.tramos[tramo]`).
    Devuelve `tp`, `fp`, `fn`, `tn`, `dias`, `f1`, `rmse_pond`, `sesgo` y
    `sesgo_picos`; las tres ultimas son la media de las series con valor.
    """
    ini, fin = ventana.tramos[tramo]
    target = np.asarray(ventana.target[ini : fin + 1], dtype=float)
    pred = np.asarray(pred, dtype=float)
    if filas is not None:
        filas = np.asarray(filas, dtype=bool)
        target = target[filas]
        pred_f = pred[filas]
    else:
        pred_f = pred
    tp, fp, fn, tn, dias = dmdc._icap_counts(ventana, pred, tramo, filas=filas)
    rmse = [
        metrics.rmse_pond(target[:, s], pred_f[:, s], ventana.umbrales[s])
        for s in range(target.shape[1])
    ]
    sesgo = [
        metrics.sesgo(target[:, s], pred_f[:, s], ventana.umbrales[s])
        for s in range(target.shape[1])
    ]
    sesgo_picos = [
        metrics.sesgo_picos(target[:, s], pred_f[:, s], ventana.umbrales[s])
        for s in range(target.shape[1])
    ]
    return {
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "dias": int(dias),
        "f1": dmdc._f1_from_counts(tp, fp, fn),
        "rmse_pond": _media_finitos(rmse),
        "sesgo": _media_finitos(sesgo),
        "sesgo_picos": _media_finitos(sesgo_picos),
    }


def agregar_metricas(mediciones: list[dict]) -> dict:
    """Agrega metricas de varias ventanas (o semillas) en una fila.

    Los conteos se suman y el F1 sale de la suma; `rmse_pond`, `sesgo` y
    `sesgo_picos` son la media de los valores finitos.
    """
    claves_conteo = ("tp", "fp", "fn", "tn")
    totales = {k: int(sum(int(m.get(k) or 0) for m in mediciones)) for k in claves_conteo}
    totales["dias"] = sum(int(m.get("dias") or 0) for m in mediciones)
    totales["f1"] = dmdc._f1_from_counts(totales["tp"], totales["fp"], totales["fn"])
    for nombre in ("rmse_pond", "sesgo", "sesgo_picos"):
        totales[nombre] = _media_finitos(m.get(nombre) for m in mediciones)
    return totales


def leer_regla(
    metricas: list[dict],
    factores: tuple[float, ...] = FACTORES_REGLA,
    cortes: tuple[int, ...] = CORTES,
    fp_max: int = FP_MAX,
    min_cortes: int = MIN_CORTES,
) -> dict:
    """Lectura de D61: por factor, >= 3 de 4 cortes con `fp <= 20` y
    `sesgo_picos <= 0` (inclusivo). `cumple` exige que se cumpla en cada
    factor.
    """
    por_clave: dict[tuple[float, int], dict] = {}
    for fila in metricas:
        factor = float(fila["factor"])
        corte = int(fila["corte"])
        fp = fila.get("fp")
        sesgo_picos = fila.get("sesgo_picos")
        fp_ok = fp is not None and np.isfinite(fp) and float(fp) <= fp_max
        sesgo_ok = (
            sesgo_picos is not None
            and np.isfinite(sesgo_picos)
            and float(sesgo_picos) <= 0.0
        )
        por_clave[(factor, corte)] = {
            "corte": corte,
            "fp": fp,
            "sesgo_picos": sesgo_picos,
            "ok_fp": bool(fp_ok),
            "ok_sesgo": bool(sesgo_ok),
            "ok": bool(fp_ok and sesgo_ok),
        }
    por_factor: dict[float, dict] = {}
    for factor in factores:
        filas_corte = []
        for corte in cortes:
            item = por_clave.get((float(factor), int(corte)))
            if item is None:
                item = {
                    "corte": int(corte),
                    "fp": None,
                    "sesgo_picos": None,
                    "ok_fp": False,
                    "ok_sesgo": False,
                    "ok": False,
                }
            filas_corte.append(item)
        n_ok = sum(1 for item in filas_corte if item["ok"])
        por_factor[float(factor)] = {
            "cortes": filas_corte,
            "n_ok": int(n_ok),
            "cumple": bool(n_ok >= min_cortes),
        }
    return {
        "por_factor": por_factor,
        "cumple": bool(por_factor and all(v["cumple"] for v in por_factor.values())),
    }


def resumir_semillas(
    filas: list[dict], metricas: tuple[str, ...] = METRICAS_SEMILLAS
) -> dict[str, dict[str, float]]:
    """Media, rango, minimo y maximo entre semillas de cada metrica."""
    out: dict[str, dict[str, float]] = {}
    for nombre in metricas:
        valores = [
            float(fila[nombre])
            for fila in filas
            if fila.get(nombre) is not None and np.isfinite(fila[nombre])
        ]
        if not valores:
            out[nombre] = {
                "media": float("nan"),
                "rango": float("nan"),
                "minimo": float("nan"),
                "maximo": float("nan"),
            }
            continue
        minimo = float(min(valores))
        maximo = float(max(valores))
        out[nombre] = {
            "media": float(np.mean(valores)),
            "rango": float(maximo - minimo),
            "minimo": minimo,
            "maximo": maximo,
        }
    return out


def corte_menor_rmse_pond(filas: list[dict]) -> int | None:
    """Corte con menor `rmse_pond` finito; en empate, el menor corte."""
    validas = [
        (float(fila["rmse_pond"]), int(fila["corte"]))
        for fila in filas
        if fila.get("rmse_pond") is not None and np.isfinite(fila["rmse_pond"])
    ]
    if not validas:
        return None
    _, corte = min(validas, key=lambda item: (item[0], item[1]))
    return int(corte)
