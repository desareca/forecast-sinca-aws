"""Funciones puras del analisis local de `koopman-ridge` (D64, design 13).

Reutiliza `hp_sp_analisis` (`filas_comunes_par`, `metricas_tramo`,
`agregar_metricas`), `hp_lin_analisis` (`combo_id`, `tabla_rho_linealidad`,
`ensamble_semillas`) y `dmdc.choose_elegida`; no toca el job ni recalcula el
entrenamiento.

- `elegida_campana`: elegida de cada campana por `dmdc.choose_elegida`.
- `pre_referencia`: referencia `@pre` como media de las semillas 0, 1 y 2.
- `filas_comunes`, `metricas_en_comunes`, `agregar_por_campana`: filas
  comunes de varias campanas y metricas agregadas.
- `evaluar_regla`: regla (i) / (ii) de D64 en valid.
- `brecha_corte`, `rho_k24`, `pareado_a_lc` y `control_pre`: informados.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import dmd, dmdc
from . import hp_lin_analisis as hl
from . import hp_sp_analisis as ha

CAMPANAS: tuple[str, ...] = (
    "khp-rid-a",
    "khp-rid-b",
    "khp-rid-c",
    "khp-rid-d",
)
CAMPANA_A = "khp-rid-a"
REFERENCIA = "khp-mlp-lc"
CAMPANA_DMDC = "dmda-meteo-cal-sin-pesos"
CORTES: tuple[int, ...] = (5, 10, 15, 30)
FACTORES: tuple[float, ...] = (1.0, 5.0)
SEMILLAS: tuple[int, ...] = (0, 1, 2)
CORTES_PAR: tuple[int, ...] = (15, 30)
TOLERANCIA_F1 = 0.03
TOLERANCIA_RMSE = 0.02
CONTROL_PRE_F1 = 0.77
CONTROL_PRE_RMSE = 18.59
K_RHO = 24
TOLERANCIA_PRE_A = 1e-5

COLUMNAS_METRICAS: tuple[str, ...] = (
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


def combo_id(factor: float, param_r: str = "sigmoide") -> str:
    """Nombre del combo en `hp_predicciones` (`x5_sigmoide`)."""
    return hl.combo_id(factor, param_r)


# --- Elegida por campana ------------------------------------------------------
def _campos_fila(fila: dict) -> tuple[float, str, int]:
    """Factor, `param_r` y corte de una fila de `configs.json`."""
    combo = fila.get("combo") or {}
    factor = fila.get("w_lin_factor", combo.get("w_lin_factor"))
    param_r = fila.get("param_r", combo.get("param_r"))
    corte = fila.get("corte")
    if factor is None or param_r is None or corte is None:
        raise ValueError(f"fila de configuracion incompleta: {fila!r}")
    return float(factor), str(param_r), int(corte)


def elegida_campana(filas: list[dict], tolerancia: float = 0.02) -> dict:
    """Elegida de una campana con `dmdc.choose_elegida` (D59/D61/D64).

    Copia las filas para no mutar las de entrada; devuelve el indice, el combo
    (`x5_sigmoide`), el corte, las metricas de la fila y la fila elegida.
    """
    if not filas:
        raise ValueError("sin filas de configuracion")
    copia: list[dict] = []
    for fila in filas:
        factor, param_r, corte = _campos_fila(fila)
        nueva = dict(fila)
        nueva.update(
            {"w_lin_factor": factor, "param_r": param_r, "corte": corte}
        )
        copia.append(nueva)
    indice = dmdc.choose_elegida(copia, tolerancia)
    fila = copia[indice]
    factor = float(fila["w_lin_factor"])
    param_r = str(fila["param_r"])
    return {
        "indice": int(indice),
        "factor": factor,
        "param_r": param_r,
        "corte": int(fila["corte"]),
        "combo": combo_id(factor, param_r),
        "puntaje": fila.get("puntaje"),
        "f1": fila.get("f1"),
        "test_rmse_pond": fila.get("test_rmse_pond"),
        "test_f1": fila.get("test_f1"),
        "fila": fila,
    }


# --- Referencia @pre y filas comunes -----------------------------------------
def pre_referencia(preds) -> np.ndarray | None:
    """`@pre` de referencia: media de las semillas 0, 1 y 2 (ignora -1)."""
    if isinstance(preds, dict):
        seleccion = {}
        for semilla in SEMILLAS:
            valor = preds.get(int(semilla), preds.get(str(semilla)))
            if valor is not None:
                seleccion[int(semilla)] = valor
        return hl.ensamble_semillas(seleccion)
    return hl.ensamble_semillas(preds)


def filas_comunes(predicciones) -> np.ndarray:
    """Filas con prediccion finita en las 6 series de todas las predicciones."""
    return dmd.common_rows(list(predicciones))


def metricas_en_comunes(
    ventana,
    predicciones: dict[str, np.ndarray | None],
    tramo: str = "valid",
    filas=None,
) -> dict[str, dict | None]:
    """Metricas de cada campana en las filas comunes de todas (por ventana)."""
    if not any(pred is not None for pred in predicciones.values()):
        return {nombre: None for nombre in predicciones}
    comunes = filas_comunes(predicciones.values())
    if filas is not None:
        comunes = comunes & np.asarray(filas, dtype=bool)
    salida: dict[str, dict | None] = {}
    for nombre, pred in predicciones.items():
        if pred is None:
            salida[nombre] = None
            continue
        salida[nombre] = ha.metricas_tramo(
            ventana, pred, filas=comunes, tramo=tramo
        )
    return salida


def agregar_por_campana(
    mediciones: dict[str, list[dict]],
) -> dict[str, dict]:
    """Agrega por campana las metricas de sus ventanas (o semillas)."""
    salida: dict[str, dict] = {}
    for nombre, filas in mediciones.items():
        salida[nombre] = ha.agregar_metricas(list(filas))
    return salida


# --- Regla D64 ---------------------------------------------------------------
def _fin(*valores) -> bool:
    return all(
        valor is not None and np.isfinite(float(valor)) for valor in valores
    )


def cumple_i(
    rmse,
    f1,
    ref_rmse,
    ref_f1,
    tol_f1: float = TOLERANCIA_F1,
    tol_rmse: float = TOLERANCIA_RMSE,
) -> bool:
    """(i): `rmse < (1 - 2 %) * ref` (estricto) y `F1 >= ref - 0,03`."""
    if not _fin(rmse, f1, ref_rmse, ref_f1):
        return False
    umbral = (1.0 - float(tol_rmse)) * float(ref_rmse)
    f1_min = float(ref_f1) - float(tol_f1)
    return bool(
        float(rmse) < umbral - 1e-12
        and float(f1) >= f1_min - 1e-12
    )


def cumple_ii(
    rmse,
    f1,
    ref_rmse,
    ref_f1,
    tol_f1: float = TOLERANCIA_F1,
    tol_rmse: float = TOLERANCIA_RMSE,
) -> bool:
    """(ii): `F1 >= ref + 0,03` y `rmse <= 1,02 * ref` (inclusivo)."""
    if not _fin(rmse, f1, ref_rmse, ref_f1):
        return False
    rmse_max = (1.0 + float(tol_rmse)) * float(ref_rmse)
    f1_min = float(ref_f1) + float(tol_f1)
    return bool(
        float(f1) >= f1_min - 1e-12
        and float(rmse) <= rmse_max + 1e-12
    )


def evaluar_regla(
    rmse,
    f1,
    ref_rmse,
    ref_f1,
    tol_f1: float = TOLERANCIA_F1,
    tol_rmse: float = TOLERANCIA_RMSE,
) -> dict:
    """Regla D64: (i) o (ii) cuentan como mejora."""
    i = cumple_i(rmse, f1, ref_rmse, ref_f1, tol_f1, tol_rmse)
    ii = cumple_ii(rmse, f1, ref_rmse, ref_f1, tol_f1, tol_rmse)
    return {"i": bool(i), "ii": bool(ii), "mejora": bool(i or ii)}


def veredicto(regla: dict) -> str:
    """Texto corto del veredicto de `evaluar_regla`."""
    if regla.get("i") and regla.get("ii"):
        return "i y ii"
    if regla.get("i"):
        return "i"
    if regla.get("ii"):
        return "ii"
    return "no"


def control_pre(
    f1,
    rmse,
    esperado_f1: float = CONTROL_PRE_F1,
    esperado_rmse: float = CONTROL_PRE_RMSE,
) -> bool:
    """Control `@pre` de `khp-mlp-lc`: F1 0,77 y `rmse_pond` 18,59."""
    if not _fin(f1, rmse):
        return False
    return (
        f"{float(f1):.2f}" == f"{float(esperado_f1):.2f}"
        and f"{float(rmse):.2f}" == f"{float(esperado_rmse):.2f}"
    )


# --- Informados ---------------------------------------------------------------
def brecha_corte(
    df: pd.DataFrame,
    combo: str,
    corte: int,
    tramo: str = "valid",
    semillas: tuple[int, ...] = SEMILLAS,
) -> dict:
    """Mediana de `rmse_train` y `rmse_eval` por corte y su cociente."""
    vacio = {
        "corte": int(corte),
        "tramo": str(tramo),
        "rmse_train": float("nan"),
        "rmse_eval": float("nan"),
        "cociente": float("nan"),
        "n": 0,
    }
    if df is None or len(df) == 0:
        return vacio
    corte_col = pd.to_numeric(df["corte"], errors="coerce")
    semilla_col = pd.to_numeric(df["semilla"], errors="coerce")
    mask = (
        (df["combo"].astype(str) == str(combo))
        & (corte_col == int(corte))
        & (df["tramo"].astype(str) == str(tramo))
        & semilla_col.isin([int(s) for s in semillas])
    )
    sub = df[mask]
    train = pd.to_numeric(sub["rmse_train"], errors="coerce").dropna()
    evalu = pd.to_numeric(sub["rmse_eval"], errors="coerce").dropna()
    if train.empty or evalu.empty:
        return vacio
    med_train = float(train.median())
    med_eval = float(evalu.median())
    cociente = (
        float(med_eval / med_train) if med_train != 0 else float("nan")
    )
    return {
        "corte": int(corte),
        "tramo": str(tramo),
        "rmse_train": med_train,
        "rmse_eval": med_eval,
        "cociente": cociente,
        "n": int(len(sub)),
    }


def brecha_por_corte(
    df: pd.DataFrame,
    combo: str,
    cortes: tuple[int, ...] = CORTES,
    tramo: str = "valid",
    semillas: tuple[int, ...] = SEMILLAS,
) -> list[dict]:
    """`brecha_corte` para cada corte pedido."""
    return [
        brecha_corte(df, combo, corte, tramo=tramo, semillas=semillas)
        for corte in cortes
    ]


def rho_k24(
    linealidad: pd.DataFrame,
    combo: str,
    corte: int,
    semillas: tuple[int, ...] = SEMILLAS,
    k: int = K_RHO,
) -> float:
    """ρ a `k = 24` (mediana de ventanas y semillas, GEC y fuera juntos)."""
    if linealidad is None or len(linealidad) == 0:
        return float("nan")
    tabla = hl.tabla_rho_linealidad(
        linealidad,
        combo,
        corte,
        variante="aprendida",
        semillas=semillas,
        k_valores=(int(k),),
        tramo="valid",
    )
    if tabla is None or tabla.empty or "rho" not in tabla.columns:
        return float("nan")
    valores = pd.to_numeric(tabla["rho"], errors="coerce").to_numpy(dtype=float)
    finitos = valores[np.isfinite(valores)]
    return float(np.median(finitos)) if finitos.size else float("nan")


def pareado_a_lc(
    vents: dict,
    preds_a: dict,
    preds_lc: dict,
    factores: tuple[float, ...] = FACTORES,
    cortes: tuple[int, ...] = CORTES_PAR,
) -> pd.DataFrame:
    """Pareado de `khp-rid-a` contra `khp-mlp-lc` por (factor, corte).

    `preds_a` y `preds_lc` mapean `(ventana, factor, corte) -> arreglo` del
    ensamble; se comparan en filas comunes por ventana y se agregan.
    """
    filas: list[dict] = []
    for factor in factores:
        for corte in cortes:
            med_a: list[dict] = []
            med_lc: list[dict] = []
            for ventana, vent in vents.items():
                clave = (str(ventana), float(factor), int(corte))
                pa = preds_a.get(clave)
                pl = preds_lc.get(clave)
                if pa is None or pl is None:
                    continue
                comunes = ha.filas_comunes_par(pa, pl)
                if not comunes.any():
                    continue
                med_a.append(ha.metricas_tramo(vent, pa, filas=comunes))
                med_lc.append(ha.metricas_tramo(vent, pl, filas=comunes))
            agg_a = ha.agregar_metricas(med_a)
            agg_lc = ha.agregar_metricas(med_lc)
            for campana, agregado in (
                (CAMPANA_A, agg_a),
                (REFERENCIA, agg_lc),
            ):
                filas.append(
                    {
                        "factor": float(factor),
                        "corte": int(corte),
                        "campana": campana,
                        **{col: agregado.get(col) for col in COLUMNAS_METRICAS},
                    }
                )
    columnas = ["factor", "corte", "campana", *COLUMNAS_METRICAS]
    return pd.DataFrame(filas, columns=columnas)


def diferencia_max(a, b) -> float | None:
    """Maxima diferencia absoluta en celdas finitas de ambas predicciones."""
    if a is None or b is None:
        return None
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if arr_a.shape != arr_b.shape:
        return None
    ok = np.isfinite(arr_a) & np.isfinite(arr_b)
    if not ok.any():
        return None
    return float(np.max(np.abs(arr_a[ok] - arr_b[ok])))
