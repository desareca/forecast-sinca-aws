"""Funciones puras del analisis local de `koopman-hp-lin` (design 10).

Reutiliza `hp_sp_analisis` (`metricas_tramo`, `filas_comunes_par`,
`agregar_metricas`) y `rho_dmdc` (`rho_valor`, `rho_por_ventana`, `zona_de`);
no toca el job ni recalcula el entrenamiento.

- `tabla_rho_linealidad`: rho por semilla, ventana y k desde
  `hp_linealidad.parquet` (valid, GEC y fuera juntos).
- `m_rho_por_semilla`: `M_rho(s)` = mediana sobre k de la mediana entre
  ventanas de rho(k).
- `rho_factor_corte`: rho de (factor, corte) = mediana de las 3 semillas.
- `leer_a1`, `leer_a2`, `leer_b`, `leer_c` y `evaluar_regla_d63`: regla de
  D63; `control_sp` verifica la referencia de `khp-mlp-sp`.
- `metricas_par`, `agregar_par`, `metricas_ensamble_par`,
  `pareado_por_celda`: pareado por factor y corte en filas comunes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import hp_sp_analisis as ha
from . import rho_dmdc as rd

CORTES = ha.CORTES
FACTORES: tuple[float, ...] = (0.2, 1.0, 5.0)
SEMILLAS: tuple[int, ...] = (0, 1, 2)
K_MEDIANA = rd.K_REGLA
MIN_CORTES = 3
TOLERANCIA_F1 = 0.03
TOLERANCIA_RMSE = 0.02
CONTROL_RHO_SP = 1.03

CAMPANA_LC = "khp-mlp-lc"
CAMPANA_SP = "khp-mlp-sp"

REQUERIDAS_LINEALIDAD = (
    "ventana",
    "tramo",
    "semilla",
    "combo",
    "corte",
    "zona",
    "variante",
    "k",
    "num_lin",
    "quieto",
    "n",
)


def combo_id(factor: float, param_r: str = "sigmoide") -> str:
    """Nombre del combo en `hp_linealidad`, p. ej. `x0.2_sigmoide`."""
    factor = float(factor)
    texto = str(int(factor)) if factor.is_integer() else f"{factor:g}"
    return f"x{texto}_{param_r}"


# --- Rho de hp_linealidad -----------------------------------------------------
def tabla_rho_linealidad(
    df: pd.DataFrame,
    combo: str,
    corte: int,
    *,
    variante: str = "aprendida",
    semillas: tuple[int, ...] = SEMILLAS,
    k_valores: tuple[int, ...] = K_MEDIANA,
    tramo: str = "valid",
    ventanas: tuple[str, ...] | list[str] | None = None,
) -> pd.DataFrame:
    """Rho por (semilla, ventana, k) de un (combo, corte), zonas juntas.

    Filtra `variante`, `tramo`, semillas y k pedidos; suma `num_lin`,
    `quieto` y `n` de GEC y fuera y calcula `rho` con `rho_dmdc`.
    """
    faltan = sorted(set(REQUERIDAS_LINEALIDAD) - set(df.columns))
    if faltan:
        raise ValueError(f"hp_linealidad sin columnas: {', '.join(faltan)}")
    semilla_col = pd.to_numeric(df["semilla"], errors="coerce")
    corte_col = pd.to_numeric(df["corte"], errors="coerce")
    k_col = pd.to_numeric(df["k"], errors="coerce")
    sel = (
        (df["variante"].astype(str) == str(variante))
        & (df["combo"].astype(str) == str(combo))
        & (corte_col == int(corte))
        & k_col.isin([int(k) for k in k_valores])
        & (df["tramo"].astype(str) == str(tramo))
        & semilla_col.isin([int(s) for s in semillas])
    )
    if ventanas is not None:
        sel &= df["ventana"].astype(str).isin([str(v) for v in ventanas])
    sub = df[sel].copy()
    columnas = ["semilla", "ventana", "k", "num", "quieto", "n"]
    if sub.empty:
        return pd.DataFrame(columns=[*columnas, "rho"])
    sub["semilla"] = pd.to_numeric(sub["semilla"]).astype(int)
    sub["k"] = pd.to_numeric(sub["k"]).astype(int)
    sub["ventana"] = sub["ventana"].astype(str)
    sumas = sub.rename(columns={"num_lin": "num"})[columnas]
    return rd.rho_por_ventana(sumas, zona=None, claves=("semilla", "ventana", "k"))


def m_rho_por_semilla(
    tabla_rho: pd.DataFrame,
    semillas: tuple[int, ...] = SEMILLAS,
    k_valores: tuple[int, ...] = K_MEDIANA,
    ventanas: tuple[str, ...] | list[str] | None = None,
) -> dict[int, float]:
    """`M_rho(s)` por semilla: mediana sobre k de la mediana entre ventanas."""
    vacio = {int(s): float("nan") for s in semillas}
    if tabla_rho is None or tabla_rho.empty or "rho" not in tabla_rho.columns:
        return vacio
    base = tabla_rho
    if ventanas is not None and "ventana" in base.columns:
        base = base[
            base["ventana"].astype(str).isin([str(v) for v in ventanas])
        ]
    sem_col = pd.to_numeric(base["semilla"], errors="coerce")
    k_col = pd.to_numeric(base["k"], errors="coerce")
    rho = pd.to_numeric(base["rho"], errors="coerce")
    out: dict[int, float] = {}
    for semilla in semillas:
        por_k: list[float] = []
        for k in k_valores:
            valores = rho[(sem_col == int(semilla)) & (k_col == int(k))]
            valores = np.asarray(valores, dtype=float)
            valores = valores[np.isfinite(valores)]
            if valores.size:
                por_k.append(float(np.median(valores)))
        out[int(semilla)] = (
            float(np.median(por_k)) if por_k else float("nan")
        )
    return out


def rho_factor_corte(
    tabla_rho: pd.DataFrame,
    semillas: tuple[int, ...] = SEMILLAS,
    k_valores: tuple[int, ...] = K_MEDIANA,
    ventanas: tuple[str, ...] | list[str] | None = None,
) -> dict:
    """Rho de (factor, corte): mediana de `M_rho(0)`, `M_rho(1)` y `M_rho(2)`."""
    por_semilla = m_rho_por_semilla(
        tabla_rho, semillas=semillas, k_valores=k_valores, ventanas=ventanas
    )
    finitos = [v for v in por_semilla.values() if np.isfinite(v)]
    return {
        "rho": float(np.median(finitos)) if finitos else float("nan"),
        "por_semilla": por_semilla,
    }


def rho_de_linealidad(
    df: pd.DataFrame,
    combo: str,
    corte: int,
    *,
    variante: str = "aprendida",
    semillas: tuple[int, ...] = SEMILLAS,
    k_valores: tuple[int, ...] = K_MEDIANA,
    tramo: str = "valid",
    ventanas: tuple[str, ...] | list[str] | None = None,
) -> dict:
    """`rho_factor_corte` leyendo directamente `hp_linealidad`."""
    tabla = tabla_rho_linealidad(
        df,
        combo,
        corte,
        variante=variante,
        semillas=semillas,
        k_valores=k_valores,
        tramo=tramo,
        ventanas=ventanas,
    )
    return rho_factor_corte(
        tabla, semillas=semillas, k_valores=k_valores, ventanas=ventanas
    )


# --- Regla D63 ----------------------------------------------------------------
def leer_a1(rho_lc: float) -> bool:
    """(a1): la elegida de `khp-mlp-lc` tiene rho < 1 (borde 1 no cumple)."""
    if rho_lc is None or not np.isfinite(rho_lc):
        return False
    return bool(float(rho_lc) < 1.0)


def leer_a2(
    rho_lc: dict[int, float],
    rho_sp: dict[int, float],
    cortes: tuple[int, ...] = CORTES,
    min_cortes: int = MIN_CORTES,
) -> bool:
    """(a2): en el factor de la elegida lc, rho lc < rho sp en >= 3 de 4."""
    n_ok = 0
    for corte in cortes:
        a = rho_lc.get(int(corte))
        b = rho_sp.get(int(corte))
        if (
            a is not None
            and b is not None
            and np.isfinite(a)
            and np.isfinite(b)
            and float(a) < float(b)
        ):
            n_ok += 1
    return bool(n_ok >= int(min_cortes))


def leer_b(f1_lc: float, f1_sp: float, tol: float = TOLERANCIA_F1) -> bool:
    """(b): `F1_lc >= F1_sp - 0,03` (borde -0,03 cumple)."""
    if (
        f1_lc is None
        or f1_sp is None
        or not np.isfinite(f1_lc)
        or not np.isfinite(f1_sp)
    ):
        return False
    return bool(float(f1_lc) >= float(f1_sp) - float(tol) - 1e-12)


def leer_c(
    rmse_lc: float, rmse_sp: float, tol: float = TOLERANCIA_RMSE
) -> bool:
    """(c): `rmse_lc <= (1 + 0,02) * rmse_sp` (borde +2 % cumple)."""
    if (
        rmse_lc is None
        or rmse_sp is None
        or not np.isfinite(rmse_lc)
        or not np.isfinite(rmse_sp)
    ):
        return False
    return bool(
        float(rmse_lc) <= (1.0 + float(tol)) * float(rmse_sp) + 1e-12
    )


def control_sp(rho_sp: float, esperado: float = CONTROL_RHO_SP) -> bool:
    """Control: la elegida de `khp-mlp-sp` da rho = 1,03 a dos decimales."""
    if rho_sp is None or not np.isfinite(rho_sp):
        return False
    return f"{float(rho_sp):.2f}" == f"{float(esperado):.2f}"


def evaluar_regla_d63(
    rho_lc: float,
    rho_lc_por_corte: dict[int, float],
    rho_sp_por_corte: dict[int, float],
    f1_lc: float,
    f1_sp: float,
    rmse_lc: float,
    rmse_sp: float,
) -> dict:
    """Lectura de D63: (a1), (a2), (b) y (c); mejora si todas."""
    a1 = leer_a1(rho_lc)
    a2 = leer_a2(rho_lc_por_corte, rho_sp_por_corte)
    b = leer_b(f1_lc, f1_sp)
    c = leer_c(rmse_lc, rmse_sp)
    return {
        "a1": bool(a1),
        "a2": bool(a2),
        "b": bool(b),
        "c": bool(c),
        "mejora": bool(a1 and a2 and b and c),
    }


# --- Pareado por factor y corte ----------------------------------------------
def _vacio() -> dict:
    return {
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "tn": 0,
        "dias": 0,
        "f1": None,
        "rmse_pond": float("nan"),
        "sesgo": float("nan"),
        "sesgo_picos": float("nan"),
    }


def ensamble_semillas(preds) -> np.ndarray | None:
    """Media de las semillas 0, 1 y 2 (para `@pre`, que no trae -1)."""
    if isinstance(preds, dict):
        arrs = [
            preds[s]
            for s in SEMILLAS
            if s in preds and preds[s] is not None
        ]
    else:
        arrs = [a for a in preds if a is not None]
    if not arrs:
        return None
    pila = np.stack([np.asarray(a, dtype=float) for a in arrs], axis=0)
    return np.mean(pila, axis=0)


def metricas_par(ventana, pred_lc, pred_sp) -> dict | None:
    """Metricas de las dos campanas en las filas comunes del par."""
    if pred_lc is None or pred_sp is None:
        return None
    comunes = ha.filas_comunes_par(pred_lc, pred_sp)
    if not comunes.any():
        return None
    return {
        "lc": ha.metricas_tramo(ventana, pred_lc, filas=comunes),
        "sp": ha.metricas_tramo(ventana, pred_sp, filas=comunes),
    }


def agregar_par(mediciones: list[dict]) -> dict:
    """Agrega metricas por ventana de las dos campanas del par."""
    if not mediciones:
        return {"lc": _vacio(), "sp": _vacio()}
    return {
        "lc": ha.agregar_metricas([m["lc"] for m in mediciones]),
        "sp": ha.agregar_metricas([m["sp"] for m in mediciones]),
    }


def metricas_par_zona(ventana, pred_lc, pred_sp, zona: str) -> dict | None:
    """Como `metricas_par`, limitado al tramo valid de una zona (GEC/fuera)."""
    if pred_lc is None or pred_sp is None:
        return None
    comunes = ha.filas_comunes_par(pred_lc, pred_sp)
    ini, fin = ventana.tramos["valid"]
    idx = ventana.index[ini : fin + 1]
    de_zona = rd.zona_de(idx) == str(zona)
    filas = comunes & de_zona
    if not filas.any():
        return None
    return {
        "lc": ha.metricas_tramo(ventana, pred_lc, filas=filas),
        "sp": ha.metricas_tramo(ventana, pred_sp, filas=filas),
    }


def metricas_ensamble_par(
    vents: dict, preds_lc: dict, preds_sp: dict
) -> dict:
    """Metricas del ensamble de cada campana en filas comunes del par.

    `vents` es `{ventana: Ventana}`; `preds_lc` y `preds_sp` mapean
    `ventana -> arreglo`.
    """
    mediciones: list[dict] = []
    for ventana, vent in vents.items():
        m = metricas_par(vent, preds_lc.get(ventana), preds_sp.get(ventana))
        if m is not None:
            mediciones.append(m)
    return agregar_par(mediciones)


def pareado_por_celda(
    vents: dict,
    preds_lc: dict,
    preds_sp: dict,
    rho_lc: dict[tuple[float, int], float],
    rho_sp: dict[tuple[float, int], float],
    factores: tuple[float, ...] = FACTORES,
    cortes: tuple[int, ...] = CORTES,
) -> pd.DataFrame:
    """Pareado por (factor, corte): rho, F1, rmse_pond y conteos.

    `preds_lc`/`preds_sp` mapean `(ventana, factor, corte) -> arreglo` del
    ensamble (misma ventana, factor y corte; filas comunes del par).
    """
    filas: list[dict] = []
    for factor in factores:
        for corte in cortes:
            mediciones: list[dict] = []
            for ventana, vent in vents.items():
                clave = (str(ventana), float(factor), int(corte))
                m = metricas_par(
                    vent, preds_lc.get(clave), preds_sp.get(clave)
                )
                if m is not None:
                    mediciones.append(m)
            agregado = agregar_par(mediciones)
            for sufijo, campana, rhos in (
                ("lc", CAMPANA_LC, rho_lc),
                ("sp", CAMPANA_SP, rho_sp),
            ):
                filas.append(
                    {
                        "factor": float(factor),
                        "corte": int(corte),
                        "campana": campana,
                        "rho": rhos.get((float(factor), int(corte))),
                        **agregado[sufijo],
                    }
                )
    columnas = [
        "factor", "corte", "campana", "rho", "tp", "fp", "fn", "tn",
        "dias", "sesgo", "sesgo_picos", "rmse_pond", "f1",
    ]
    return pd.DataFrame(filas, columns=columnas)
