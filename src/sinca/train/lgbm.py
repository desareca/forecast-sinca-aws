"""LightGBM A y B (D19, D22).

Ajusta un modelo por ventana de la particion compartida (`partition.py`) y
predice `train` y `valid` (o `train` y `test` en la ventana del test). Las
features van sin imputar: LightGBM maneja los `NaN`.

Regla B (D19): `excluded_features` quita las features con cobertura menor que
`min_cobertura` en el tramo de ajuste del test (2024-01 a 2025-12-31 00:00),
calculada por codigo sobre todas las `FEATURE_COLUMNS`.
"""
from __future__ import annotations

import os

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..features.build import FEATURE_COLUMNS
from . import metrics

# Una semana de filas de train: menos que eso no se ajusta.
MIN_TRAIN_ROWS = 168

# Configuracion fija de `lgb.train` (design 4); el resto sale del muestreo.
FIXED_PARAMS: dict = {
    "objective": "regression",
    "bagging_freq": 1,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
}

# Nombres del espacio (design 4) -> nombres de `lgb.train`.
LGB_NAMES: dict[str, str] = {
    "n_estimators": "num_boost_round",
    "num_leaves": "num_leaves",
    "min_child_samples": "min_data_in_leaf",
    "subsample": "bagging_fraction",
    "colsample_bytree": "feature_fraction",
    "reg_alpha": "lambda_l1",
    "reg_lambda": "lambda_l2",
    "learning_rate": "learning_rate",
}


# --- Features (regla B) ------------------------------------------------------
def feature_coverage(
    frame: pd.DataFrame,
    ini: pd.Timestamp,
    fin: pd.Timestamp,
    features: tuple[str, ...] = FEATURE_COLUMNS,
) -> dict[str, float]:
    """Fraccion de filas con dato de cada feature entre `ini` y `fin`.

    Cuenta todas las filas del rango (no solo las de target) y una columna
    ausente del frame queda con cobertura 0.
    """
    block = frame.loc[(frame.index >= ini) & (frame.index <= fin)]
    total = len(block)
    coverage: dict[str, float] = {}
    for name in features:
        if total == 0 or name not in block.columns:
            coverage[name] = 0.0
            continue
        coverage[name] = float(block[name].notna().sum()) / total
    return coverage


def excluded_features(
    frame: pd.DataFrame,
    ini: pd.Timestamp,
    fin: pd.Timestamp,
    min_cobertura: float,
) -> tuple[list[str], dict[str, float]]:
    """Features con cobertura menor que `min_cobertura`, con la de todas."""
    coverage = feature_coverage(frame, ini, fin)
    excluded = [name for name in FEATURE_COLUMNS if coverage[name] < min_cobertura]
    return excluded, coverage


def used_features(excluded: list[str]) -> list[str]:
    """`FEATURE_COLUMNS` menos las excluidas, en el orden original."""
    return [name for name in FEATURE_COLUMNS if name not in set(excluded)]


# --- Ajuste de una ventana ---------------------------------------------------
def _block(frame: pd.DataFrame, ini: pd.Timestamp, fin: pd.Timestamp) -> pd.DataFrame:
    return frame.loc[(frame.index >= ini) & (frame.index <= fin)]


def lgb_params(config: dict, seed: int) -> dict:
    """Parametros de `lgb.train` (sin `num_boost_round`) de una configuracion."""
    params = dict(FIXED_PARAMS)
    for name, value in config.items():
        if name == "n_estimators":
            continue
        params[LGB_NAMES[name]] = value
    params["seed"] = seed
    params["num_threads"] = os.cpu_count() or 1
    return params


def fit(
    frame: pd.DataFrame,
    ini: pd.Timestamp,
    fin: pd.Timestamp,
    features: list[str],
    config: dict,
    pollutant: str,
    seed: int = 0,
) -> lgb.Booster | None:
    """Ajusta una ventana sobre todo su train; `None` si tiene pocas filas.

    Sin validacion interna ni early stopping: entrena exactamente
    `n_estimators` arboles. Pesos `w` de `rmse_pond`.
    """
    train = _block(frame, ini, fin).dropna(subset=["target"])
    if len(train) < MIN_TRAIN_ROWS:
        return None
    umbral = metrics.icap_threshold(pollutant)
    weight = metrics.weights(train["target"].to_numpy(), umbral)
    dataset = lgb.Dataset(
        train[features],
        label=train["target"].to_numpy(),
        weight=weight,
        free_raw_data=False,
    )
    return lgb.train(
        lgb_params(config, seed=seed),
        dataset,
        num_boost_round=int(config["n_estimators"]),
    )


def predict(
    frame: pd.DataFrame,
    ini: pd.Timestamp,
    fin: pd.Timestamp,
    features: list[str],
    booster: lgb.Booster | None,
) -> pd.Series:
    """Prediccion del rango; sin booster, todo `NaN` (tramo no evaluado)."""
    block = _block(frame, ini, fin)
    if booster is None:
        return pd.Series(np.nan, index=block.index, name="y_pred")
    values = booster.predict(block[features])
    return pd.Series(values, index=block.index, name="y_pred")


# --- Modelos (se completan con la busqueda, tramo 3) -------------------------
def model_a(frame, table, params, pollutant):
    raise NotImplementedError("lightgbm_a: pendiente la busqueda (tramo 3)")


def model_b(frame, table, params, pollutant):
    raise NotImplementedError("lightgbm_b: pendiente la busqueda (tramo 3)")
