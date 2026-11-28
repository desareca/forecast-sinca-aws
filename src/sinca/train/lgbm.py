"""LightGBM A y B (D19, D22).

Ajusta un modelo por ventana de la particion compartida (`partition.py`) y
predice `train` y `valid` (o `train` y `test` en la ventana del test). Las
features van sin imputar: LightGBM maneja los `NaN`.

Regla B (D19): `excluded_features` quita las features con cobertura menor que
`min_cobertura` en el tramo de ajuste del test (2024-01 a 2025-12-31 00:00),
calculada por codigo sobre todas las `FEATURE_COLUMNS`.

Busqueda (D22): `sample_configs` sortea `n_configs` configuraciones del espacio
con `seed`; `select_config` elige la de menor media de `rmse_pond` en las
ventanas valid; `window_predictions` repasa las 36 ventanas y ajusta el modelo
del test. Sin early stopping ni validacion interna.
"""
from __future__ import annotations

import itertools
import math
import os
import random

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..features.build import FEATURE_COLUMNS
from . import metrics, partition

# Una semana de filas de train: menos que eso no se ajusta.
MIN_TRAIN_ROWS = 168

# Cobertura minima de la regla B cuando el modelo no la recibe.
DEFAULT_MIN_COBERTURA = 0.5

# Espacio de busqueda (design 4, §9 de la referencia + arboles).
SPACE: dict[str, tuple] = {
    "n_estimators": (200, 500, 1000),
    "learning_rate": (0.01, 0.05, 0.1),
    "num_leaves": (31, 63, 127),
    "min_child_samples": (20, 50, 100),
    "subsample": (0.7, 0.8, 1.0),
    "colsample_bytree": (0.7, 0.8, 1.0),
    "reg_alpha": (0.0, 0.1, 1.0),
    "reg_lambda": (0.0, 0.1, 1.0),
}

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


# --- Espacio y muestreo (design 4) -------------------------------------------
def sample_configs(n_configs: int, seed: int = 0) -> list[dict]:
    """`n_configs` configuraciones distintas del espacio, con `seed`.

    Sin reposicion: se barren todas las combinaciones, se barajan con `seed` y
    se toman las primeras. No dependen de las features, asi que A y B reciben
    la misma lista con la misma semilla.
    """
    names = list(SPACE)
    combos = [
        dict(zip(names, values))
        for values in itertools.product(*(SPACE[name] for name in names))
    ]
    if n_configs > len(combos):
        raise ValueError(
            f"n_configs: {n_configs} supera el espacio ({len(combos)} configuraciones)"
        )
    random.Random(seed).shuffle(combos)
    return combos[:n_configs]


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


# --- Seleccion sobre las 36 ventanas valid ------------------------------------
def score_window(
    frame: pd.DataFrame,
    ventana: str,
    features: list[str],
    config: dict,
    pollutant: str,
    seed: int = 0,
) -> float | None:
    """`rmse_pond` de la ventana valid con una configuracion; `None` si no hay filas."""
    ranges = partition.window_ranges(ventana)
    booster = fit(frame, *ranges["train"], features, config, pollutant, seed=seed)
    if booster is None:
        return None
    y_pred = predict(frame, *ranges["valid"], features, booster)
    block = _block(frame, *ranges["valid"])
    mask = block["target"].notna() & y_pred.notna()
    if not mask.any():
        return None
    value = metrics.rmse_pond(
        block.loc[mask, "target"], y_pred[mask], metrics.icap_threshold(pollutant)
    )
    return None if math.isnan(value) else float(value)


def select_config(
    frame: pd.DataFrame,
    features: list[str],
    configs: list[dict],
    pollutant: str,
    seed: int = 0,
) -> tuple[dict, list[dict]]:
    """Configuracion de menor media de `rmse_pond` en valid, y el detalle.

    Las ventanas sin filas evaluadas no entran en la media. Empate: la primera.
    """
    rows: list[dict] = []
    for config in configs:
        values: list[float] = []
        for ventana in partition.windows():
            value = score_window(frame, ventana, features, config, pollutant, seed=seed)
            if value is not None:
                values.append(value)
        rows.append(
            {
                "config": dict(config),
                "puntaje": float(np.mean(values)) if values else None,
                "ventanas": len(values),
            }
        )

    chosen: dict | None = None
    for row in rows:
        if row["puntaje"] is None:
            continue
        if chosen is None or row["puntaje"] < chosen["puntaje"]:
            chosen = row
    if chosen is None:
        chosen = rows[0]
    return dict(chosen["config"]), rows


def window_predictions(
    frame: pd.DataFrame,
    features: list[str],
    config: dict,
    pollutant: str,
    seed: int = 0,
) -> tuple[dict[tuple[str, str], pd.Series], lgb.Booster | None]:
    """Repasa las 36 ventanas (`train` y `valid`) y ajusta el modelo del test.

    El test predice `train` y `test`; `ref` lo recorta el runner. Devuelve
    tambien el booster del test (para la importancia de variables).
    """
    predictions: dict[tuple[str, str], pd.Series] = {}
    for ventana in partition.windows():
        ranges = partition.window_ranges(ventana)
        booster = fit(frame, *ranges["train"], features, config, pollutant, seed=seed)
        for tramo in ("train", "valid"):
            predictions[(ventana, tramo)] = predict(
                frame, *ranges[tramo], features, booster
            )

    ranges = partition.window_ranges(partition.TEST_WINDOW)
    booster = fit(frame, *ranges["train"], features, config, pollutant, seed=seed)
    for tramo in ("train", "test"):
        predictions[(partition.TEST_WINDOW, tramo)] = predict(
            frame, *ranges[tramo], features, booster
        )
    return predictions, booster


# --- Modelos -----------------------------------------------------------------
def _importance(booster: lgb.Booster | None, features: list[str]) -> dict[str, float]:
    """Importancia `gain` de cada feature usada (vacia sin modelo)."""
    if booster is None:
        return {}
    gains = booster.feature_importance(importance_type="gain")
    return {name: float(gain) for name, gain in zip(features, gains)}


def _model(
    frame: pd.DataFrame,
    params: dict,
    pollutant: str,
    min_cobertura: float | None,
) -> tuple[dict[tuple[str, str], pd.Series], dict]:
    """Busqueda, repaso de las ventanas, modelo del test y diagnostico."""
    n_configs = int(params.get("n_configs", 20))
    seed = int(params.get("seed", 0))

    ini, fin = partition.window_ranges(partition.TEST_WINDOW)["train"]
    coverage = feature_coverage(frame, ini, fin)
    excluded = (
        [name for name in FEATURE_COLUMNS if coverage[name] < min_cobertura]
        if min_cobertura is not None
        else []
    )
    features = used_features(excluded)

    chosen, rows = select_config(
        frame, features, sample_configs(n_configs, seed=seed), pollutant, seed=seed
    )
    predictions, booster = window_predictions(frame, features, chosen, pollutant, seed=seed)

    diagnostic = {
        "features_usadas": features,
        "features_excluidas": excluded,
        "cobertura": {name: round(coverage[name], 4) for name in FEATURE_COLUMNS},
        "configs": rows,
        "elegida": chosen,
        "importancia": _importance(booster, features),
    }
    return predictions, diagnostic


def model_a(frame, table, params, pollutant):
    """LightGBM A: todas las `FEATURE_COLUMNS` (D19/D22)."""
    return _model(frame, params, pollutant, min_cobertura=None)


def model_b(frame, table, params, pollutant):
    """LightGBM B: A sin las features con cobertura < `min_cobertura`."""
    cobertura = params.get("min_cobertura", DEFAULT_MIN_COBERTURA)
    return _model(frame, params, pollutant, min_cobertura=float(cobertura))

