"""Tests de LightGBM A y B (`sinca.train.lgbm`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.features.build import FEATURE_COLUMNS
from sinca.train import lgbm, partition

TZ = "America/Santiago"

CONFIG = {
    "n_estimators": 20,
    "learning_rate": 0.1,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "reg_alpha": 0.0,
    "reg_lambda": 0.0,
}


# --- Features (regla B) ------------------------------------------------------
def _coverage_frame() -> tuple[pd.DataFrame, pd.Timestamp, pd.Timestamp]:
    """Frame con todas las features y coberturas conocidas en el ajuste del test."""
    index = pd.date_range("2023-01-01", "2026-12-31 23:00", freq="h", tz=TZ)
    frame = pd.DataFrame(1.0, index=index, columns=list(FEATURE_COLUMNS))
    ini, fin = partition.window_ranges("test")["train"]
    inside = np.flatnonzero((index >= ini) & (index <= fin))

    frame.loc[:, "lag_1h"] = np.nan
    frame.iloc[inside, frame.columns.get_loc("lag_24h")] = np.nan
    frame.iloc[inside[: int(len(inside) * 0.1)], frame.columns.get_loc("lag_24h")] = 1.0
    frame.iloc[inside, frame.columns.get_loc("lag_48h")] = np.nan
    frame.iloc[inside[: int(len(inside) * 0.75)], frame.columns.get_loc("lag_48h")] = 1.0
    # Solo hay dato fuera del periodo de ajuste del test: cobertura 0.
    frame.loc[:, "met_temp_lag24"] = np.nan
    frame.iloc[: inside[0], frame.columns.get_loc("met_temp_lag24")] = 1.0
    frame.iloc[inside[-1] + 1 :, frame.columns.get_loc("met_temp_lag24")] = 1.0
    return frame, ini, fin


def test_coberturas_y_exclusion():
    frame, ini, fin = _coverage_frame()

    excluded, coverage = lgbm.excluded_features(frame, ini, fin, 0.5)

    assert set(excluded) == {"lag_1h", "lag_24h", "met_temp_lag24"}
    assert set(coverage) == set(FEATURE_COLUMNS)
    assert coverage["lag_1h"] == 0.0
    assert coverage["met_temp_lag24"] == 0.0
    assert coverage["lag_24h"] == pytest.approx(0.1, abs=1e-3)
    assert coverage["lag_48h"] == pytest.approx(0.75, abs=1e-3)
    assert coverage["is_holiday"] == 1.0


def test_features_usadas_respeta_el_orden():
    assert lgbm.used_features(["lag_1h", "blh"]) == [
        name for name in FEATURE_COLUMNS if name not in {"lag_1h", "blh"}
    ]


# --- Ajuste de una ventana ---------------------------------------------------
def _fit_frame(days: int = 60) -> pd.DataFrame:
    """Frame sintetico con target funcion de las features."""
    index = pd.date_range("2024-01-01", periods=days * 24, freq="h", tz=TZ)
    h = np.arange(len(index), dtype=float)
    frame = pd.DataFrame(
        {
            name: np.sin(2 * np.pi * h / 24.0 + i / 3.0)
            for i, name in enumerate(FEATURE_COLUMNS)
        },
        index=index,
    )
    frame["target"] = 10.0 + 2.0 * frame["lag_1h"]
    frame["value"] = frame["target"]
    return frame


def _ranges(frame: pd.DataFrame) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    train_fin = frame.index[40 * 24 - 1]
    valid_ini = frame.index[40 * 24]
    return frame.index[0], train_fin, valid_ini


def test_dos_ajustes_iguales_predicen_igual():
    frame = _fit_frame()
    ini, fin, _ = _ranges(frame)
    features = list(FEATURE_COLUMNS)

    first = lgbm.fit(frame, ini, fin, features, CONFIG, "pm25")
    second = lgbm.fit(frame, ini, fin, features, CONFIG, "pm25")

    pred_first = lgbm.predict(frame, ini, fin, features, first)
    pred_second = lgbm.predict(frame, ini, fin, features, second)
    assert np.array_equal(pred_first.to_numpy(), pred_second.to_numpy())
    assert pred_first.notna().all()


def test_el_ajuste_no_usa_filas_de_valid():
    frame = _fit_frame()
    ini, fin, valid_ini = _ranges(frame)
    features = list(FEATURE_COLUMNS)
    baseline = lgbm.fit(frame, ini, fin, features, CONFIG, "pm25")

    altered = frame.copy()
    altered.loc[altered.index >= valid_ini, "target"] = 1e6
    candidate = lgbm.fit(altered, ini, fin, features, CONFIG, "pm25")

    pred_baseline = lgbm.predict(frame, ini, fin, features, baseline)
    pred_candidate = lgbm.predict(altered, ini, fin, features, candidate)
    assert np.array_equal(pred_baseline.to_numpy(), pred_candidate.to_numpy())


def test_ventana_muy_corta_no_predice():
    frame = _fit_frame()
    ini = frame.index[0]
    short_fin = frame.index[100]

    assert lgbm.fit(frame, ini, short_fin, list(FEATURE_COLUMNS), CONFIG, "pm25") is None
    prediction = lgbm.predict(frame, ini, short_fin, list(FEATURE_COLUMNS), None)
    assert prediction.isna().all()
    assert len(prediction) == 101


def test_menos_de_168_filas_tras_quitar_target_nulo():
    frame = _fit_frame()
    ini, fin, _ = _ranges(frame)
    frame.loc[frame.index[10:], "target"] = np.nan

    assert lgbm.fit(frame, ini, fin, list(FEATURE_COLUMNS), CONFIG, "pm25") is None


# --- Espacio y muestreo ------------------------------------------------------
def test_configuraciones_distintas_y_reproducibles():
    first = lgbm.sample_configs(20, seed=0)
    second = lgbm.sample_configs(20, seed=0)

    assert first == second
    assert len(first) == 20
    assert len({tuple(sorted(item.items())) for item in first}) == 20
    for item in first:
        assert set(item) == set(lgbm.SPACE)
        for name, value in item.items():
            assert value in lgbm.SPACE[name]


def test_otra_semilla_cambia_la_lista():
    assert lgbm.sample_configs(20, seed=0) != lgbm.sample_configs(20, seed=1)


def test_muestreo_no_depende_de_las_features():
    assert lgbm.sample_configs(5, seed=3) == lgbm.sample_configs(5, seed=3)


def test_n_configs_mayor_que_el_espacio():
    with pytest.raises(ValueError, match="n_configs"):
        lgbm.sample_configs(10_000, seed=0)


# --- Seleccion ---------------------------------------------------------------
class _FakeBooster:
    """Booster de prueba: predice un valor fijo y devuelve importancias fijas."""

    def __init__(self, value: float = 0.0, gains=None):
        self.value = value
        self.gains = gains

    def predict(self, block):
        return np.full(len(block), self.value)

    def feature_importance(self, importance_type="gain"):
        return np.asarray(self.gains if self.gains is not None else [], dtype=float)


def _long_frame() -> pd.DataFrame:
    index = pd.date_range("2021-01-01", "2026-11-22 23:00", freq="h", tz=TZ)
    return pd.DataFrame({"target": 0.0, "value": 0.0, "lag_1h": 0.0}, index=index)


def test_seleccion_elige_el_menor_y_salta_ventanas_sin_filas(monkeypatch):
    frame = _long_frame()
    # Ventana sin target en valid: no entra en la media.
    empty = partition.window_ranges("2023-01")["valid"]
    frame.loc[(frame.index >= empty[0]) & (frame.index <= empty[1]), "target"] = np.nan
    # Ventana con train corto: `fit` no devuelve modelo.
    no_fit = partition.window_ranges("2024-02")["train"]

    def fake_fit(frame, ini, fin, features, config, pollutant, seed=0):
        if ini == no_fit[0]:
            return None
        return _FakeBooster(value=float(config["n_estimators"]))

    monkeypatch.setattr(lgbm, "fit", fake_fit)
    configs = [{"n_estimators": 1}, {"n_estimators": 2}]

    chosen, rows = lgbm.select_config(frame, ["lag_1h"], configs, "pm25")

    assert chosen == configs[0]
    assert rows[0]["puntaje"] == pytest.approx(1.0)
    assert rows[1]["puntaje"] == pytest.approx(2.0)
    assert rows[0]["ventanas"] == 34  # 36 menos la vacia y la sin ajuste
    assert rows[0]["config"] == configs[0]


def test_el_modelo_del_test_no_usa_filas_de_2026(monkeypatch):
    frame = _long_frame()
    calls = []

    def fake_fit(frame, ini, fin, features, config, pollutant, seed=0):
        calls.append((ini, fin))
        return _FakeBooster()

    monkeypatch.setattr(lgbm, "fit", fake_fit)

    predictions, booster = lgbm.window_predictions(
        frame, ["lag_1h"], {"n_estimators": 1}, "pm25"
    )

    test_train = partition.window_ranges("test")["train"]
    assert calls[-1] == test_train
    assert test_train[0] == pd.Timestamp("2024-01-01 00:00", tz=TZ)
    assert test_train[1] < pd.Timestamp("2026-01-01", tz=TZ)
    assert set(predictions) == {
        (ventana, tramo)
        for ventana in partition.windows()
        for tramo in ("train", "valid")
    } | {("test", "train"), ("test", "test")}
    assert booster is not None


# --- Diagnostico -------------------------------------------------------------
def _full_frame() -> pd.DataFrame:
    frame = _long_frame()
    for name in FEATURE_COLUMNS:
        frame[name] = 1.0
    frame["met_glob_lag24"] = np.nan
    return frame


def _patch_fit(monkeypatch):
    def fake_fit(frame, ini, fin, features, config, pollutant, seed=0):
        return _FakeBooster(gains=np.arange(len(features), dtype=float))

    monkeypatch.setattr(lgbm, "fit", fake_fit)


def test_diagnostico_de_a(monkeypatch):
    frame = _full_frame()
    _patch_fit(monkeypatch)

    predictions, diagnostic = lgbm.model_a(
        frame, partition.partition_table(), {"n_configs": 2, "seed": 0}, "pm25"
    )

    assert diagnostic["features_usadas"] == list(FEATURE_COLUMNS)
    assert diagnostic["features_excluidas"] == []
    assert set(diagnostic["cobertura"]) == set(FEATURE_COLUMNS)
    assert diagnostic["cobertura"]["met_glob_lag24"] == 0.0
    assert len(diagnostic["configs"]) == 2
    assert all("config" in row and "puntaje" in row for row in diagnostic["configs"])
    assert diagnostic["elegida"] == diagnostic["configs"][0]["config"]
    assert set(diagnostic["importancia"]) == set(FEATURE_COLUMNS)
    assert len(predictions) == 2 * len(partition.windows()) + 2


def test_diagnostico_de_b_excluye_la_feature_sin_datos(monkeypatch):
    frame = _full_frame()
    _patch_fit(monkeypatch)

    _, diagnostic = lgbm.model_b(
        frame,
        partition.partition_table(),
        {"n_configs": 2, "seed": 0, "min_cobertura": 0.5},
        "pm25",
    )

    assert diagnostic["features_excluidas"] == ["met_glob_lag24"]
    assert "met_glob_lag24" not in diagnostic["features_usadas"]
    assert len(diagnostic["importancia"]) == len(diagnostic["features_usadas"])
