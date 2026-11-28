"""Integracion de LightGBM A y B sobre `validated/` sintetico (tramo 3).

Cubre la salida del runner completa: 36 ventanas con `train` y `valid`, `test`
y `ref`, la busqueda con `n_configs = 2` y la exclusion de B. El espacio se
achica para que el test corra rapido; no cambia el circuito.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from sinca.ingest.store import Store, write_open_meteo, write_sinca
from sinca.train import lgbm, partition, runner

TZ = "America/Santiago"
CAMPANA = "lgbm-20260101-0000"
SERIE = "pm25-nie"
ESTACION = "Nielol"
EXCLUIDA = "met_glob_lag24"

SMALL_SPACE = {
    "n_estimators": (5, 10),
    "learning_rate": (0.1,),
    "num_leaves": (8,),
    "min_child_samples": (20,),
    "subsample": (1.0,),
    "colsample_bytree": (1.0,),
    "reg_alpha": (0.0,),
    "reg_lambda": (0.0,),
}


@pytest.fixture(scope="module")
def validated(tmp_path_factory) -> object:
    """`validated/` sintetico 2021-01 a 2026-11, sin `glob` en la estacion."""
    root = tmp_path_factory.mktemp("lgbm-runner")
    index = pd.date_range("2021-01-01", "2026-11-22 23:00", freq="h", tz=TZ)
    h = np.arange(len(index), dtype=float)
    sinca = pd.DataFrame(
        {
            "timestamp": index,
            "estacion": ESTACION,
            "pm25": (
                20.0
                + 8.0 * np.sin(2 * np.pi * h / 24.0)
                + 6.0 * np.sin(2 * np.pi * h / (24.0 * 365.25))
                + 25.0 * (np.sin(2 * np.pi * h / (24.0 * 7.0)) > 0.9)
            ),
            "temp": 10.0 + 6.0 * np.sin(2 * np.pi * h / 24.0 - 0.8),
            "rhum": 70.0 + 10.0 * np.sin(2 * np.pi * h / 24.0 + 1.1),
            "pres": 1005.0 + 3.0 * np.cos(2 * np.pi * h / 24.0),
            "wspd": 2.0 + np.sin(2 * np.pi * h / 24.0 + 0.3),
        }
    )
    store = Store(str(root / "data"))
    write_sinca(store, "validated", sinca)
    open_meteo = pd.DataFrame(
        {
            "timestamp": index,
            "boundary_layer_height": 300.0 + 200.0 * np.sin(2 * np.pi * h / 24.0),
        }
    )
    write_open_meteo(store, "validated", open_meteo)
    return root


def _campaign(root, modelo: str, params: dict) -> str:
    store = Store(str(root))
    store.write_parquet(runner.PARTITION_FILE, partition.partition_table())
    doc = {
        "campana": CAMPANA,
        "modelo": modelo,
        "params": params,
        "series": [SERIE],
        "image_tag": "test",
    }
    path = root / f"campaign-{modelo}.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


def _run(root, modelo: str, params: dict) -> dict:
    campaign = _campaign(root, modelo, params)
    out = root / "out" / modelo
    code = runner.main(
        [
            "--data", str(root / "data"),
            "--out", str(out),
            "--campaign", campaign,
            "--run", SERIE,
        ]
    )
    assert code == 0
    folder = out / "training" / CAMPANA / SERIE
    return {
        "params": json.loads((folder / runner.PARAMS_FILE).read_text(encoding="utf-8")),
        "metrics": json.loads((folder / runner.METRICS_FILE).read_text(encoding="utf-8")),
        "diagnostico": json.loads(
            (folder / runner.DIAGNOSTIC_FILE).read_text(encoding="utf-8")
        ),
        "predictions": pd.read_parquet(folder / runner.PREDICTIONS_FILE),
    }


def _assert_salida(result: dict) -> None:
    # 6 metricas en cada tramo: 36 ventanas (train y valid) y test (train, test, ref).
    rows = result["metrics"]["metricas"]
    metricas = {"rmse", "rmse_pond", "mae", "sesgo", "rmse_picos", "sesgo_picos"}
    expected = {
        (ventana, tramo)
        for ventana in partition.windows()
        for tramo in ("train", "valid")
    } | {(partition.TEST_WINDOW, tramo) for tramo in ("train", "test", "ref")}
    seen = {(row["ventana"], row["tramo"]) for row in rows}
    assert seen == expected
    assert len(rows) == len(expected) * len(metricas)
    assert {row["metrica"] for row in rows} == metricas

    # La salida de predicciones trae valid y test; `ref` no se duplica.
    predictions = result["predictions"]
    assert list(predictions.columns) == list(runner.PREDICTION_COLUMNS)
    assert set(predictions["tramo"]) == {"valid", "test"}
    assert len(predictions) > 0
    assert not predictions[["y_true", "y_pred"]].isna().any().any()

    # Diagnostico: 2 configuraciones con puntaje, la elegida y la importancia.
    diagnostico = result["diagnostico"]
    assert len(diagnostico["configs"]) == 2
    assert all(row["puntaje"] is not None for row in diagnostico["configs"])
    assert diagnostico["elegida"] in [row["config"] for row in diagnostico["configs"]]
    assert set(diagnostico["importancia"]) == set(diagnostico["features_usadas"])
    assert set(diagnostico["cobertura"]) == set(lgbm.FEATURE_COLUMNS)


def test_lightgbm_a(validated, monkeypatch):
    monkeypatch.setattr(lgbm, "SPACE", SMALL_SPACE)

    result = _run(validated, "lightgbm_a", {"n_configs": 2, "seed": 0})

    _assert_salida(result)
    assert len(result["diagnostico"]["features_usadas"]) == len(lgbm.FEATURE_COLUMNS)
    assert result["params"]["features_excluidas"] == []


def test_lightgbm_b_excluye_la_feature_sin_datos(validated, monkeypatch):
    monkeypatch.setattr(lgbm, "SPACE", SMALL_SPACE)

    result = _run(
        validated,
        "lightgbm_b",
        {"n_configs": 2, "seed": 0, "min_cobertura": 0.5},
    )

    _assert_salida(result)
    assert result["params"]["features_excluidas"] == [EXCLUIDA]
    assert EXCLUIDA not in result["diagnostico"]["features_usadas"]
    assert result["diagnostico"]["cobertura"][EXCLUIDA] == 0.0
