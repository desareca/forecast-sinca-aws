"""Tests de integracion del runner con datos sinteticos (`validated/`)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from sinca.ingest.store import Store, write_feriados, write_open_meteo, write_sinca
from sinca.train import config, runner

TZ = "America/Santiago"
CAMPANA = "test-20260101-0000"
SERIE = "pm25-nie"

# Tramos dentro de los 14 dias sinteticos (2025-05-10 .. 2025-05-23).
PARTITION = [
    ("2025-05", "train", "2025-05-10 00:00", "2025-05-13 23:00"),
    ("2025-05", "valid", "2025-05-14 00:00", "2025-05-16 23:00"),
    ("test", "test", "2025-05-17 00:00", "2025-05-19 23:00"),
]


def _store(tmp_path, sinca, open_meteo, feriados) -> Store:
    store = Store(str(tmp_path / "data"))
    write_sinca(store, "validated", sinca)
    write_open_meteo(store, "validated", open_meteo)
    write_feriados(store, "validated", feriados)
    return store


def _campaign(tmp_path, modelo: str = "persistencia") -> str:
    table = pd.DataFrame(
        {
            "ventana": [row[0] for row in PARTITION],
            "tramo": [row[1] for row in PARTITION],
            "ini": [pd.Timestamp(row[2], tz=TZ) for row in PARTITION],
            "fin": [pd.Timestamp(row[3], tz=TZ) for row in PARTITION],
        }
    )
    Store(str(tmp_path)).write_parquet("partition.parquet", table)

    doc = {
        "campana": CAMPANA,
        "modelo": modelo,
        "params": {},
        "series": [SERIE],
        "image_tag": "abc123",
    }
    path = tmp_path / "campaign.json"
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


def _out_dir(tmp_path) -> "object":
    return tmp_path / "out" / "training" / CAMPANA / SERIE


def test_salida_completa(tmp_path, sinca, open_meteo, feriados):
    _store(tmp_path, sinca, open_meteo, feriados)
    campaign = _campaign(tmp_path)

    code = runner.main(
        [
            "--data", str(tmp_path / "data"),
            "--out", str(tmp_path / "out"),
            "--campaign", campaign,
            "--run", SERIE,
        ]
    )

    assert code == 0
    out = _out_dir(tmp_path)
    params = json.loads((out / runner.PARAMS_FILE).read_text(encoding="utf-8"))
    metrics = json.loads((out / runner.METRICS_FILE).read_text(encoding="utf-8"))
    predictions = pd.read_parquet(out / runner.PREDICTIONS_FILE)

    # Trazabilidad: SHA, modelo, params y particion usada.
    assert params["serie"] == SERIE
    assert params["modelo"] == "persistencia"
    assert params["sha"]
    assert params["particion"] == {"origen": "campana", "filas": len(PARTITION)}

    # 3 tramos x 6 metricas (D17 + D21), con filas totales y evaluadas.
    assert len(metrics["metricas"]) == len(PARTITION) * 6
    assert {row["metrica"] for row in metrics["metricas"]} == {
        "rmse",
        "rmse_pond",
        "mae",
        "sesgo",
        "rmse_picos",
        "sesgo_picos",
    }
    counts = {(row["ventana"], row["tramo"]): row for row in metrics["filas"]}
    assert counts[("2025-05", "train")]["total"] == 4 * 24
    for row in metrics["filas"]:
        assert 0 < row["evaluadas"] <= row["total"]

    # Predicciones de valid y test; `ref` no se duplica.
    assert list(predictions.columns) == list(runner.PREDICTION_COLUMNS)
    assert set(predictions["tramo"]) == {"valid", "test"}
    assert not predictions[["y_true", "y_pred"]].isna().any().any()


def test_modelo_inexistente_no_escribe_metrics(tmp_path, sinca, open_meteo, feriados):
    _store(tmp_path, sinca, open_meteo, feriados)
    campaign = _campaign(tmp_path, modelo="xyz")
    out = tmp_path / "out"

    code = runner.main(
        [
            "--data", str(tmp_path / "data"),
            "--out", str(out),
            "--campaign", campaign,
            "--run", SERIE,
        ]
    )

    assert code != 0
    assert not (out / "training" / CAMPANA / SERIE / runner.METRICS_FILE).exists()


def test_evaluate_predictions_arma_metricas_y_predicciones():
    index = pd.date_range("2025-05-10", periods=48, freq="h", tz=TZ)
    frame = pd.DataFrame({"target": 10.0}, index=index)
    table = pd.DataFrame(
        {
            "ventana": ["2025-05"],
            "tramo": ["valid"],
            "ini": [index[0]],
            "fin": [index[23]],
        }
    )
    predictions = {("2025-05", "valid"): pd.Series(8.0, index=index)}

    metric_rows, count_rows, predictions_table = runner.evaluate_predictions(
        frame, table, predictions, "pm25"
    )

    assert count_rows[0]["total"] == 24
    assert count_rows[0]["evaluadas"] == 24
    assert [row["metrica"] for row in metric_rows][0] == "rmse"
    assert metric_rows[0]["valor"] == pytest.approx(2.0)
    assert predictions_table["y_pred"].unique().tolist() == [8.0]


def _fake_model(frame, table, params, pollutant):
    """Un modelo distinto por ventana y tramo: train 1, valid 2, test 3."""
    base = {"train": 1.0, "valid": 2.0, "test": 3.0}
    predictions = {}
    for row in table.itertuples(index=False):
        if row.tramo == "ref":
            continue
        mask = (frame.index >= row.ini) & (frame.index <= row.fin)
        predictions[(row.ventana, row.tramo)] = pd.Series(
            base[row.tramo] + len(row.ventana), index=frame.index[mask]
        )
    return predictions, {"features_usadas": ["lag_1h"], "configs": []}


def test_modelo_por_ventana_y_diagnostico(
    tmp_path, sinca, open_meteo, feriados, monkeypatch
):
    _store(tmp_path, sinca, open_meteo, feriados)
    campaign = _campaign(tmp_path, modelo="falso")
    monkeypatch.setitem(config.MODELS, "falso", _fake_model)

    code = runner.main(
        [
            "--data", str(tmp_path / "data"),
            "--out", str(tmp_path / "out"),
            "--campaign", campaign,
            "--run", SERIE,
        ]
    )

    assert code == 0
    out = _out_dir(tmp_path)
    predictions = pd.read_parquet(out / runner.PREDICTIONS_FILE)
    valid = predictions[predictions["tramo"] == "valid"]
    assert set(valid["ventana"]) == {"2025-05"}
    assert valid["y_pred"].unique().tolist() == [2.0 + len("2025-05")]

    diagnostic = json.loads((out / runner.DIAGNOSTIC_FILE).read_text(encoding="utf-8"))
    assert diagnostic["features_usadas"] == ["lag_1h"]

    metrics = json.loads((out / runner.METRICS_FILE).read_text(encoding="utf-8"))
    picos = [row for row in metrics["metricas"] if row["metrica"] == "rmse_picos"]
    assert len(picos) == len(PARTITION)
    assert all(row["n"] == 0 for row in picos)
