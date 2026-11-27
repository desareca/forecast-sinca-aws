"""Tests de integracion del runner con datos sinteticos (`validated/`)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from sinca.ingest.store import Store, write_feriados, write_open_meteo, write_sinca
from sinca.train import runner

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

    # 3 tramos x 4 metricas, con filas totales y evaluadas por tramo.
    assert len(metrics["metricas"]) == len(PARTITION) * 4
    assert {row["metrica"] for row in metrics["metricas"]} == {
        "rmse",
        "rmse_pond",
        "mae",
        "sesgo",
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
