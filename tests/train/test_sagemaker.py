"""Tests del adaptador de SageMaker con rutas temporales."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from sinca.ingest.store import Store, write_feriados, write_open_meteo, write_sinca
from sinca.train import config, runner, sagemaker

TZ = "America/Santiago"
CAMPANA = "test-20260101-0000"
SERIE = "pm25-nie"

PARTITION = [
    ("2025-05", "train", "2025-05-10 00:00", "2025-05-13 23:00"),
    ("2025-05", "valid", "2025-05-14 00:00", "2025-05-16 23:00"),
    ("test", "test", "2025-05-17 00:00", "2025-05-19 23:00"),
]


def _root(tmp_path, sinca, open_meteo, feriados, modelo: str = "persistencia") -> "object":
    """Raiz con `validated/` y la campana en `training/<campana>/`."""
    root = tmp_path / "data"
    store = Store(str(root))
    write_sinca(store, "validated", sinca)
    write_open_meteo(store, "validated", open_meteo)
    write_feriados(store, "validated", feriados)

    table = pd.DataFrame(
        {
            "ventana": [row[0] for row in PARTITION],
            "tramo": [row[1] for row in PARTITION],
            "ini": [pd.Timestamp(row[2], tz=TZ) for row in PARTITION],
            "fin": [pd.Timestamp(row[3], tz=TZ) for row in PARTITION],
        }
    )
    folder = root / "training" / CAMPANA
    Store(str(folder)).write_parquet(runner.PARTITION_FILE, table)
    doc = {
        "campana": CAMPANA,
        "modelo": modelo,
        "params": {},
        "series": [SERIE],
        "image_tag": "abc123",
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "campaign.json").write_text(json.dumps(doc), encoding="utf-8")
    return root


def _hyperparameters(tmp_path, root, run: str = SERIE, encoded: bool = True) -> str:
    """`hyperparameters.json`; `encoded` imita el doble JSON de SageMaker."""
    campaign_uri = f"{root.as_posix()}/training/{CAMPANA}"
    if encoded:
        payload = {"campaign_uri": json.dumps(campaign_uri), "run": json.dumps(run)}
    else:
        payload = {"campaign_uri": campaign_uri, "run": run}
    path = tmp_path / "input" / "hyperparameters.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_corrida_completa(tmp_path, sinca, open_meteo, feriados):
    root = _root(tmp_path, sinca, open_meteo, feriados)
    inputs = _hyperparameters(tmp_path, root)
    failure = tmp_path / "output" / "failure"

    code = sagemaker.main(["--input", inputs, "--failure", str(failure), "train"])

    assert code == 0
    out = root / "training" / CAMPANA / SERIE
    assert (out / runner.PARAMS_FILE).is_file()
    assert (out / runner.METRICS_FILE).is_file()
    assert (out / runner.PREDICTIONS_FILE).is_file()
    assert not failure.exists()


def test_modelo_inexistente_escribe_failure(tmp_path, sinca, open_meteo, feriados):
    root = _root(tmp_path, sinca, open_meteo, feriados, modelo="xyz")
    inputs = _hyperparameters(tmp_path, root)
    failure = tmp_path / "output" / "failure"

    code = sagemaker.main(["--input", inputs, "--failure", str(failure)])

    assert code != 0
    assert "modelo" in failure.read_text(encoding="utf-8")
    assert not (root / "training" / CAMPANA / SERIE / runner.METRICS_FILE).exists()


def test_hiperparametro_faltante_escribe_failure(tmp_path):
    inputs = tmp_path / "hyperparameters.json"
    inputs.write_text(json.dumps({"run": "pm25-nie"}), encoding="utf-8")
    failure = tmp_path / "failure"

    code = sagemaker.main(["--input", str(inputs), "--failure", str(failure)])

    assert code != 0
    assert "campaign_uri" in failure.read_text(encoding="utf-8")


def test_decodifica_valores_json(tmp_path):
    path = tmp_path / "hyperparameters.json"
    path.write_text(
        json.dumps({"campaign_uri": json.dumps("s3://b/training/x"), "run": "pm25-nie"}),
        encoding="utf-8",
    )

    assert sagemaker.load_hyperparameters(path) == {
        "campaign_uri": "s3://b/training/x",
        "run": "pm25-nie",
    }


def test_data_target_deriva_la_raiz(tmp_path):
    assert sagemaker.data_target("s3://sinca-data/training/persistencia-2026") == "s3://sinca-data"
    assert sagemaker.data_target(str(tmp_path / "data" / "training" / "x")) == str(
        tmp_path / "data"
    )
    with pytest.raises(config.ConfigError, match="campaign_uri"):
        sagemaker.data_target(str(tmp_path / "otra" / "carpeta"))
