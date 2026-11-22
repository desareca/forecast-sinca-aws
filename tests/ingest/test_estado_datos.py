"""Test de `scripts/estado_datos.py` con un Store local sembrado."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

from sinca.ingest.store import Store, sinca_key, write_sinca

ROOT = Path(__file__).resolve().parents[2]
TZ = "America/Santiago"


def _load_script():
    path = ROOT / "scripts" / "estado_datos.py"
    spec = importlib.util.spec_from_file_location("estado_datos", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _validated(station: str, days: int = 2) -> pd.DataFrame:
    ts = pd.date_range("2024-09-01", periods=days * 24, freq="h", tz=TZ)
    return pd.DataFrame(
        {
            "estacion": station,
            "timestamp": ts,
            "pm25": [10.0] * len(ts),
            "pm10": [20.0] * len(ts),
        }
    )


def _quarantine(station: str, motives: list[str]) -> pd.DataFrame:
    ts = pd.date_range("2024-09-01 05:00", periods=len(motives), freq="h", tz=TZ)
    return pd.DataFrame(
        {
            "estacion": station,
            "timestamp": ts,
            "pm25": [5000.0] * len(motives),
            "motivo": motives,
        }
    )


def test_reporte_por_serie(tmp_path):
    estado = _load_script()
    store = Store(str(tmp_path))
    write_sinca(store, "validated", _validated("Nielol"))
    write_sinca(
        store,
        "quarantine",
        _quarantine("Nielol", ["pm25:fuera_de_rango", "timestamp:hora_no_alineada"]),
    )

    lines = estado.report(store)

    assert len(lines) == 6
    pm25 = next(line for line in lines if line.startswith("Nielol pm25:"))
    pm10 = next(line for line in lines if line.startswith("Nielol pm10:"))
    assert "2024-09-01 a 2024-09-02" in pm25
    assert "48 filas" in pm25
    assert "cuarentena 2" in pm25
    assert "pm25:fuera_de_rango=1" in pm25
    assert "timestamp:hora_no_alineada=1" in pm25
    # La hora mala cuenta en las dos series de la estacion.
    assert "cuarentena 1" in pm10
    assert "timestamp:hora_no_alineada=1" in pm10
    # Una estacion sin datos se reporta igual.
    assert any(line.startswith("Las Encinas pm25: sin datos") for line in lines)


def test_main_imprime_y_sale_0(tmp_path, capsys):
    estado = _load_script()
    write_sinca(Store(str(tmp_path)), "validated", _validated("Las Encinas", days=1))

    code = estado.main(["--out", str(tmp_path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "Las Encinas pm25: 2024-09-01 a 2024-09-01 | 24 filas" in out
    assert out.count("cuarentena 0 (sin motivos)") == 6


def test_duplicados_se_reportan(tmp_path):
    estado = _load_script()
    store = Store(str(tmp_path))
    df = _validated("Nielol", days=1)
    store.write_parquet(
        sinca_key("validated", "Nielol", 2024, 9),
        pd.concat([df, df.iloc[[0]]], ignore_index=True),
    )

    pm25 = next(
        line for line in estado.report(store) if line.startswith("Nielol pm25:")
    )

    assert "| duplicados 1 |" in pm25


def test_sin_duplicados_reporta_0(tmp_path):
    estado = _load_script()
    write_sinca(Store(str(tmp_path)), "validated", _validated("Nielol", days=1))

    pm25 = next(
        line for line in estado.report(Store(str(tmp_path))) if line.startswith("Nielol pm25:")
    )

    assert "| duplicados 0 |" in pm25
