"""Test de `scripts/pull_data.py` con dos Store de carpeta."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd

from sinca.ingest.store import Store, write_sinca

ROOT = Path(__file__).resolve().parents[1]
TZ = "America/Santiago"


def _load_script():
    path = ROOT / "scripts" / "pull_data.py"
    spec = importlib.util.spec_from_file_location("pull_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sinca(station: str, start: str, days: int = 1) -> pd.DataFrame:
    ts = pd.date_range(start, periods=days * 24, freq="h", tz=TZ)
    return pd.DataFrame(
        {
            "estacion": station,
            "timestamp": ts,
            "pm25": [10.0] * len(ts),
            "pm10": [20.0] * len(ts),
        }
    )


def _seed(store: Store) -> None:
    write_sinca(store, "raw", _sinca("Nielol", "2024-09-01"))
    write_sinca(store, "validated", _sinca("Nielol", "2024-09-01"))
    write_sinca(store, "validated", _sinca("Las Encinas", "2024-09-02"))
    quarantine = _sinca("Nielol", "2024-09-03").assign(
        pm25=[5000.0] * 24, motivo="pm25:fuera_de_rango"
    )
    write_sinca(store, "quarantine", quarantine)


def _snapshot(store: Store) -> dict[str, bytes]:
    """Archivos copiados; la marca `.pull.json` cambia de hora en cada pull."""
    return {key: store.get(key) for key in store.list() if key != ".pull.json"}


def test_copia_las_dos_capas_y_no_raw(tmp_path):
    script = _load_script()
    src = Store(str(tmp_path / "src"))
    dest = Store(str(tmp_path / "dest"))
    _seed(src)

    script.pull(src, dest)

    assert dest.list("validated/") == src.list("validated/")
    assert dest.list("quarantine/") == src.list("quarantine/")
    assert dest.list("raw/") == []
    assert dest.get("validated/sinca/estacion=nielol/year=2024/month=09/data.parquet")


def test_copia_el_reason_json(tmp_path):
    script = _load_script()
    src = Store(str(tmp_path / "src"))
    dest = Store(str(tmp_path / "dest"))
    _seed(src)

    script.pull(src, dest)

    reasons = [key for key in dest.list("quarantine/") if key.endswith("reason.json")]
    assert reasons
    assert dest.get(reasons[0]) == src.get(reasons[0])


def test_idempotente(tmp_path):
    script = _load_script()
    src = Store(str(tmp_path / "src"))
    dest = Store(str(tmp_path / "dest"))
    _seed(src)

    script.pull(src, dest)
    first = _snapshot(dest)
    script.pull(src, dest)
    second = _snapshot(dest)

    assert first.keys() == second.keys()
    for key in first:
        assert first[key] == second[key]


def test_escribe_pull_json(tmp_path):
    script = _load_script()
    src = Store(str(tmp_path / "src"))
    dest = Store(str(tmp_path / "dest"))
    _seed(src)

    payload = script.pull(src, dest)

    stored = json.loads(dest.get(".pull.json"))
    assert stored == payload
    assert stored["src"] == src.target
    assert stored["files"] == len(src.list("validated/")) + len(src.list("quarantine/"))
    assert stored["last_validated_date"] == {
        "Nielol": "2024-09-01",
        "Las Encinas": "2024-09-02",
    }
    assert stored["pulled_at"]


def test_origen_vacio_sale_1_y_no_escribe_marca(tmp_path, capsys):
    script = _load_script()
    src = Store(str(tmp_path / "src"))
    dest = Store(str(tmp_path / "dest"))
    write_sinca(src, "raw", _sinca("Nielol", "2024-09-01"))

    code = script.main(["--src", str(tmp_path / "src"), "--dest", str(tmp_path / "dest")])

    assert code == 1
    assert not dest.get(".pull.json")
    assert "validated/" in capsys.readouterr().err


def test_main_imprime_resumen(tmp_path, capsys):
    script = _load_script()
    _seed(Store(str(tmp_path / "src")))

    code = script.main(["--src", str(tmp_path / "src"), "--dest", str(tmp_path / "dest")])

    out = capsys.readouterr().out.strip().splitlines()
    assert code == 0
    assert len(out) == 1
    assert "archivos" in out[0]
    assert "hasta 2024-09-01" in out[0]
