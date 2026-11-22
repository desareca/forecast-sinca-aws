"""Tests de punta a punta de la orquestacion (design 3, 7, 9)."""
from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from sinca.ingest import cli
from sinca.ingest.cli import resolve_range, run
from sinca.ingest.store import Store, last_validated_date, sinca_key, write_sinca

TZ = "America/Santiago"
START = date(2024, 9, 1)
END = date(2024, 9, 2)


def _station(rows: int = 24, station: str = "Nielol", start: str = "2024-09-01") -> pd.DataFrame:
    ts = pd.date_range(start, periods=rows, freq="h", tz=TZ)
    return pd.DataFrame(
        {
            "estacion": station,
            "timestamp": ts,
            "pm25": [10.0] * rows,
            "pm10": [20.0] * rows,
        }
    )


def _blh() -> pd.DataFrame:
    ts = pd.date_range("2024-09-01", periods=24, freq="h", tz=TZ)
    return pd.DataFrame({"timestamp": ts, "boundary_layer_height": [500.0] * 24})


def _feriados() -> pd.DataFrame:
    return pd.DataFrame(columns=["fecha", "nombre", "tipo"])


def _run(tmp_path, station_df, mode: str = "backfill", now: str = "2024-09-03 00:00"):
    store = Store(str(tmp_path))
    return run(
        START,
        END,
        mode,
        store,
        session=object(),
        now=pd.Timestamp(now, tz=TZ).to_pydatetime(),
        scrape=lambda start, end, session: {"Nielol": station_df},
        fetch_blh=lambda start, end, session: _blh(),
        fetch_holidays_fn=lambda years, session: _feriados(),
    )


def test_corrida_ok_sale_0_y_persiste(tmp_path):
    code = _run(tmp_path, _station())

    assert code == 0
    assert (tmp_path / sinca_key("raw", "Nielol", 2024, 9)).is_file()
    assert (tmp_path / sinca_key("validated", "Nielol", 2024, 9)).is_file()
    validated = Store(str(tmp_path)).read_parquet(sinca_key("validated", "Nielol", 2024, 9))
    assert len(validated) == 24


def test_completitud_alerta_persiste_y_sale_1(tmp_path):
    df = _station(rows=100)
    df.loc[df.index[:10], "pm10"] = float("nan")

    code = _run(tmp_path, df)

    assert code == 1
    validated = Store(str(tmp_path)).read_parquet(sinca_key("validated", "Nielol", 2024, 9))
    assert len(validated) == 100


def test_oportunidad_solo_en_incremental(tmp_path):
    df = _station()

    incremental = _run(tmp_path / "inc", df, mode="incremental", now="2024-09-10 00:00")
    backfill = _run(tmp_path / "back", df, mode="backfill", now="2024-09-10 00:00")

    assert incremental == 1
    assert backfill == 0


def test_tope_de_cuarentena_no_escribe_validated(tmp_path):
    df = _station(rows=100)
    df.loc[df.index[:30], "pm25"] = 5000.0

    code = _run(tmp_path, df)

    store = Store(str(tmp_path))
    assert code == 1
    assert store.get(sinca_key("validated", "Nielol", 2024, 9)) is None
    quarantine = store.read_parquet(sinca_key("quarantine", "Nielol", 2024, 9))
    assert len(quarantine) == 30
    assert set(quarantine["motivo"]) == {"pm25:fuera_de_rango"}


def test_main_registra_resultado(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "run", lambda *args, **kwargs: 1)

    code = cli.main(["--mode", "backfill", "--out", str(tmp_path)])

    assert code == 1
    assert "RESULTADO exit=1" in capsys.readouterr().out


def test_main_incremental_retoma_desde_validated(tmp_path, monkeypatch):
    write_sinca(Store(str(tmp_path)), "validated", _station(rows=72))
    captured = {}

    def fake_run(start, end, mode, store, **kwargs):
        captured.update(start=start, end=end, mode=mode)
        return 0

    monkeypatch.setattr(cli, "run", fake_run)

    code = cli.main(
        ["--mode", "incremental", "--to", "2024-09-04", "--out", str(tmp_path)]
    )

    assert code == 0
    assert captured == {
        "start": date(2024, 9, 1),
        "end": date(2024, 9, 4),
        "mode": "incremental",
    }


def test_main_incremental_sin_validated_sale_2(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "run", lambda *args, **kwargs: pytest.fail("no debe correr"))

    code = cli.main(["--mode", "incremental", "--out", str(tmp_path)])

    assert code == 2
    out = capsys.readouterr().out
    assert "RESULTADO exit=2" in out


def test_main_incremental_con_from_no_lee_validated(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(
        cli,
        "run",
        lambda start, end, mode, store, **kwargs: captured.update(start=start) or 0,
    )

    code = cli.main(
        [
            "--mode",
            "incremental",
            "--from",
            "2024-01-01",
            "--to",
            "2024-09-04",
            "--out",
            str(tmp_path),
        ]
    )

    assert code == 0
    assert captured["start"] == date(2024, 1, 1)


def test_run_acepta_estacion_sin_targets(tmp_path):
    df = _station().drop(columns=["pm25", "pm10"])

    code = _run(tmp_path, df)

    assert code == 1  # completitud al 100 %: las columnas se agregan en NaN
    store = Store(str(tmp_path))
    assert not store.read_parquet(sinca_key("raw", "Nielol", 2024, 9)).empty


# --- incremental sin duplicar (design 9 y 13) ------------------------------
def _range_station(
    start: date, end: date, fix: dict[date, float] | None = None
) -> pd.DataFrame:
    ts = pd.date_range(
        pd.Timestamp(start.isoformat(), tz=TZ),
        pd.Timestamp(end.isoformat(), tz=TZ) + pd.offsets.Hour(23),
        freq="h",
    )
    fixed = fix or {}
    return pd.DataFrame(
        {
            "estacion": "Nielol",
            "timestamp": ts,
            "pm25": [fixed.get(ts_i.date(), 10.0) for ts_i in ts],
            "pm10": [20.0] * len(ts),
        }
    )


def _ingest(store, frame, start: date, end: date, mode: str) -> int:
    return run(
        start,
        end,
        mode,
        store,
        session=object(),
        now=pd.Timestamp("2024-09-05 01:00", tz=TZ).to_pydatetime(),
        scrape=lambda s, e, session: {"Nielol": frame},
        fetch_blh=lambda s, e, session: _blh(),
        fetch_holidays_fn=lambda years, session: _feriados(),
    )


def test_incremental_retoma_y_no_duplica(tmp_path):
    store = Store(str(tmp_path))
    backfill = _range_station(date(2024, 9, 1), date(2024, 9, 3))

    assert _ingest(store, backfill, date(2024, 9, 1), date(2024, 9, 3), "backfill") == 0
    before = store.read_parquet(sinca_key("validated", "Nielol", 2024, 9))
    assert len(before) == 72
    assert last_validated_date(store) == date(2024, 9, 3)

    # Incremental: retoma 2 dias antes y trae el 2-sep corregido.
    first, end = resolve_range(
        "incremental", today=date(2024, 9, 4), last_validated=last_validated_date(store)
    )
    assert (first, end) == (date(2024, 9, 1), date(2024, 9, 4))
    incremental = _range_station(
        date(2024, 9, 1), date(2024, 9, 4), fix={date(2024, 9, 2): 77.0}
    )
    assert _ingest(store, incremental, first, end, "incremental") == 0

    after = store.read_parquet(sinca_key("validated", "Nielol", 2024, 9))
    assert len(after) == 96
    assert not after.duplicated(subset=["estacion", "timestamp"]).any()
    corrected = after[after["timestamp"].dt.date == date(2024, 9, 2)]
    assert (corrected["pm25"] == 77.0).all()
    outside = after[after["timestamp"].dt.date != date(2024, 9, 2)]
    original = before[before["timestamp"].dt.date != date(2024, 9, 2)]
    kept = outside[outside["timestamp"].isin(original["timestamp"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(kept, original.reset_index(drop=True))

    # Repetir el incremental no cambia nada.
    first, end = resolve_range(
        "incremental", today=date(2024, 9, 5), last_validated=last_validated_date(store)
    )
    assert _ingest(store, incremental, first, end, "incremental") == 0
    again = store.read_parquet(sinca_key("validated", "Nielol", 2024, 9))
    pd.testing.assert_frame_equal(again, after)
