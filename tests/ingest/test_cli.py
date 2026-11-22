"""Tests del CLI (design 3 y 9): rango y seleccion de destino."""
from __future__ import annotations

from datetime import date

import pytest

from sinca.ingest.cli import (
    build_store,
    main,
    resolve_range,
    resolve_target,
)

TODAY = date(2026, 11, 22)


def test_rango_incremental_retoma_desde_la_ultima_fecha():
    assert resolve_range(
        "incremental", today=TODAY, last_validated=date(2026, 11, 20)
    ) == (date(2026, 11, 18), TODAY)


def test_rango_incremental_con_from_explicito():
    assert resolve_range(
        "incremental",
        start=date(2026, 11, 1),
        today=TODAY,
        last_validated=date(2026, 11, 20),
    ) == (date(2026, 11, 1), TODAY)


def test_rango_incremental_sin_validated_es_error():
    with pytest.raises(ValueError, match="validated/ vacío: corre backfill"):
        resolve_range("incremental", today=TODAY)


def test_rango_backfill_por_defecto():
    assert resolve_range("backfill", today=TODAY) == (date(2021, 1, 1), TODAY)


def test_rango_backfill_con_extremos():
    assert resolve_range(
        "backfill", start=date(2024, 1, 1), end=date(2024, 12, 31), today=TODAY
    ) == (date(2024, 1, 1), date(2024, 12, 31))


def test_rango_incremental_respeta_to():
    assert resolve_range(
        "incremental",
        end=date(2026, 11, 10),
        today=TODAY,
        last_validated=date(2026, 11, 8),
    ) == (date(2026, 11, 6), date(2026, 11, 10))


def test_rango_invalido():
    with pytest.raises(ValueError):
        resolve_range(
            "backfill", start=date(2024, 2, 1), end=date(2024, 1, 1), today=TODAY
        )


def test_destino_out_gana(tmp_path, monkeypatch):
    monkeypatch.setenv("INGEST_OUT", "s3://otro")
    assert resolve_target(str(tmp_path)) == str(tmp_path)


def test_destino_desde_env(monkeypatch):
    monkeypatch.setenv("INGEST_OUT", "s3://sinca-data")
    assert resolve_target() == "s3://sinca-data"


def test_destino_por_defecto(monkeypatch):
    monkeypatch.delenv("INGEST_OUT", raising=False)
    assert resolve_target() == "data/"


def test_store_local_no_usa_s3(tmp_path):
    store = build_store(str(tmp_path))
    assert store.bucket is None
    assert store._root == tmp_path


def test_store_s3(tmp_path):
    store = build_store("s3://sinca-data")
    assert store.bucket == "sinca-data"
    assert store._root is None


def test_main_con_rango_invalido_sale_2(capsys):
    code = main(["--mode", "backfill", "--from", "2024-02-01", "--to", "2024-01-01"])

    assert code == 2
    assert "RESULTADO exit=2" in capsys.readouterr().out
