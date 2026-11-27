"""Tests de la particion compartida (D15, `sinca.train.partition`)."""
from __future__ import annotations

import pandas as pd

from sinca.train.partition import (
    N_WINDOWS,
    PARTITION_COLUMNS,
    TEST_WINDOW,
    partition_table,
    window_ranges,
    windows,
)

TZ = "America/Santiago"


def _local(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz=TZ)


def test_primera_ventana() -> None:
    tramos = window_ranges("2023-01")
    assert tramos["valid"] == (_local("2023-01-01 00:00"), _local("2023-01-31 23:00"))
    assert tramos["train"] == (_local("2021-01-01 00:00"), _local("2022-12-31 00:00"))


def test_36_ventanas_y_75_filas() -> None:
    assert len(windows()) == N_WINDOWS
    assert windows()[0] == "2023-01"
    assert windows()[-1] == "2025-12"
    table = partition_table()
    assert tuple(table.columns) == PARTITION_COLUMNS
    assert len(table) == 75
    assert set(table[table["ventana"] != TEST_WINDOW]["tramo"]) == {"train", "valid"}
    assert set(table[table["ventana"] == TEST_WINDOW]["tramo"]) == {"train", "test", "ref"}


def test_sin_fuga() -> None:
    for ventana in windows():
        tramos = window_ranges(ventana)
        corte = tramos["train"][1] + pd.Timedelta(24, unit="h")
        assert corte <= tramos["valid"][0], ventana


def test_ajuste_del_test() -> None:
    tramos = window_ranges(TEST_WINDOW)
    assert tramos["train"][1] == _local("2025-12-31 00:00")
    assert tramos["train"][1].year == 2025
    assert tramos["test"] == (_local("2026-01-01 00:00"), _local("2026-11-22 23:00"))


def test_ref_dentro_del_test() -> None:
    tramos = window_ranges(TEST_WINDOW)
    ref_ini, ref_fin = tramos["ref"]
    test_ini, test_fin = tramos["test"]
    assert test_ini <= ref_ini <= ref_fin <= test_fin
    assert ref_ini == _local("2026-07-01 00:00")
    assert ref_fin == _local("2026-10-04 23:00")
