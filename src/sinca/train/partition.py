"""Particion compartida por todos los modelos (D15).

Ventanas deslizantes: valid = un mes calendario local, de 2023-01 a 2025-12
(36 ventanas). El train cubre los 24 meses previos al inicio de valid y
termina 24 h antes de ese inicio: el target de una fila `t` mira hasta
`t+24h`, asi que sin el corte el train veria parte de valid.

Test fijo: 2026-01-01 00:00 a 2026-11-22 23:00 (dias completos). El modelo del
test se ajusta con 2024-01-01 00:00 a 2025-12-31 00:00 (= `test_ini - 24 h`).
El tramo `ref` (2026-07-01 a 2026-10-04, dias completos) es un subconjunto del
test y no se duplica en las predicciones.

Los limites de mes se miden en hora local (`America/Santiago`); el corte de
24 h, en horas absolutas.
"""
from __future__ import annotations

import pandas as pd

TZ = "America/Santiago"

# Ventanas de valid (mes calendario local).
FIRST_VALID_YEAR = 2023
FIRST_VALID_MONTH = 1
N_WINDOWS = 36
TRAIN_MONTHS = 24
CUT_HOURS = 24

# Test fijo y tramo de referencia (dias completos, inclusive).
TEST_WINDOW = "test"
TEST_INI = "2026-01-01 00:00"
TEST_FIN = "2026-11-22 23:00"
TEST_TRAIN_INI = "2024-01-01 00:00"
REF_INI = "2026-07-01 00:00"
REF_FIN = "2026-10-04 23:00"

PARTITION_COLUMNS: tuple[str, ...] = ("ventana", "tramo", "ini", "fin")


def _local(value: str) -> pd.Timestamp:
    return pd.Timestamp(value, tz=TZ)


def _hours(n: int) -> pd.Timedelta:
    return pd.Timedelta(n, unit="h")


def _month_start(year: int, month: int) -> pd.Timestamp:
    return pd.Timestamp(year=year, month=month, day=1, tz=TZ)


def _month_end(year: int, month: int) -> pd.Timestamp:
    """Ultima hora local del mes (absoluta)."""
    if month == 12:
        nxt = _month_start(year + 1, 1)
    else:
        nxt = _month_start(year, month + 1)
    return nxt - _hours(1)


def windows() -> list[str]:
    """Nombres de las 36 ventanas de valid: `2023-01` ... `2025-12`."""
    names: list[str] = []
    for offset in range(N_WINDOWS):
        year, month = divmod(
            (FIRST_VALID_YEAR * 12 + FIRST_VALID_MONTH - 1) + offset, 12
        )
        names.append(f"{year:04d}-{month + 1:02d}")
    return names


def window_ranges(ventana: str) -> dict[str, tuple[pd.Timestamp, pd.Timestamp]]:
    """Tramos (`ini`, `fin` inclusive) de una ventana: mensual o `test`."""
    if ventana == TEST_WINDOW:
        return {
            "train": (_local(TEST_TRAIN_INI), _local(TEST_INI) - _hours(CUT_HOURS)),
            "test": (_local(TEST_INI), _local(TEST_FIN)),
            "ref": (_local(REF_INI), _local(REF_FIN)),
        }
    year_text, month_text = ventana.split("-")
    year, month = int(year_text), int(month_text)
    valid_ini = _month_start(year, month)
    train_ini = pd.Timestamp(
        year=year - TRAIN_MONTHS // 12, month=month, day=1, tz=TZ
    )
    return {
        "train": (train_ini, valid_ini - _hours(CUT_HOURS)),
        "valid": (valid_ini, _month_end(year, month)),
    }


def partition_table() -> pd.DataFrame:
    """Tabla larga `ventana, tramo, ini, fin` (75 filas)."""
    rows: list[dict] = []
    for ventana in [*windows(), TEST_WINDOW]:
        for tramo, (ini, fin) in window_ranges(ventana).items():
            rows.append({"ventana": ventana, "tramo": tramo, "ini": ini, "fin": fin})
    return pd.DataFrame(rows, columns=list(PARTITION_COLUMNS))
