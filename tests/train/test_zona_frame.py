"""Tests del frame multiserie (`sinca.train.zona_frame`, design 2 y 3)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sinca.train import partition, zona_frame

TZ = "America/Santiago"


def _index(hours: int = 10, start: str = "2025-05-10 00:00") -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start, tz=TZ), periods=hours, freq="h")


def _series(valores: list[float], index: pd.DatetimeIndex | None = None) -> pd.Series:
    index = _index() if index is None else index
    return pd.Series(np.asarray(valores, dtype=float), index=index)


def test_hueco_corto_interpolado_con_mascara_y_target_intacto():
    valores = [1.0, 2.0, 3.0, np.nan, np.nan, np.nan, 7.0, 8.0, 9.0, 10.0]
    target = [0.5, 0.5, 0.5, np.nan, np.nan, np.nan, 0.7, 0.7, 0.7, 0.7]
    frame = zona_frame.build({"pm25-plc2": _series(valores)}, {"pm25-plc2": _series(target)})

    values = frame.values["pm25-plc2"]
    assert values.iloc[3:6].tolist() == [4.0, 5.0, 6.0]
    assert frame.observado["pm25-plc2"].iloc[3:6].tolist() == [False, False, False]
    assert frame.observado["pm25-plc2"].iloc[[0, 2, 6]].all()
    # El target no se toca.
    assert frame.targets["pm25-plc2"].iloc[3:6].isna().all()
    assert frame.targets["pm25-plc2"].iloc[6] == 0.7


def test_hueco_largo_sin_interpolar():
    valores = [1.0, 2.0, np.nan, np.nan, np.nan, np.nan, np.nan, 8.0, 9.0, 10.0]
    frame = zona_frame.build({"pm25-plc2": _series(valores)}, {"pm25-plc2": _series([0.0] * 10)})

    assert frame.values["pm25-plc2"].iloc[2:7].isna().all()
    assert frame.observado["pm25-plc2"].iloc[2:7].sum() == 0


def test_hueco_en_el_borde_sin_interpolar():
    valores = [np.nan, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, np.nan, np.nan]
    frame = zona_frame.build({"pm25-plc2": _series(valores)}, {"pm25-plc2": _series([0.0] * 10)})

    assert frame.values["pm25-plc2"].iloc[:2].isna().all()
    assert frame.values["pm25-plc2"].iloc[-2:].isna().all()


def test_hueco_de_cuatro_horas_se_interpola():
    valores = [0.0, 1.0, np.nan, np.nan, np.nan, np.nan, 6.0, 7.0, 8.0, 9.0]
    frame = zona_frame.build({"pm25-plc2": _series(valores)}, {"pm25-plc2": _series([0.0] * 10)})

    assert frame.values["pm25-plc2"].iloc[2:6].tolist() == [2.0, 3.0, 4.0, 5.0]


def test_grilla_comun_union_de_series():
    index = _index()
    frame = zona_frame.build(
        {
            "pm25-plc2": _series([1.0] * 5 + [np.nan] * 5),
            "pm10-plc2": pd.Series([2.0] * 10, index=index),
        },
        {
            "pm25-plc2": _series([1.0] * 5 + [np.nan] * 5),
            "pm10-plc2": pd.Series([2.0] * 10, index=index),
        },
    )

    assert len(frame.index) == 10
    assert frame.slugs == ("pm25-plc2", "pm10-plc2")
    # El borde de `pm25-plc2` queda en NaN y no se interpola.
    assert frame.values["pm25-plc2"].iloc[5:].isna().all()


def test_valor_real_donde_falta_el_target(sinca, open_meteo, feriados):
    """Un hueco futuro anula el target 24 h antes, pero el valor es real."""
    frame = zona_frame.from_validated(
        sinca, open_meteo, feriados, slugs=("pm25-nie",)
    )

    assert frame.targets["pm25-nie"].iloc[80] != frame.targets["pm25-nie"].iloc[80]  # NaN
    assert frame.observado["pm25-nie"].iloc[80]
    assert not np.isnan(frame.values["pm25-nie"].iloc[80])
