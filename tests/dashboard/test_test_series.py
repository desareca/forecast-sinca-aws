"""Tests de `dashboard/calc/test_series.py` (design 5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from sinca.dashboard import models
from sinca.dashboard.calc import test_series
from sinca.ingest.config import TIMEZONE
from sinca.train import aggregate, config, metrics


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _frame(campana: str, filas) -> pd.DataFrame:
    rows = [
        {
            "serie": config.ALL_SERIES[0],
            "ventana": "test",
            "tramo": tramo,
            "timestamp": pd.Timestamp(stamp, tz=TIMEZONE),
            "y_true": real,
            "y_pred": pred,
        }
        for tramo, stamp, real, pred in filas
    ]
    return pd.DataFrame(rows)


def test_hourly_filtra_la_serie_y_el_test():
    por_campana = {
        "a": _frame(
            "a",
            [
                ("valid", "2026-02-01 00:00", 10.0, 11.0),
                ("test", "2026-02-02 00:00", 20.0, 22.0),
                ("test", "2026-02-01 00:00", 30.0, 33.0),
            ],
        )
    }

    out = test_series.hourly(por_campana, config.ALL_SERIES[0])

    assert list(out.columns) == list(test_series.HOURLY_COLUMNS)
    assert list(out["timestamp"]) == [
        pd.Timestamp("2026-02-01 00:00", tz=TIMEZONE),
        pd.Timestamp("2026-02-02 00:00", tz=TIMEZONE),
    ]


# --- ICAP_zona horario (iteración I8) ----------------------------------------
def test_hourly_zona_es_el_icap_zona_del_test(datos_sinteticos):
    campanas = tuple(datos_sinteticos["training"]["baseline"])
    predicciones = models.load_predictions(campanas, "todas")

    out = test_series.hourly_zona(predicciones.por_campana)

    assert list(out.columns) == list(test_series.HOURLY_COLUMNS)
    assert set(out["campana"]) == set(campanas)
    primera = predicciones.por_campana[campanas[0]]
    test = primera[primera["tramo"] == "test"]
    zonas = aggregate.zone_frame(test_series._per_serie(test))
    propias = out[out["campana"] == campanas[0]].reset_index(drop=True)
    assert len(propias) == len(zonas)
    np.testing.assert_allclose(propias["y_true"], zonas["y_true"], rtol=1e-6)


def test_hourly_zona_deja_fuera_la_que_no_tiene_las_seis(datos_sinteticos):
    campanas = tuple(datos_sinteticos["training"]["baseline"])
    predicciones = models.load_predictions(campanas, "todas")
    serie = config.ALL_SERIES[0]
    incompleta = predicciones.por_campana[campanas[0]]
    incompleta = incompleta[incompleta["serie"] == serie]
    incompleta = incompleta.assign(campana="corta")

    out = test_series.hourly_zona({"corta": incompleta})

    assert out.empty
    assert list(out.columns) == list(test_series.HOURLY_COLUMNS)


def test_monthly_error_un_valor_por_mes_y_modelo(datos_sinteticos):
    campanas = tuple(datos_sinteticos["training"]["baseline"])
    predicciones = models.load_predictions(campanas, "todas")
    serie = config.ALL_SERIES[0]

    out = test_series.monthly_error(predicciones.por_campana, serie)

    assert not out.empty
    assert set(out["campana"].unique()) == set(campanas)
    assert out.duplicated(["campana", "mes"]).sum() == 0
    assert {"2026-02", "2026-08"} <= set(out["mes"])


def test_monthly_error_coincide_con_metrics(datos_sinteticos):
    campanas = tuple(datos_sinteticos["training"]["baseline"])
    predicciones = models.load_predictions(campanas, "todas")
    serie = config.ALL_SERIES[0]
    pollutant = config.SERIES[serie][1]

    out = test_series.monthly_error(predicciones.por_campana, serie)
    horas = test_series.hourly(predicciones.por_campana, serie)
    horas["mes"] = (
        pd.DatetimeIndex(horas["timestamp"]).tz_convert(TIMEZONE).strftime("%Y-%m")
    )

    for row in out.itertuples(index=False):
        block = horas[(horas["campana"] == row.campana) & (horas["mes"] == row.mes)]
        value, n = metrics.evaluate(block["y_true"], block["y_pred"], pollutant)[
            test_series.METRICA
        ]
        assert row.valor == pytest.approx(value)
        assert row.n == n


# --- Vista mensual (design 7) ------------------------------------------------
def _episodios(real: float, pred: float, dias: int) -> pd.DataFrame:
    """Las 6 series de `dias` días completos con el mismo real y predicho."""
    marcos = []
    for serie in config.ALL_SERIES:
        index = pd.date_range(
            pd.Timestamp("2026-05-01 00:00", tz=TIMEZONE), periods=24 * dias, freq="h"
        )
        marcos.append(
            pd.DataFrame(
                {
                    "serie": serie,
                    "ventana": "test",
                    "tramo": "test",
                    "timestamp": index,
                    "y_true": real,
                    "y_pred": pred,
                }
            )
        )
    return pd.concat(marcos, ignore_index=True)


def test_mensual_rmse_pond_igual_a_la_vista_actual(datos_sinteticos):
    campanas = tuple(datos_sinteticos["training"]["baseline"])
    predicciones = models.load_predictions(campanas, "todas")
    serie = config.ALL_SERIES[0]

    mensual = test_series.mensual(predicciones.por_campana, serie, "rmse_pond")
    actual = test_series.monthly_error(predicciones.por_campana, serie)

    comun = mensual.merge(actual, on=["campana", "mes"], suffixes=("_m", "_a"))
    assert len(comun) == len(actual)
    np.testing.assert_allclose(comun["valor_m"], comun["valor_a"], equal_nan=True)
    assert (comun["n_m"] == comun["n_a"]).all()


def test_mensual_f1_con_tres_dias_de_episodio():
    # Dos días bien clasificados y uno no: tp=2, fn=1, f1 = 4/5.
    real = 60.0
    frame = _episodios(real, real, 2)
    fallado = _episodios(real, 10.0, 1)
    fallado["timestamp"] = fallado["timestamp"] + pd.Timedelta(days=2)

    out = test_series.mensual({"c": pd.concat([frame, fallado])}, "zona", "f1")

    fila = out.iloc[0]
    assert fila["campana"] == "c"
    assert fila["mes"] == "2026-05"
    assert fila["episodios"] == 3
    assert fila["dias"] == 3
    assert fila["valor"] == pytest.approx(4.0 / 5.0)
    assert fila["epoca"] == "GEC"


def test_mensual_mes_sin_episodios():
    frame = _episodios(10.0, 60.0, 3)

    out = test_series.mensual({"c": frame}, "zona", "f1")

    fila = out.iloc[0]
    assert fila["episodios"] == 0
    assert fila["dias"] == 3
    assert np.isnan(fila["valor"])


def test_epoca_de_enero_mayo_y_septiembre():
    assert test_series.epoca("2026-01") == "fuera"
    assert test_series.epoca("2026-05") == "GEC"
    assert test_series.epoca("2026-09") == "parcial"


def test_mensual_zona_promedia_las_series():
    frame = _episodios(60.0, 50.0, 2)

    out = test_series.mensual({"c": frame}, test_series.ZONA, "sesgo")

    fila = out.iloc[0]
    assert fila["series"] == 6
    assert fila["valor"] == pytest.approx(-10.0)
