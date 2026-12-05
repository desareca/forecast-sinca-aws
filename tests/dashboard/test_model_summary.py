"""Tests de `dashboard/calc/model_summary.py` (design 5)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from sinca.dashboard.calc import model_summary
from sinca.train import compare, config

REAL = Path("data/training")


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _long(filas) -> pd.DataFrame:
    """Tabla larga mínima, como la de `dashboard/models.py`."""
    rows = [
        {
            "campana": campana,
            "base": "todas",
            "serie": serie,
            "ventana": ventana,
            "tramo": tramo,
            "metrica": metrica,
            "valor": valor,
            "n": 24,
        }
        for campana, serie, ventana, tramo, metrica, valor in filas
    ]
    tabla = pd.DataFrame(rows, columns=list(compare.COLUMNS))
    return tabla.astype({"valor": float, "n": int})


def _fila(tabla: pd.DataFrame, campana: str, serie: str) -> pd.Series:
    rows = tabla[(tabla["campana"] == campana) & (tabla["serie"] == serie)]
    return rows.iloc[0]


def test_sd_de_valid_usa_ddof_1():
    tabla = _long(
        [
            ("a", "pm25-plc2", "2023-01", "valid", "rmse_pond", 1.0),
            ("a", "pm25-plc2", "2023-02", "valid", "rmse_pond", 3.0),
        ]
    )

    out = model_summary.resumen(tabla, "rmse_pond")

    fila = _fila(out, "a", "pm25-plc2")
    assert fila["valid"] == pytest.approx(2.0)
    assert fila["sd"] == pytest.approx(np.sqrt(2.0))
    assert fila["k_valid"] == 2


def test_promedio_de_picos_con_cuatro_series():
    valores = {0: (10.0, 20.0), 1: (20.0, 30.0), 2: (30.0, 40.0), 3: (40.0, 50.0)}
    filas = []
    for index, serie in enumerate(config.ALL_SERIES):
        for pos, ventana in enumerate(("2023-01", "2023-02")):
            valor = valores[index][pos] if index in valores else float("nan")
            filas.append(("a", serie, ventana, "valid", "rmse_picos", valor))

    out = model_summary.resumen(_long(filas), "rmse_picos")

    promedio = _fila(out, "a", model_summary.PROMEDIO)
    assert promedio["valid"] == pytest.approx(30.0)
    assert promedio["sd"] == pytest.approx(np.std([25.0, 35.0], ddof=1))
    assert promedio["k_valid"] == 4


def test_promedio_en_test_es_la_media_de_las_series():
    filas = [
        ("a", config.ALL_SERIES[0], "test", "test", "rmse_pond", 10.0),
        ("a", config.ALL_SERIES[1], "test", "test", "rmse_pond", 20.0),
        ("a", config.ALL_SERIES[2], "test", "test", "rmse_picos", 99.0),
    ]

    out = model_summary.resumen(_long(filas), "rmse_pond")

    promedio = _fila(out, "a", model_summary.PROMEDIO)
    assert promedio["test"] == pytest.approx(15.0)
    assert promedio["k_test"] == 2


def test_mejor_en_sesgo_es_el_mas_cercano_a_cero():
    filas = [
        (campana, config.ALL_SERIES[0], "2023-01", "valid", "sesgo", valor)
        for campana, valor in (("a", -3.0), ("b", 1.0), ("c", 8.0))
    ]
    tabla = model_summary.resumen(_long(filas), "sesgo")

    assert model_summary.mejor(tabla, "sesgo")[(config.ALL_SERIES[0], "valid")] == "b"


def test_mejor_en_rmse_es_el_menor():
    filas = [
        (campana, config.ALL_SERIES[0], "test", "test", "rmse", valor)
        for campana, valor in (("a", 5.0), ("b", 3.0), ("c", 4.0))
    ]
    tabla = model_summary.resumen(_long(filas), "rmse")

    assert model_summary.mejor(tabla, "rmse")[(config.ALL_SERIES[0], "test")] == "b"


def test_diferencia_contra_la_referencia():
    filas = [
        ("a", config.ALL_SERIES[0], "test", "test", "rmse_pond", 10.0),
        ("a", config.ALL_SERIES[1], "test", "test", "rmse_pond", 20.0),
        ("b", config.ALL_SERIES[0], "test", "test", "rmse_pond", 12.0),
        ("b", config.ALL_SERIES[1], "test", "test", "rmse_pond", 18.0),
    ]
    tabla = model_summary.resumen(_long(filas), "rmse_pond")

    assert model_summary.diferencia(tabla, "a", "b") == pytest.approx(0.0)
    assert model_summary.diferencia(tabla, "a", "sin-datos") is None


def test_icap_resumen_sin_ref(datos_sinteticos):
    from sinca.dashboard import models

    campanas = tuple(datos_sinteticos["training"]["baseline"])
    tabla = models.load_table(campanas, compare.TODAS).tabla

    out = model_summary.icap_resumen(tabla)

    assert set(out["campana"]) == set(campanas)
    assert list(out["metrica"].unique()) == list(model_summary.ICAP_METRICAS)
    enc = out[(out["campana"] == campanas[0]) & (out["metrica"] == "recall")].iloc[0]
    assert not pd.isna(enc["valid"])
    assert not pd.isna(enc["test"])


def test_promedio_coincide_con_metricas_parquet(datos_sinteticos):
    from pathlib import Path

    from sinca.dashboard import models

    campanas = tuple(datos_sinteticos["training"]["baseline"])
    tabla = models.load_table(campanas, compare.TODAS).tabla
    out = model_summary.resumen(tabla, "rmse_pond")

    for campana in campanas:
        stored = pd.read_parquet(Path(datos_sinteticos["root"]) / "training" / campana / "metricas.parquet")
        stored = stored[
            (stored["serie"] == model_summary.PROMEDIO)
            & (stored["ventana"] == "media")
            & (stored["metrica"] == "rmse_pond")
        ].set_index("tramo")
        fila = _fila(out, campana, model_summary.PROMEDIO)
        assert fila["valid"] == pytest.approx(float(stored.loc["valid", "valor"]))
        assert fila["test"] == pytest.approx(float(stored.loc["test", "valor"]))


@pytest.mark.real
@pytest.mark.skipif(not REAL.is_dir(), reason="sin data/training/ real")
def test_resumen_real_coincide_con_baseline(monkeypatch):
    from sinca.dashboard import models
    from sinca.dashboard.calc import campaigns

    monkeypatch.setenv("SINCA_DATA_DIR", "data")
    st.cache_data.clear()

    result = models.load_table(campaigns.BASELINE, compare.COMUNES)
    out = model_summary.resumen(result.tabla, "rmse_pond")

    assert result.error is None
    valid = [round(_fila(out, name, model_summary.PROMEDIO)["valid"], 2) for name in campaigns.BASELINE]
    test = [round(_fila(out, name, model_summary.PROMEDIO)["test"], 2) for name in campaigns.BASELINE]
    assert valid == [18.46, 19.41, 19.28]
    assert test == [25.11, 23.58, 23.26]
