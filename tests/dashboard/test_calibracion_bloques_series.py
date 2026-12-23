"""Tests sintéticos de Bloques y Series de Calibración (P6)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard.calc import calibracion, series_calibracion
from sinca.dashboard.pages.calibracion import bloques as pagina_bloques
from sinca.dashboard.pages.calibracion import series as pagina_series
from sinca.train import config

TZ = "America/Santiago"
SLUGS = tuple(config.ALL_SERIES)
RUNNER = Path(__file__).with_name("_page_runner.py")

BLOQUES_AE = {
    "2023-02": {
        "pares_train": 100,
        "pares_perdidos": 30,
        "pares_perdidos_pct": 30.0,
        "filas_calibracion": {"pm25-plc2": 10},
        "dias_episodio": {"pm25-plc2": 4, "pm10-plc2": 1},
    },
    "2023-01": {
        "pares_train": 200,
        "pares_perdidos": 41,
        "pares_perdidos_pct": 20.5,
        "filas_calibracion": {"pm25-plc2": 20},
        "dias_episodio": {"pm25-plc2": 7, "pm10-plc2": 0},
    },
}


def _filas(slug: str, offset: float, quitar: tuple[str, ...] = ()) -> pd.DataFrame:
    pollutant = config.SERIES[slug][1]
    valor = 60.0 if pollutant == "pm25" else 200.0
    bloques = (
        ("2023-01", "valid", "2023-03-31 23:00"),
        ("2023-01", "valid", "2023-04-01 00:00"),
        ("2023-01", "valid", "2023-04-01 01:00"),
        ("2023-01", "valid", "2023-09-15 23:00"),
        ("2023-01", "valid", "2023-09-16 00:00"),
        ("test", "test", "2026-01-10 00:00"),
    )
    filas = []
    for ventana, tramo, dia in bloques:
        if dia in quitar:
            continue
        stamp = pd.Timestamp(dia, tz=TZ)
        filas.append(
            {
                "ventana": ventana,
                "tramo": tramo,
                "timestamp": stamp,
                "y_true": valor,
                "y_pred": valor + float(offset),
            }
        )
    frame = pd.DataFrame(filas)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


def _campana(
    root: Path,
    carpeta: str,
    nombre: str,
    *,
    bloques: dict | None = None,
    quitar_bc: tuple[str, ...] = (),
    quitar_cal: tuple[str, ...] = (),
) -> Path:
    folder = root / "training" / carpeta
    folder.mkdir(parents=True)
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "nombre": nombre,
                "campana": carpeta,
                "modelo": "dmd_entradas",
                "params": {"calibracion": {"modo": "final"}},
                "series": "todas",
            }
        ),
        encoding="utf-8",
    )
    for slug in SLUGS:
        run = folder / slug
        run.mkdir()
        _filas(slug, 1.0, quitar_cal).to_parquet(
            run / "predictions.parquet", index=False
        )
        _filas(slug, 2.0, quitar_bc).to_parquet(
            run / "predictions_bc.parquet", index=False
        )
    zona = folder / "zona"
    zona.mkdir()
    doc: dict = {"modo": "final", "filas": []}
    if bloques is not None:
        doc["bloques"] = bloques
    (zona / "calibracion.json").write_text(json.dumps(doc), encoding="utf-8")
    return folder


def _visible_legado(root: Path, nombre: str, modelo: str) -> None:
    folder = root / "training" / f"{nombre}-20260101-0000"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "nombre": nombre,
                "campana": folder.name,
                "modelo": modelo,
                "params": {},
                "series": "todas",
            }
        ),
        encoding="utf-8",
    )


@pytest.fixture(scope="session")
def raiz_bloques_series(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("bloques_series")
    _visible_legado(root, "dmdc", "dmd_entradas")
    _visible_legado(root, "ae_b0", "ae_dmd")
    (root / "dashboard-modelos.json").write_text(
        json.dumps({"visibles": ["dmdc", "ae_b0"], "sin_selector": []}),
        encoding="utf-8",
    )
    _campana(root, "cal-dmdc-20260101-0001", "cal-dmdc")
    _campana(
        root,
        "cal-ae-b0-20260101-0002",
        "cal-ae-b0",
        bloques=BLOQUES_AE,
        quitar_bc=("2023-04-01 01:00",),
        quitar_cal=("2023-04-01 00:00",),
    )
    return root


def test_bloques_dmdc_sin_bloques(raiz_bloques_series):
    bloques = calibracion.bloques_modelo(raiz_bloques_series, "dmdc")

    assert bloques.campana == "cal-dmdc-20260101-0001"
    assert bloques.ventanas == ()
    assert bloques.texto_sin_bloques == "no aplica: calibra con todo el train"


def test_bloques_ae_por_ventana_y_dias_por_serie(raiz_bloques_series):
    bloques = calibracion.bloques_modelo(raiz_bloques_series, "ae_b0")

    assert bloques.campana == "cal-ae-b0-20260101-0002"
    assert [item.ventana for item in bloques.ventanas] == ["2023-01", "2023-02"]
    primera = bloques.ventanas[0]
    assert primera.pares_train == 200
    assert primera.pares_perdidos == 41
    assert primera.pares_perdidos_pct == pytest.approx(20.5)
    assert primera.dias_episodio == {"pm25-plc2": 7, "pm10-plc2": 0}

    tabla = pagina_bloques.tabla_porcentaje(bloques)
    assert list(tabla.index) == ["2023-01", "2023-02"]
    assert tabla.loc["2023-02", "pares_perdidos_pct"] == pytest.approx(30.0)
    dias = pagina_bloques.tabla_dias(bloques)
    assert list(dias.columns) == ["pm25-plc2", "pm10-plc2"]
    assert dias.loc["2023-01", "pm25-plc2"] == 7


def test_serie_combinada_y_filas_faltantes(raiz_bloques_series):
    modelo = series_calibracion.cargar_modelo(raiz_bloques_series, "ae_b0")

    assert modelo.campana_bc == "cal-ae-b0-20260101-0002@bc"
    assert modelo.campana_calibrada == "cal-ae-b0-20260101-0002"
    datos = series_calibracion.recortar(
        modelo.datos, "2023-01", "pm25-plc2"
    )
    assert len(datos) == 5
    assert list(datos.columns) == list(series_calibracion.COLUMNAS_SERIE)
    assert datos["y_true"].notna().all()
    assert int(datos["y_bc"].isna().sum()) == 1
    assert int(datos["y_calibrado"].isna().sum()) == 1
    stamps = list(pd.to_datetime(datos["timestamp"]).dt.tz_convert(TZ).dt.strftime("%Y-%m-%d %H:%M"))
    assert "2023-04-01 01:00" in stamps
    assert "2023-04-01 00:00" in stamps

    test = series_calibracion.recortar(modelo.datos, "test", "pm25-plc2")
    assert len(test) == 1
    assert list(series_calibracion.opciones_ventana(modelo.datos)) == [
        "2023-01",
        "test",
    ]


def test_umbral_y_gec(raiz_bloques_series):
    assert series_calibracion.umbral("pm25-plc2") == pytest.approx(50.0)
    assert series_calibracion.umbral("pm10-plc2") == pytest.approx(150.0)

    stamps = [
        pd.Timestamp("2023-03-31 23:00", tz=TZ),
        pd.Timestamp("2023-04-01 00:00", tz=TZ),
        pd.Timestamp("2023-04-01 01:00", tz=TZ),
        pd.Timestamp("2023-09-15 23:00", tz=TZ),
        pd.Timestamp("2023-09-16 00:00", tz=TZ),
    ]
    assert list(series_calibracion.mascara_gec(stamps)) == [
        False,
        True,
        True,
        True,
        False,
    ]
    franjas = series_calibracion.franjas_gec(stamps)
    assert len(franjas) == 1
    assert franjas[0][0] == stamps[1]
    assert franjas[0][1] == stamps[3]


def test_figura_series_umbral_y_franjas():
    datos = pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-04-01", periods=3, freq="h", tz=TZ),
            "y_true": [40.0, 60.0, 70.0],
            "y_bc": [45.0, 65.0, 75.0],
            "y_calibrado": [42.0, 62.0, 72.0],
        }
    )
    franjas = [(datos["timestamp"].iloc[0], datos["timestamp"].iloc[2])]

    fig = pagina_series.figura(datos, 50.0, franjas)

    assert [trace.name for trace in fig.data] == [
        "observado",
        "@bc (sin calibrar)",
        "calibrado",
    ]
    assert any("Umbral 50" in anotacion.text for anotacion in fig.layout.annotations)
    franjas_dibujadas = [
        shape for shape in fig.layout.shapes if shape.fillcolor == "orange"
    ]
    assert len(franjas_dibujadas) == 1


@pytest.fixture()
def pagina_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def test_pagina_bloques_sintetica(
    pagina_limpia, raiz_bloques_series, monkeypatch
):
    monkeypatch.setenv("SINCA_DATA_DIR", str(raiz_bloques_series))
    monkeypatch.setenv("DASH_PAGE", "calibracion_bloques")
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()

    assert not at.exception
    assert {item.value for item in at.subheader} >= {"DMDc", "AE β0"}
    assert any("no aplica" in item.value for item in at.info)
    assert len(at.dataframe) == 2


def test_pagina_series_sintetica(
    pagina_limpia, raiz_bloques_series, monkeypatch
):
    monkeypatch.setenv("SINCA_DATA_DIR", str(raiz_bloques_series))
    monkeypatch.setenv("DASH_PAGE", "calibracion_series")
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()

    assert not at.exception
    assert {item.value for item in at.subheader} >= {"DMDc", "AE β0"}
    assert at.selectbox(key="cal_ventana").value == "test"
    at.selectbox(key="cal_ventana").set_value("2023-01").run()
    assert not at.exception
    assert at.selectbox(key="cal_serie").value in SLUGS
