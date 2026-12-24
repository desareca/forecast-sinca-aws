"""Tests sintéticos de Bloques y Series de Calibración (design 5)."""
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
    modelo: str = "dmd_entradas",
    bloques: dict | None = None,
    quitar_v0: tuple[str, ...] = (),
    quitar_v241: tuple[str, ...] = (),
) -> Path:
    folder = root / "training" / carpeta
    folder.mkdir(parents=True)
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "nombre": nombre,
                "campana": carpeta,
                "modelo": modelo,
                "params": {"calibracion": {"modo": "apartar"}},
                "series": "todas",
            }
        ),
        encoding="utf-8",
    )
    for slug in SLUGS:
        run = folder / slug
        run.mkdir()
        _filas(slug, 1.0).to_parquet(run / "predictions.parquet", index=False)
        _filas(slug, 2.0, quitar_v0).to_parquet(
            run / "predictions_v0.parquet", index=False
        )
        _filas(slug, 3.0, quitar_v241).to_parquet(
            run / "predictions_v241.parquet", index=False
        )
    zona = folder / "zona"
    zona.mkdir()
    if bloques is not None:
        (zona / "bloques.json").write_text(
            json.dumps({"h": 144, "ventanas": bloques}), encoding="utf-8"
        )
    return folder


@pytest.fixture(scope="session")
def raiz_bloques_series(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("bloques_series")
    _campana(
        root,
        "rl-ae-mlp-20260101-0001",
        "rl-ae-mlp",
        modelo="ae_dmd",
        bloques=BLOQUES_AE,
        quitar_v0=("2023-04-01 00:00",),
        quitar_v241=("2023-04-01 01:00",),
    )
    _campana(
        root,
        "dmda-meteo-sin-pesos-20260101-0002",
        "dmda-meteo-sin-pesos",
        modelo="dmd_entradas",
    )
    (root / "dashboard-modelos.json").write_text(
        json.dumps(
            {
                "visibles": ["rl-ae-mlp", "dmda-meteo-sin-pesos"],
                "sin_selector": [],
            }
        ),
        encoding="utf-8",
    )
    return root


def test_bloques_dmdc_sin_bloques(raiz_bloques_series):
    bloques = calibracion.bloques_modelo(
        raiz_bloques_series, "dmda-meteo-sin-pesos"
    )

    assert bloques.campana == "dmda-meteo-sin-pesos-20260101-0002"
    assert bloques.ventanas == ()
    assert bloques.texto_sin_bloques == "no aplica: calibra con todo el train"


def test_bloques_ae_por_ventana_y_dias_por_serie(raiz_bloques_series):
    bloques = calibracion.bloques_modelo(raiz_bloques_series, "rl-ae-mlp")

    assert bloques.campana == "rl-ae-mlp-20260101-0001"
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


def test_altura_tabla_por_filas():
    assert pagina_bloques.altura_tabla(3) < pagina_bloques.altura_tabla(37)
    assert pagina_bloques.altura_tabla(37) - pagina_bloques.altura_tabla(3) == (
        pagina_bloques.ALTO_FILA * 34
    )


def test_serie_combinada_y_filas_faltantes(raiz_bloques_series):
    modelo = series_calibracion.cargar_serie(
        raiz_bloques_series, "rl-ae-mlp", "2023-01", "pm25-plc2"
    )

    assert modelo.campanas == {
        "sin calibrar": "rl-ae-mlp-20260101-0001",
        "V0": "rl-ae-mlp-20260101-0001@v0",
        "V2+V4+V1": "rl-ae-mlp-20260101-0001@v241",
    }
    datos = series_calibracion.recortar(
        modelo.datos, "2023-01", "pm25-plc2"
    )
    assert len(datos) == 5
    assert list(datos.columns) == list(series_calibracion.COLUMNAS_SERIE)
    assert datos["y_true"].notna().all()
    assert int(datos["y_sin_calibrar"].isna().sum()) == 0
    assert int(datos["y_v0"].isna().sum()) == 1
    assert int(datos["y_v241"].isna().sum()) == 1
    stamps = list(pd.to_datetime(datos["timestamp"]).dt.tz_convert(TZ).dt.strftime("%Y-%m-%d %H:%M"))
    assert "2023-04-01 01:00" in stamps
    assert "2023-04-01 00:00" in stamps
    assert set(modelo.datos["ventana"]) == {"2023-01"}
    assert set(modelo.datos["tramo"]) == {"valid"}
    assert set(modelo.datos["serie"]) == {"pm25-plc2"}

    test = series_calibracion.cargar_serie(
        raiz_bloques_series, "rl-ae-mlp", "test", "pm25-plc2"
    )
    assert len(test.datos) == 1
    assert set(test.datos["tramo"]) == {"test"}
    assert set(test.datos["serie"]) == {"pm25-plc2"}


def test_serie_lee_solo_la_serie_y_el_tramo(raiz_bloques_series, monkeypatch):
    lecturas = []
    original = series_calibracion.pq.read_table

    def espia(path, *args, **kwargs):
        lecturas.append((Path(path), kwargs.get("filters")))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(series_calibracion.pq, "read_table", espia)
    series_calibracion.cargar_serie(
        raiz_bloques_series, "rl-ae-mlp", "2023-01", "pm25-nie"
    )

    assert len(lecturas) == 3
    for path, filtros in lecturas:
        assert path.parent.name == "pm25-nie"
        assert filtros == [
            ("ventana", "==", "2023-01"),
            ("tramo", "==", "valid"),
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


def _luminancia(color: str) -> float:
    canales = []
    for indice in (1, 3, 5):
        valor = int(color[indice : indice + 2], 16) / 255.0
        canales.append(
            valor / 12.92
            if valor <= 0.03928
            else ((valor + 0.055) / 1.055) ** 2.4
        )
    r, g, b = canales
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def test_figura_series_umbral_y_franjas():
    datos = pd.DataFrame(
        {
            "timestamp": pd.date_range("2023-04-01", periods=3, freq="h", tz=TZ),
            "y_true": [40.0, 60.0, 70.0],
            "y_sin_calibrar": [45.0, 65.0, 75.0],
            "y_v0": [42.0, 62.0, 72.0],
            "y_v241": [41.0, 61.0, 71.0],
        }
    )
    franjas = [(datos["timestamp"].iloc[0], datos["timestamp"].iloc[2])]

    fig = pagina_series.figura(datos, 50.0, franjas)

    assert [trace.name for trace in fig.data] == [
        "observado",
        "sin calibrar",
        "V0",
        "V2+V4+V1",
    ]
    assert any("Umbral 50" in anotacion.text for anotacion in fig.layout.annotations)
    franjas_dibujadas = [
        shape for shape in fig.layout.shapes if shape.fillcolor == "orange"
    ]
    assert len(franjas_dibujadas) == 1

    observado = pagina_series.COLORES["observado"]
    assert observado != "#111827"
    contraste = (_luminancia(observado) + 0.05) / (
        _luminancia(pagina_series.COLOR_FONDO) + 0.05
    )
    assert contraste > 4.5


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
    assert at.toggle(key="cal_bloques_abrir_rl-ae-mlp").value is True
    assert at.toggle(key="cal_bloques_abrir_dmda-meteo-sin-pesos").value is False
    assert "rl-ae-mlp" in {item.value for item in at.subheader}
    assert not any("no aplica" in item.value for item in at.info)
    at.toggle(key="cal_bloques_abrir_dmda-meteo-sin-pesos").set_value(True).run()
    assert not at.exception
    assert {item.value for item in at.subheader} >= {
        "rl-ae-mlp",
        "dmda-meteo-sin-pesos",
    }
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
    assert at.toggle(key="cal_series_abrir_rl-ae-mlp").value is True
    assert at.toggle(key="cal_series_abrir_dmda-meteo-sin-pesos").value is False
    assert "rl-ae-mlp" in {item.value for item in at.subheader}
    at.toggle(key="cal_series_abrir_dmda-meteo-sin-pesos").set_value(True).run()
    assert not at.exception
    assert {item.value for item in at.subheader} >= {
        "rl-ae-mlp",
        "dmda-meteo-sin-pesos",
    }
    for modelo_id in ("rl-ae-mlp", "dmda-meteo-sin-pesos"):
        assert at.selectbox(key=f"cal_series_{modelo_id}_ventana").value == "test"
        assert at.selectbox(key=f"cal_series_{modelo_id}_serie").value in SLUGS
    at.selectbox(key="cal_series_rl-ae-mlp_ventana").set_value("2023-01").run()
    assert not at.exception
    assert (
        at.selectbox(key="cal_series_dmda-meteo-sin-pesos_ventana").value
        == "test"
    )
