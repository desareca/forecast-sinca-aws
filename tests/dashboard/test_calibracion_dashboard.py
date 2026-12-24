"""Tests sintéticos de Calibración: versiones, IC y coeficientes (design 5)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard.calc import calibracion, coeficientes, visibles
from sinca.dashboard.pages.calibracion import coeficientes as pagina_coef
from sinca.dashboard.pages.calibracion import resumen as pagina_resumen
from sinca.train import config

TZ = "America/Santiago"
SLUGS = tuple(config.ALL_SERIES)
RUNNER = Path(__file__).with_name("_page_runner.py")


def _base(slug: str) -> pd.DataFrame:
    """Predicciones base: 2 ventanas valid y 1 test, 48 h por ventana."""
    pollutant = config.SERIES[slug][1]
    valor = 60.0 if pollutant == "pm25" else 200.0
    bloques = (
        ("2023-01", "valid", "2023-01-10"),
        ("2023-02", "valid", "2023-02-10"),
        ("test", "test", "2026-01-10"),
    )
    filas = []
    for ventana, tramo, dia in bloques:
        index = pd.date_range(pd.Timestamp(dia, tz=TZ), periods=48, freq="h")
        for stamp in index:
            filas.append(
                {
                    "ventana": ventana,
                    "tramo": tramo,
                    "timestamp": stamp,
                    "y_true": valor,
                }
            )
    frame = pd.DataFrame(filas)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"])
    return frame


def _zona(folder: Path, archivo: str, doc: dict) -> None:
    zona = folder / "zona"
    zona.mkdir(exist_ok=True)
    (zona / archivo).write_text(json.dumps(doc), encoding="utf-8")


def _modelo_versiones(
    root: Path,
    carpeta: str,
    nombre: str,
    offsets: dict[str, float],
    *,
    modelo: str = "dmd_entradas",
) -> Path:
    """Modelo visible con salidas por versión (archivo -> offset)."""
    folder = root / "training" / carpeta
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "nombre": nombre,
                "campana": carpeta,
                "modelo": modelo,
                "params": {},
                "series": "todas",
            }
        ),
        encoding="utf-8",
    )
    for slug in SLUGS:
        run = folder / slug
        run.mkdir(exist_ok=True)
        base = _base(slug)
        for archivo, offset in offsets.items():
            frame = base.assign(y_pred=base["y_true"] + float(offset))
            frame.to_parquet(run / archivo, index=False)
    return folder


@pytest.fixture(scope="session")
def raiz_calibracion(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("calibracion")
    ae = _modelo_versiones(
        root,
        "rl-ae-mlp-20260101-0001",
        "rl-ae-mlp",
        {
            "predictions.parquet": 2.0,
            "predictions_v0.parquet": 1.0,
            "predictions_v241.parquet": 0.5,
        },
        modelo="ae_dmd",
    )
    khp = _modelo_versiones(
        root,
        "rl-khp-ridge-20260101-0002",
        "rl-khp-ridge",
        {
            "predictions.parquet": 2.0,
            "predictions_v0.parquet": 1.0,
            "predictions_v241.parquet": 0.5,
            "predictions_x5.parquet": 2.5,
            "predictions_x5_v0.parquet": 1.5,
            "predictions_x5_v241.parquet": 1.0,
        },
        modelo="koopman_hp",
    )
    dmd = _modelo_versiones(
        root,
        "dmda-meteo-sin-pesos-20260101-0003",
        "dmda-meteo-sin-pesos",
        {
            "predictions.parquet": 2.0,
            "predictions_v0.parquet": 1.0,
            "predictions_v241.parquet": 0.5,
        },
        modelo="dmd_entradas",
    )
    _zona(
        ae,
        "calibracion_v0.json",
        {
            "modo": "v0",
            "filas": [
                {"ventana": "2023-01", "serie": "pm25-plc2", "a": -1.0, "b": 1.1, "n": 100},
                {"ventana": "2023-02", "serie": "pm25-plc2", "a": -2.0, "b": 1.3, "n": 100},
                {"ventana": "2023-01", "serie": "pm25-nie", "a": -0.5, "b": 1.05, "n": 100},
            ],
        },
    )
    _zona(
        ae,
        "calibracion_v241.json",
        {
            "modo": "v241",
            "filas": [
                {"ventana": "2023-01", "serie": "pm25-plc2", "a": -1.5, "b": 1.2, "c": 0.2, "n": 100},
                {"ventana": "2023-02", "serie": "pm25-plc2", "a": -2.5, "b": 1.4, "c": 0.4, "n": 100},
            ],
        },
    )
    _zona(
        khp,
        "calibracion_v0.json",
        {
            "modo": "v0",
            "filas": [
                {"ventana": "2023-01", "combo": "x1_sigmoide", "serie": "pm25-plc2", "a": -0.1, "b": 1.0, "n": 100},
                {"ventana": "2023-01", "combo": "x5_sigmoide", "serie": "pm25-plc2", "a": -0.5, "b": 1.2, "n": 100},
            ],
        },
    )
    _zona(
        khp,
        "calibracion_v241.json",
        {
            "modo": "v241",
            "filas": [
                {"ventana": "2023-01", "combo": "x1_sigmoide", "serie": "pm25-plc2", "a": -0.2, "b": 1.1, "c": 0.1, "n": 100},
                {"ventana": "2023-01", "combo": "x5_sigmoide", "serie": "pm25-plc2", "a": -0.6, "b": 1.3, "c": 0.3, "n": 100},
            ],
        },
    )
    _zona(
        dmd,
        "calibracion_v0.json",
        {
            "modo": "v0",
            "filas": [
                {"ventana": "2023-01", "serie": "pm25-plc2", "a": -1.0, "b": 1.1, "n": 100},
            ],
        },
    )
    _zona(
        dmd,
        "calibracion_v241.json",
        {
            "modo": "v241",
            "filas": [
                {"ventana": "2023-01", "serie": "pm25-plc2", "a": -1.5, "b": 1.2, "c": 0.2, "n": 100},
            ],
        },
    )
    (root / "dashboard-modelos.json").write_text(
        json.dumps(
            {
                "visibles": [
                    "rl-ae-mlp",
                    "rl-khp-ridge",
                    "rl-khp-ridge@x5",
                    "dmda-meteo-sin-pesos",
                ],
                "sin_selector": [],
            }
        ),
        encoding="utf-8",
    )
    return root


@pytest.fixture(scope="session")
def raiz_resumen(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("resumen")
    _modelo_versiones(
        root,
        "modelo-a-20260101-0001",
        "modelo-a",
        {
            "predictions.parquet": 2.0,
            "predictions_v0.parquet": 1.0,
            "predictions_v241.parquet": 0.5,
        },
    )
    _modelo_versiones(
        root,
        "modelo-b-20260101-0002",
        "modelo-b",
        {
            "predictions.parquet": 2.0,
            "predictions_v0.parquet": 2.0,
            "predictions_v241.parquet": 2.0,
        },
    )
    (root / "dashboard-modelos.json").write_text(
        json.dumps({"visibles": ["modelo-a", "modelo-b"], "sin_selector": []}),
        encoding="utf-8",
    )
    return root


def test_resumen_tres_versiones_y_metricas(raiz_resumen):
    modelo = calibracion.resumen_modelo(raiz_resumen, "modelo-a")

    assert modelo.nombre == "modelo-a"
    assert [version.version for version in modelo.versiones] == list(
        visibles.CALIBRACIONES
    )
    assert [version.campana for version in modelo.versiones] == [
        "modelo-a-20260101-0001",
        "modelo-a-20260101-0001@v0",
        "modelo-a-20260101-0001@v241",
    ]
    assert modelo.comunes == len(SLUGS) * (2 * 48 + 48)
    for version, rmse in zip(modelo.versiones, (2.0, 1.0, 0.5)):
        for tramo in ("valid", "test"):
            metrica = version.metricas[tramo]
            assert metrica.rmse_pond == pytest.approx(rmse, abs=1e-9)
            assert metrica.rmse == pytest.approx(rmse, abs=1e-9)
            assert metrica.sesgo == pytest.approx(rmse, abs=1e-9)
            assert metrica.sesgo_picos == pytest.approx(rmse, abs=1e-9)
            assert metrica.f1 == pytest.approx(1.0)
            assert metrica.recall == pytest.approx(1.0)
            assert metrica.precision == pytest.approx(1.0)
            assert metrica.fn == 0 and metrica.fp == 0

    sin_calibrar = modelo.versiones[0]
    assert all(valor is None for valor in sin_calibrar.diferencias.values())
    v0 = modelo.versiones[1]
    for tramo in ("valid", "test"):
        diferencia = v0.diferencias[tramo]
        assert diferencia.rmse_pond.dif == pytest.approx(-1.0, abs=1e-9)
        assert diferencia.rmse_pond.lo < 0 and diferencia.rmse_pond.hi < 0
        assert diferencia.rmse_pond.incluye_cero is False
        assert diferencia.f1.dif == pytest.approx(0.0)
        assert diferencia.f1.incluye_cero is True
        assert diferencia.n_boot == 1000 and diferencia.seed == 0


def test_ic_diferencia_cero_dentro_del_intervalo(raiz_resumen):
    modelo = calibracion.resumen_modelo(raiz_resumen, "modelo-b")

    for version in modelo.versiones[1:]:
        for tramo in ("valid", "test"):
            diferencia = version.diferencias[tramo]
            assert diferencia is not None
            assert diferencia.rmse_pond.dif == pytest.approx(0.0)
            assert diferencia.rmse_pond.lo == pytest.approx(0.0)
            assert diferencia.rmse_pond.hi == pytest.approx(0.0)
            assert diferencia.rmse_pond.incluye_cero is True
            assert diferencia.f1.dif == pytest.approx(0.0)
            assert diferencia.f1.incluye_cero is True


def test_coeficientes_v0_y_v241(raiz_calibracion):
    fuentes = coeficientes.fuentes_modelo(raiz_calibracion, "rl-ae-mlp")

    assert list(fuentes) == ["v0", "v241"]
    v0 = fuentes["v0"]
    por_ventana = coeficientes.por_ventana(v0.filas, "pm25-plc2")
    assert list(por_ventana["ventana"]) == ["2023-01", "2023-02"]
    assert list(por_ventana["a"]) == pytest.approx([-1.0, -2.0])
    assert list(por_ventana["b"]) == pytest.approx([1.1, 1.3])
    assert list(por_ventana["c"]) == pytest.approx([0.0, 0.0])

    v241 = fuentes["v241"]
    por_ventana = coeficientes.por_ventana(v241.filas, "pm25-plc2")
    assert list(por_ventana["a"]) == pytest.approx([-1.5, -2.5])
    assert list(por_ventana["b"]) == pytest.approx([1.2, 1.4])
    assert list(por_ventana["c"]) == pytest.approx([0.2, 0.4])
    assert list(coeficientes.por_ventana(v0.filas, "pm25-nie")["b"]) == pytest.approx([1.05])

    una = coeficientes.por_ventana(v241.filas, "pm25-plc2", ventana="2023-02")
    assert list(una["ventana"]) == ["2023-02"]
    assert float(una["b"].iloc[0]) == pytest.approx(1.4)


def test_combo_por_entrada(raiz_calibracion):
    x5 = coeficientes.fuentes_modelo(raiz_calibracion, "rl-khp-ridge@x5")
    x1 = coeficientes.fuentes_modelo(raiz_calibracion, "rl-khp-ridge")

    assert set(x5["v0"].filas["combo"]) == {"x5_sigmoide"}
    assert set(x1["v0"].filas["combo"]) == {"x1_sigmoide"}
    assert list(coeficientes.por_ventana(x5["v241"].filas, "pm25-plc2")["c"]) == pytest.approx([0.3])
    assert list(coeficientes.por_ventana(x1["v241"].filas, "pm25-plc2")["c"]) == pytest.approx([0.1])


def test_coeficientes_filtros_ventana_combo_y_serie():
    frame = pd.DataFrame(
        [
            {"ventana": "2023-01", "serie": "pm25-plc2", "semilla": 0, "combo": "x1_sigmoide", "corte": 15, "a": 0.0, "b": 1.0, "c": 0.0},
            {"ventana": "2023-01", "serie": "pm25-plc2", "semilla": 1, "combo": "x5_sigmoide", "corte": 30, "a": 0.0, "b": 1.1, "c": 0.2},
        ]
    )
    assert coeficientes.opciones_combo(frame) == ["x1_sigmoide", "x5_sigmoide"]
    assert coeficientes.opciones_corte(frame) == [15, 30]
    assert coeficientes.opciones_semilla(frame) == [0, 1]
    filtrado = coeficientes.filtrar(frame, semilla=1, combo="x5_sigmoide", corte=30)
    assert len(filtrado) == 1
    assert float(filtrado["b"].iloc[0]) == pytest.approx(1.1)


def test_figura_junta_v0_y_v241_en_ventanas():
    ventanas = ["2023-01", "2023-02", "test"]
    datos = {
        "V0": pd.DataFrame(
            {
                "ventana": ventanas,
                "a": [-1.0, -2.0, -3.0],
                "b": [1.1, 1.3, 1.2],
                "c": [0.0, 0.0, 0.0],
            }
        ),
        "V2+V4+V1": pd.DataFrame(
            {
                "ventana": ["2023-01", "test"],
                "a": [-1.5, -3.5],
                "b": [1.2, 1.3],
                "c": [0.2, 0.3],
            }
        ),
    }
    fig = pagina_coef.figura(datos)

    assert len(fig.data) == 6
    assert {trace.name for trace in fig.data} == {"V0", "V2+V4+V1"}
    for trace in fig.data:
        assert list(trace.x) == ventanas
    v241_a = [trace for trace in fig.data if trace.name == "V2+V4+V1"][0]
    assert float(v241_a.y[0]) == pytest.approx(-1.5)
    assert pd.isna(v241_a.y[1])
    textos = {anotacion.text for anotacion in fig.layout.annotations}
    assert {"b = 1", "b = 2"} <= textos


@pytest.fixture()
def pagina_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def test_pagina_resumen_con_datos_sinteticos(
    pagina_limpia, raiz_resumen, monkeypatch
):
    monkeypatch.setenv("SINCA_DATA_DIR", str(raiz_resumen))
    monkeypatch.setenv("DASH_PAGE", "calibracion_resumen")
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()

    assert not at.exception
    assert at.toggle(key="cal_resumen_abrir_modelo-a").value is True
    assert at.toggle(key="cal_resumen_abrir_modelo-b").value is False
    assert "modelo-a" in {item.value for item in at.subheader}
    assert "modelo-b" not in {item.value for item in at.subheader}
    at.toggle(key="cal_resumen_abrir_modelo-b").set_value(True).run()
    assert not at.exception
    assert {item.value for item in at.subheader} >= {"modelo-a", "modelo-b"}
    tablas = [item.value for item in at.dataframe]
    metricas = [
        tabla for tabla in tablas if list(tabla.index) == list(visibles.CALIBRACIONES)
    ]
    assert metricas
    assert "valid rmse_pond" in metricas[0].columns
    assert "test precision" in metricas[0].columns
    assert any("Δ F1" in tabla.columns for tabla in tablas)
    assert not any("Veredicto D65" in tabla.columns for tabla in tablas)


def test_pagina_coeficientes_controles_por_modelo(
    pagina_limpia, raiz_calibracion, monkeypatch
):
    monkeypatch.setenv("SINCA_DATA_DIR", str(raiz_calibracion))
    monkeypatch.setenv("DASH_PAGE", "calibracion_coeficientes")
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()

    assert not at.exception
    assert at.toggle(key="cal_coef_abrir_rl-ae-mlp").value is True
    assert at.toggle(key="cal_coef_abrir_dmda-meteo-sin-pesos").value is False
    assert "rl-ae-mlp" in {item.value for item in at.subheader}
    at.toggle(key="cal_coef_abrir_dmda-meteo-sin-pesos").set_value(True).run()
    assert not at.exception
    assert {item.value for item in at.subheader} >= {
        "rl-ae-mlp",
        "dmda-meteo-sin-pesos",
    }
    claves = {widget.key for widget in at.selectbox}
    for modelo_id in ("rl-ae-mlp", "dmda-meteo-sin-pesos"):
        assert at.selectbox(key=f"coef_{modelo_id}_serie").value
        assert f"coef_{modelo_id}_ventana" not in claves
    otro_antes = at.selectbox(key="coef_dmda-meteo-sin-pesos_serie").value
    at.selectbox(key="coef_rl-ae-mlp_serie").set_value("pm25-nie").run()
    assert not at.exception
    assert at.selectbox(key="coef_dmda-meteo-sin-pesos_serie").value == otro_antes
    assert at.selectbox(key="coef_rl-ae-mlp_serie").value == "pm25-nie"


def test_paginas_calibracion_cargan_solo_el_modelo_abierto(
    pagina_limpia, raiz_resumen, monkeypatch
):
    from sinca.dashboard import models as dashboard_models

    llamadas: list[str] = []
    original = dashboard_models.load_resumen_calibracion

    def espia(modelo_id, *args, **kwargs):
        llamadas.append(modelo_id)
        return original(modelo_id, *args, **kwargs)

    monkeypatch.setattr(dashboard_models, "load_resumen_calibracion", espia)
    monkeypatch.setenv("SINCA_DATA_DIR", str(raiz_resumen))
    monkeypatch.setenv("DASH_PAGE", "calibracion_resumen")
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()

    assert not at.exception
    assert llamadas == ["modelo-a"]
    llamadas.clear()
    at.toggle(key="cal_resumen_abrir_modelo-b").set_value(True).run()
    assert not at.exception
    assert llamadas == ["modelo-a", "modelo-b"]


@pytest.mark.parametrize("metrica", ("sesgo_picos", "rmse_picos"))
def test_resumen_picos_promedia_las_series_con_picos(metrica):
    filas = []
    for indice, serie in enumerate(SLUGS):
        for ventana, valor in (("2023-01", 10.0), ("2023-02", 20.0)):
            filas.append(
                {
                    "campana": "modelo",
                    "base": "comunes",
                    "serie": serie,
                    "ventana": ventana,
                    "tramo": "valid",
                    "metrica": metrica,
                    "valor": valor,
                    "n": 1,
                }
            )
        if serie != SLUGS[-1]:
            filas.append(
                {
                    "campana": "modelo",
                    "base": "comunes",
                    "serie": serie,
                    "ventana": "test",
                    "tramo": "test",
                    "metrica": metrica,
                    "valor": float(indice + 1),
                    "n": 1,
                }
            )
    # La última serie solo tiene un pico en valid y ninguno en test.
    filas = [fila for fila in filas if fila["serie"] != SLUGS[-1]]
    filas.append(
        {
            "campana": "modelo",
            "base": "comunes",
            "serie": SLUGS[-1],
            "ventana": "2023-01",
            "tramo": "valid",
            "metrica": metrica,
            "valor": 100.0,
            "n": 1,
        }
    )
    tabla = pd.DataFrame(filas)

    valid = calibracion._metricas_de_tabla(tabla, "valid")
    test = calibracion._metricas_de_tabla(tabla, "test")

    assert getattr(valid, metrica) == pytest.approx((5 * 15.0 + 100.0) / 6)
    assert getattr(test, metrica) == pytest.approx(3.0)
