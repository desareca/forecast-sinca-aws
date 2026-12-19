"""Tests sintéticos de Calibración: roles, métricas, IC y coeficientes (P6)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard import filters
from sinca.dashboard.calc import calibracion, coeficientes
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


def _campana(
    root: Path,
    carpeta: str,
    nombre: str,
    variantes: dict[str, float],
    *,
    modelo: str = "dmd_entradas",
    params: dict | None = None,
) -> Path:
    folder = root / "training" / carpeta
    folder.mkdir(parents=True)
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "nombre": nombre,
                "campana": carpeta,
                "modelo": modelo,
                "params": params or {},
                "series": "todas",
            }
        ),
        encoding="utf-8",
    )
    for slug in SLUGS:
        run = folder / slug
        run.mkdir()
        base = _base(slug)
        for archivo, offset in variantes.items():
            frame = base.assign(y_pred=base["y_true"] + float(offset))
            frame.to_parquet(run / archivo, index=False)
    return folder


def _zona(folder: Path, archivo: str, doc: dict) -> None:
    zona = folder / "zona"
    zona.mkdir(exist_ok=True)
    (zona / archivo).write_text(json.dumps(doc), encoding="utf-8")


def _montar(root: Path) -> None:
    # DMDc: una carpeta vieja con mismo nombre comprueba que gana la más nueva.
    _campana(
        root,
        "dmda-meteo-cal-sin-pesos-20260101-0000",
        "dmda-meteo-cal-sin-pesos",
        {"predictions.parquet": 4.0},
    )
    _campana(
        root,
        "cal-dmdc-20250101-0000",
        "cal-dmdc",
        {"predictions.parquet": 9.0},
    )
    dmdc = _campana(
        root,
        "cal-dmdc-20260101-0001",
        "cal-dmdc",
        {
            "predictions.parquet": 1.0,
            "predictions_bc.parquet": 2.0,
            "predictions_v241.parquet": 1.0,
        },
    )
    _zona(
        dmdc,
        "calibracion.json",
        {
            "modo": "final",
            "filas": [
                {"ventana": "2023-01", "serie": "pm25-plc2", "a": -1.0, "b": 1.1, "n": 100},
                {"ventana": "2023-02", "serie": "pm25-plc2", "a": -2.0, "b": 1.3, "n": 100},
                {"ventana": "2023-01", "serie": "pm25-nie", "a": -0.5, "b": 1.05, "n": 100},
            ],
        },
    )
    _zona(
        dmdc,
        "calibracion_v241.json",
        {
            "modo": "v241",
            "ajuste": "dmdc",
            "filas": [
                {"ventana": "2023-01", "serie": "pm25-plc2", "a": -1.5, "b": 1.2, "c": 0.2, "n": 100},
                {"ventana": "2023-02", "serie": "pm25-plc2", "a": -2.5, "b": 1.4, "c": 0.4, "n": 100},
            ],
        },
    )

    # AE β0: todos los roles, con G2 control y calibrado.
    _campana(
        root,
        "aedmdg-mlp-b0-20260101-0000",
        "aedmdg-mlp-b0",
        {"predictions.parquet": 4.0},
        modelo="ae_dmd",
    )
    ae = _campana(
        root,
        "cal-ae-b0-20260101-0001",
        "cal-ae-b0",
        {
            "predictions.parquet": 2.0,
            "predictions_bc.parquet": 3.0,
            "predictions_v241.parquet": 1.0,
        },
        modelo="ae_dmd",
    )
    _zona(
        ae,
        "calibracion.json",
        {
            "modo": "final",
            "filas": [
                {"ventana": "2023-01", "semilla": 0, "serie": "pm25-plc2", "a": -0.3, "b": 1.1, "n": 100},
                {"ventana": "2023-02", "semilla": 0, "serie": "pm25-plc2", "a": -0.4, "b": 1.2, "n": 100},
            ],
        },
    )
    _zona(
        ae,
        "calibracion_v241.json",
        {
            "modo": "v241",
            "ajuste": "ae_ensamble",
            "filas": [
                {"ventana": "2023-01", "serie": "pm25-plc2", "a": -0.2, "b": 1.05, "c": 0.1, "n": 100},
            ],
        },
    )
    _campana(
        root,
        "calep-ae-b0-ctl-20260101-0002",
        "calep-ae-b0-ctl",
        {"predictions.parquet": 3.0},
        modelo="ae_dmd",
    )
    calep = _campana(
        root,
        "calep-ae-b0-20260101-0003",
        "calep-ae-b0",
        {"predictions.parquet": 1.0},
        modelo="ae_dmd",
    )
    _zona(
        calep,
        "calibracion.json",
        {
            "modo": "epoca",
            "filas": [
                {
                    "ventana": "2023-01",
                    "semilla": 0,
                    "serie": "pm25-plc2",
                    "a": 0.0,
                    "b": 1.02,
                    "c": 0.5,
                    "n": 100,
                    "epoca": 5,
                },
                {
                    "ventana": "2023-01",
                    "semilla": 1,
                    "serie": "pm25-plc2",
                    "a": 0.0,
                    "b": 1.05,
                    "c": 0.4,
                    "n": 100,
                    "epoca": 7,
                },
                {
                    "ventana": "2023-02",
                    "semilla": 0,
                    "serie": "pm25-plc2",
                    "a": -0.1,
                    "b": 1.03,
                    "c": 0.3,
                    "n": 100,
                    "epoca": 6,
                },
            ],
        },
    )


@pytest.fixture(scope="session")
def raiz_calibracion(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("calibracion")
    _montar(root)
    return root


def test_roles_por_nombre_y_carpeta_mas_nueva(raiz_calibracion):
    roles = calibracion.resolver_roles(raiz_calibracion)

    dmdc = roles["dmdc"]
    assert dmdc == {
        "original": "dmda-meteo-cal-sin-pesos-20260101-0000",
        "alternativa": "cal-dmdc-20260101-0001@bc",
        "g1_v0": "cal-dmdc-20260101-0001",
        "g1_v241": "cal-dmdc-20260101-0001@v241",
    }
    assert "g2_control" not in dmdc and "g2_calibrado" not in dmdc
    ae = roles["ae_b0"]
    assert ae["g2_control"] == "calep-ae-b0-ctl-20260101-0002"
    assert ae["g2_calibrado"] == "calep-ae-b0-20260101-0003"
    assert set(calibracion.modelos_disponibles(raiz_calibracion)) == {
        "dmdc",
        "ae_b0",
    }


def test_rol_faltante_sin_error(tmp_path):
    _campana(
        tmp_path,
        "cal-dmdc-20260101-0001",
        "cal-dmdc",
        {"predictions.parquet": 2.0, "predictions_bc.parquet": 2.0},
    )

    roles = calibracion.resolver_roles(tmp_path)["dmdc"]
    assert roles["g1_v241"] is None
    modelo = calibracion.resumen_modelo(tmp_path, "dmdc")
    assert modelo.roles["g1_v241"].campana is None
    assert modelo.roles["g1_v241"].metricas["valid"] is None
    assert modelo.roles["g1_v0"].metricas["valid"].rmse_pond == pytest.approx(2.0)


def test_metricas_y_diferencia_dmdc(raiz_calibracion):
    modelo = calibracion.resumen_modelo(raiz_calibracion, "dmdc")

    assert list(modelo.roles) == ["original", "alternativa", "g1_v0", "g1_v241"]
    esperado = {"original": 4.0, "alternativa": 2.0, "g1_v0": 1.0, "g1_v241": 1.0}
    for clave, rmse in esperado.items():
        for tramo in ("valid", "test"):
            metrica = modelo.roles[clave].metricas[tramo]
            assert metrica.rmse_pond == pytest.approx(rmse, abs=1e-9)
            assert metrica.f1 == pytest.approx(1.0)
            assert metrica.fn == 0 and metrica.fp == 0
    assert modelo.roles["alternativa"].campana == "cal-dmdc-20260101-0001@bc"

    dif = modelo.roles["g1_v0"].diferencias["valid"]
    assert dif.rmse_pond.dif == pytest.approx(-1.0, abs=1e-9)
    assert dif.rmse_pond.lo < 0 and dif.rmse_pond.hi < 0
    assert dif.rmse_pond.incluye_cero is False
    assert dif.f1.dif == pytest.approx(0.0)
    assert dif.f1.incluye_cero is True
    assert dif.n_boot == 1000 and dif.seed == 0
    assert modelo.roles["g1_v0"].veredicto is not None
    assert modelo.roles["g1_v0"].veredicto.i is True
    assert modelo.roles["g1_v0"].veredicto.texto == "i"
    assert modelo.roles["original"].veredicto is None
    assert modelo.roles["alternativa"].veredicto is None
    assert modelo.roles["original"].diferencias["valid"].rmse_pond.dif == pytest.approx(2.0)


def test_ic_diferencia_cero_dentro_del_intervalo(raiz_calibracion):
    igual = calibracion.cargar_predicciones(
        raiz_calibracion, "cal-dmdc-20260101-0001@bc"
    )
    evaluado = calibracion.evaluar_predicciones(
        {"alternativa": igual, "g1_v241": igual}
    )
    est = evaluado["estadisticas"]

    diferencia = calibracion.diferencia_ic(est["g1_v241"]["valid"], est["alternativa"]["valid"])

    assert diferencia is not None
    assert diferencia.rmse_pond.dif == pytest.approx(0.0)
    assert diferencia.rmse_pond.lo == pytest.approx(0.0)
    assert diferencia.rmse_pond.hi == pytest.approx(0.0)
    assert diferencia.rmse_pond.incluye_cero is True
    veredicto = calibracion.veredicto_d65(
        evaluado["metricas"]["g1_v241"]["valid"],
        evaluado["metricas"]["alternativa"]["valid"],
    )
    assert veredicto is not None and veredicto.mejora is False
    assert veredicto.texto == "no"


def test_ae_grupo2_nota_y_control(raiz_calibracion):
    modelo = calibracion.resumen_modelo(raiz_calibracion, "ae_b0")

    nota = modelo.roles["g1_v241"].nota
    assert nota == calibracion.NOTA_AE_V241
    assert filters.NOTA_AE_V241 == calibracion.NOTA_AE_V241
    tabla = pagina_resumen.tabla_modelo(modelo)
    assert tabla.loc["G1 V2+V4+V1", "nota"] == calibracion.NOTA_AE_V241
    assert modelo.roles["original"].nota is None

    g2 = modelo.roles["g2_calibrado"]
    assert g2.referencia == "g2_control"
    assert g2.metricas["valid"].rmse_pond == pytest.approx(1.0)
    assert modelo.roles["g2_control"].metricas["valid"].rmse_pond == pytest.approx(3.0)
    assert g2.diferencias["valid"].rmse_pond.dif == pytest.approx(-2.0)
    assert g2.veredicto is not None and g2.veredicto.i is True
    tabla_dif = pagina_resumen.tabla_diferencias(modelo)
    assert ("G2 calibrado", "valid") in tabla_dif.index
    assert tabla_dif.loc[("G2 calibrado", "valid"), "Veredicto D65"] == "D65: i"
    assert tabla_dif.loc[("original", "valid"), "Veredicto D65"] == "informa"


def test_coeficientes_v0_y_v241(raiz_calibracion):
    fuentes = coeficientes.fuentes_modelo(raiz_calibracion, "dmdc")

    assert list(fuentes) == ["v0", "v241"]
    v0 = fuentes["v0"]
    assert v0.por_epoca is False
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


def test_coeficientes_g2_por_epoca(raiz_calibracion):
    fuentes = coeficientes.fuentes_modelo(raiz_calibracion, "ae_b0")

    assert "g2" in fuentes
    g2 = fuentes["g2"]
    assert g2.por_epoca is True
    assert coeficientes.opciones_semilla(g2.filas) == [0, 1]
    datos = coeficientes.por_epoca(g2.filas, "2023-01", "pm25-plc2")
    assert list(datos["epoca"]) == [5, 7]
    assert list(datos["c"]) == pytest.approx([0.5, 0.4])

    filtrado = coeficientes.filtrar(g2.filas, ventana="2023-02", serie="pm25-plc2")
    assert list(filtrado["epoca"]) == [6]
    assert list(filtrado["c"]) == pytest.approx([0.3])


def test_coeficientes_filtros_combo_corte_y_serie():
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


def test_figura_marca_b_1_y_b_2():
    datos = pd.DataFrame(
        {
            "ventana": ["2023-01", "2023-02"],
            "a": [-1.0, -2.0],
            "b": [1.1, 1.3],
            "c": [0.2, 0.4],
        }
    )
    fig = pagina_coef.figura(datos, "ventana")

    assert [trace.name for trace in fig.data] == ["a", "b", "c"]
    textos = {anotacion.text for anotacion in fig.layout.annotations}
    assert {"b = 1", "b = 2"} <= textos


@pytest.fixture()
def pagina_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def test_pagina_resumen_con_datos_sinteticos(
    pagina_limpia, raiz_calibracion, monkeypatch
):
    monkeypatch.setenv("SINCA_DATA_DIR", str(raiz_calibracion))
    monkeypatch.setenv("DASH_PAGE", "calibracion_resumen")
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()

    assert not at.exception
    assert {item.value for item in at.subheader} >= {"DMDc", "AE β0"}
    tablas = [item.value for item in at.dataframe]
    assert any(
        "nota" in tabla.columns
        and tabla.loc["G1 V2+V4+V1", "nota"] == calibracion.NOTA_AE_V241
        for tabla in tablas
    )
    assert any("Veredicto D65" in tabla.columns for tabla in tablas)


def test_pagina_coeficientes_con_datos_sinteticos(
    pagina_limpia, raiz_calibracion, monkeypatch
):
    monkeypatch.setenv("SINCA_DATA_DIR", str(raiz_calibracion))
    monkeypatch.setenv("DASH_PAGE", "calibracion_coeficientes")
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()

    assert not at.exception
    assert {item.value for item in at.subheader} >= {"DMDc", "AE β0"}

    at.selectbox(key="coef_fuente").set_value("g2").run()
    assert not at.exception
    assert at.selectbox(key="coef_ventana").value in ("2023-01", "2023-02", "test")
