"""Tests `real` de la calibracion offline (2.3): solo lectura de las 5 `rl-*`.

No corre en `make test`.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.train import calibracion, compare, config, partition

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "training"

AE = ("rl-ae-mlp", "rl-ae-mlp-cal", "rl-ae-conv")
KOOPMAN = ("rl-khp-modal", "rl-khp-ridge")
TODAS = AE + KOOPMAN
DMD = (
    "dmd-sin-pesos",
    "dmd-con-pesos",
    "dmd-cal-sin-pesos",
    "dmd-cal-con-pesos",
    "dmd-meteo-sin-pesos",
    "dmd-meteo-con-pesos",
    "dmd-meteo-cal-sin-pesos",
    "dmda-meteo-sin-pesos",
    "dmda-meteo-cal-sin-pesos",
    "dmda-meteo-log",
)
VENTANAS = set(partition.windows()) | {partition.TEST_WINDOW}
COMBOS = {"x1_sigmoide", "x5_sigmoide"}
CLAVES = list(compare.KEYS)
CAL_DMDC = DATA / "cal-dmdc-20261217-2223"
RHO_OFFLINE = ROOT / "data" / "comparacion" / "rho-dmd-offline.parquet"
RHO_DMDC = ROOT / "data" / "comparacion" / "rho-dmdc.parquet"
CONTROL_RHO = (
    "dmda-meteo-cal-sin-pesos-20261205-1959",
    "dmda-meteo-sin-pesos-20261205-1958",
)


def _script():
    path = ROOT / "scripts" / "calibracion_offline.py"
    spec = importlib.util.spec_from_file_location(
        "calibracion_offline_real", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _disponibles() -> set[str]:
    nombres: set[str] = set()
    if DATA.is_dir():
        for carpeta in DATA.iterdir():
            path = carpeta / "campaign.json"
            if path.is_file():
                nombres.add(json.loads(path.read_text(encoding="utf-8")).get("nombre"))
    return nombres


HAY = all(nombre in _disponibles() for nombre in TODAS)
HAY_DMD = all(nombre in _disponibles() for nombre in DMD)


def _carpeta_calibrada(nombre: str) -> Path:
    carpeta = _script().encontrar_campana(DATA, nombre)
    if not (carpeta / "zona" / "calibracion_v0.json").is_file():
        pytest.skip(f"{nombre} sin calibrar")
    return carpeta


@pytest.mark.real
@pytest.mark.skipif(not HAY, reason="sin las 5 campanas rl en data/")
@pytest.mark.parametrize("nombre", TODAS)
def test_alternas_cargan_con_compare(nombre):
    carpeta = _script().encontrar_campana(DATA, nombre)
    base = compare.load_campaign(DATA, carpeta.name)
    base_x5 = (
        compare.load_campaign(
            DATA, carpeta.name, alterna="x5", nombre=f"{carpeta.name}@x5"
        )
        if nombre in KOOPMAN
        else None
    )
    sufijos = ["v0", "v241"]
    if nombre in KOOPMAN:
        sufijos += ["x5v0", "x5v241"]

    for sufijo in sufijos:
        alterna = compare.load_campaign(
            DATA,
            carpeta.name,
            alterna=sufijo,
            nombre=f"{carpeta.name}@{sufijo}",
        )
        assert alterna.alterna
        assert alterna.metricas is None
        assert set(alterna.predictions["serie"]) == set(config.ALL_SERIES)

        origen = base
        if sufijo.startswith("x5"):
            origen = base_x5
        esperado = origen.predictions.sort_values(CLAVES).reset_index(drop=True)
        actual = alterna.predictions.sort_values(CLAVES).reset_index(drop=True)
        assert len(actual) == len(esperado)
        pd.testing.assert_frame_equal(actual[CLAVES], esperado[CLAVES])
        pd.testing.assert_series_equal(actual["y_true"], esperado["y_true"])
        y_pred = actual["y_pred"].to_numpy(dtype=float)
        assert np.isfinite(y_pred).all()
        assert (y_pred >= 0.0).all()


@pytest.mark.real
@pytest.mark.skipif(not HAY, reason="sin las 5 campanas rl en data/")
@pytest.mark.parametrize("nombre", TODAS)
def test_json_coeficientes(nombre):
    carpeta = _script().encontrar_campana(DATA, nombre)
    zona = carpeta / "zona"
    es_koopman = nombre in KOOPMAN
    esperadas = len(VENTANAS) * len(config.ALL_SERIES) * (2 if es_koopman else 1)

    for archivo, modo in (
        ("calibracion_v0.json", "v0"),
        ("calibracion_v241.json", "v241"),
    ):
        doc = json.loads((zona / archivo).read_text(encoding="utf-8"))
        assert doc["modo"] == modo
        assert doc["alpha"] == pytest.approx(calibracion.ALPHA)
        filas = doc["filas"]
        assert len(filas) == esperadas
        assert {str(fila["ventana"]) for fila in filas} == VENTANAS
        assert {str(fila["serie"]) for fila in filas} == set(config.ALL_SERIES)
        if es_koopman:
            assert {str(fila["combo"]) for fila in filas} == COMBOS
            claves = [
                (str(f["ventana"]), str(f["serie"]), str(f["combo"]))
                for f in filas
            ]
        else:
            assert all("combo" not in fila for fila in filas)
            claves = [(str(f["ventana"]), str(f["serie"])) for f in filas]
        assert len(set(claves)) == esperadas
        for fila in filas:
            assert np.isfinite(fila["a"])
            assert np.isfinite(fila["b"])
            assert isinstance(fila["n"], int) and fila["n"] >= 0
            if modo == "v241":
                assert fila["a"] <= 0.0
                assert fila["b"] >= 1.0
                assert np.isfinite(fila["c"]) and fila["c"] >= 0.0


@pytest.mark.real
@pytest.mark.skipif(not HAY_DMD, reason="sin las 10 DMD/DMDc en data/")
@pytest.mark.parametrize("nombre", DMD)
def test_alternas_dmd_cargan_con_compare(nombre):
    carpeta = _carpeta_calibrada(nombre)
    base = compare.load_campaign(DATA, carpeta.name)
    esperado = base.predictions.sort_values(CLAVES).reset_index(drop=True)
    for sufijo in ("v0", "v241"):
        alterna = compare.load_campaign(
            DATA,
            carpeta.name,
            alterna=sufijo,
            nombre=f"{carpeta.name}@{sufijo}",
        )
        assert alterna.alterna
        assert alterna.metricas is None
        assert set(alterna.predictions["serie"]) == set(config.ALL_SERIES)
        actual = alterna.predictions.sort_values(CLAVES).reset_index(drop=True)
        assert len(actual) == len(esperado)
        pd.testing.assert_frame_equal(actual[CLAVES], esperado[CLAVES])
        pd.testing.assert_series_equal(actual["y_true"], esperado["y_true"])
        y_pred = actual["y_pred"].to_numpy(dtype=float)
        assert np.isfinite(y_pred).all()
        assert (y_pred >= 0.0).all()
    assert not (carpeta / config.ALL_SERIES[0] / "predictions_x5_v0.parquet").exists()


@pytest.mark.real
@pytest.mark.skipif(not HAY_DMD, reason="sin las 10 DMD/DMDc en data/")
@pytest.mark.parametrize("nombre", DMD)
def test_json_coeficientes_dmd(nombre):
    carpeta = _carpeta_calibrada(nombre)
    zona = carpeta / "zona"
    esperadas = len(VENTANAS) * len(config.ALL_SERIES)
    for archivo, modo in (
        ("calibracion_v0.json", "v0"),
        ("calibracion_v241.json", "v241"),
    ):
        doc = json.loads((zona / archivo).read_text(encoding="utf-8"))
        assert doc["modo"] == modo
        assert doc["ajuste"] == "dmdc"
        assert doc["alpha"] == pytest.approx(calibracion.ALPHA)
        filas = doc["filas"]
        assert len(filas) == esperadas
        assert {str(fila["ventana"]) for fila in filas} == VENTANAS
        assert {str(fila["serie"]) for fila in filas} == set(config.ALL_SERIES)
        assert all("combo" not in fila for fila in filas)
        claves = [(str(f["ventana"]), str(f["serie"])) for f in filas]
        assert len(set(claves)) == esperadas
        for fila in filas:
            assert np.isfinite(fila["a"])
            assert np.isfinite(fila["b"])
            assert isinstance(fila["n"], int) and fila["n"] >= 0
            if modo == "v241":
                assert fila["a"] <= 0.0
                assert fila["b"] >= 1.0
                assert np.isfinite(fila["c"]) and fila["c"] >= 0.0


@pytest.mark.real
@pytest.mark.skipif(
    not HAY_DMD or not (CAL_DMDC / "zona" / "calibracion.json").is_file(),
    reason="sin cal-dmdc o las DMD/DMDc en data/",
)
def test_control_v0_cal_dmdc():
    carpeta = _carpeta_calibrada("dmda-meteo-cal-sin-pesos")
    ref = json.loads(
        (CAL_DMDC / "zona" / "calibracion.json").read_text(encoding="utf-8")
    )["filas"]
    doc = json.loads(
        (carpeta / "zona" / "calibracion_v0.json").read_text(encoding="utf-8")
    )
    refmap = {(str(f["ventana"]), str(f["serie"])): f for f in ref}
    got = {(str(f["ventana"]), str(f["serie"])): f for f in doc["filas"]}
    assert set(got) == set(refmap)
    for clave, esperado in refmap.items():
        actual = got[clave]
        assert int(actual["n"]) == int(esperado["n"])
        assert float(actual["a"]) == pytest.approx(float(esperado["a"]), abs=1e-6)
        assert float(actual["b"]) == pytest.approx(float(esperado["b"]), abs=1e-6)


@pytest.mark.real
@pytest.mark.skipif(
    not (RHO_OFFLINE.is_file() and RHO_DMDC.is_file()),
    reason="sin rho-dmd-offline.parquet o rho-dmdc.parquet en data/comparacion/",
)
def test_control_rho_dmdc():
    offline = pd.read_parquet(RHO_OFFLINE)
    ref = pd.read_parquet(RHO_DMDC)
    claves = ["campana", "ventana", "tramo", "k", "zona", "version"]
    got = (
        offline[offline["campana"].isin(CONTROL_RHO)]
        .sort_values(claves)
        .reset_index(drop=True)
    )
    esperado = (
        ref[ref["campana"].isin(CONTROL_RHO)]
        .sort_values(claves)
        .reset_index(drop=True)
    )
    assert not got.empty
    pd.testing.assert_frame_equal(got, esperado)
