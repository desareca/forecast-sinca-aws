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
VENTANAS = set(partition.windows()) | {partition.TEST_WINDOW}
COMBOS = {"x1_sigmoide", "x5_sigmoide"}
CLAVES = list(compare.KEYS)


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
