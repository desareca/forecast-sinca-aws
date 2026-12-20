"""Test real del cierre de `relanzamiento` (tramo 9, tarea 9.3).

Solo lectura de las 5 campanas importadas en `data/training/`. No corre en
`make test`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.train import compare

RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data" / "training"

AE = (
    "rl-ae-mlp-20261219-2359",
    "rl-ae-mlp-cal-20261219-2358",
    "rl-ae-conv-20261219-2356",
)
KHP = (
    "rl-khp-modal-20261219-2354",
    "rl-khp-ridge-20261219-2355",
)
TODAS = AE + KHP
VENTANAS_WLIN = ("2023-07", "2024-01", "2024-10", "2025-04")

HAY = all(
    (DATA / nombre / "zona" / "verificacion.json").is_file() for nombre in TODAS
)


def _zona(campana: str) -> Path:
    return DATA / campana / "zona"


def _doc(campana: str, archivo: str) -> dict:
    return json.loads((_zona(campana) / archivo).read_text(encoding="utf-8"))


@pytest.mark.real
@pytest.mark.skipif(not HAY, reason="sin las 5 campanas rl en data/")
@pytest.mark.parametrize("campana", AE)
def test_redes_ae(campana):
    assert len(list((_zona(campana) / "redes").glob("*.pt"))) == 111


@pytest.mark.real
@pytest.mark.skipif(not HAY, reason="sin las 5 campanas rl en data/")
@pytest.mark.parametrize("campana", KHP)
def test_redes_koopman(campana):
    assert len(list((_zona(campana) / "redes").glob("*.pt"))) == 222


@pytest.mark.real
@pytest.mark.skipif(not HAY, reason="sin las 5 campanas rl en data/")
def test_bloques_37_ventanas_y_mismas_fechas():
    referencias = None
    for campana in TODAS:
        doc = _doc(campana, "bloques.json")
        assert doc["h"] == 144
        ventanas = doc["ventanas"]
        assert len(ventanas) == 37
        fechas = {
            nombre: [(b["inicio"], b["fin"]) for b in item["bloques"]]
            for nombre, item in ventanas.items()
        }
        assert all(fechas.values())
        if referencias is None:
            referencias = fechas
        else:
            assert fechas == referencias, campana


@pytest.mark.real
@pytest.mark.skipif(not HAY, reason="sin las 5 campanas rl en data/")
@pytest.mark.parametrize("campana", KHP)
def test_w_lin_base_con_mediana(campana):
    doc = _doc(campana, "w_lin_base.json")

    assert set(doc["por_ventana"]) == set(VENTANAS_WLIN)
    assert doc["mediana_de"] == list(VENTANAS_WLIN)
    assert doc["valor"] == pytest.approx(float(np.median(list(doc["por_ventana"].values()))))


@pytest.mark.real
@pytest.mark.skipif(not HAY, reason="sin las 5 campanas rl en data/")
@pytest.mark.parametrize("campana", KHP)
def test_epoca_0_y_curva_pre(campana):
    valor = _doc(campana, "w_lin_base.json")["valor"]
    por_ventana = _doc(campana, "w_lin_base.json")["por_ventana"]
    curvas = _doc(campana, "hp_curvas.json")["curvas"]

    assert len(curvas) == 222
    combos = sorted({item["combo"] for item in curvas})
    assert len(combos) == 2
    for item in curvas:
        historial = item["historial"]
        assert [fila["epoca"] for fila in historial] == list(range(31))
        primera = historial[0]
        for clave in ("rec", "pred", "lin", "num_lin", "den_lin"):
            assert np.isfinite(primera[clave])
        pre = item["curva_pre"]
        assert [fila["epoca"] for fila in pre] == list(range(1, 31))
        assert all(np.isfinite(fila["rec"]) for fila in pre)

    for combo in combos:
        ratios = []
        for ventana in VENTANAS_WLIN:
            item = next(
                c
                for c in curvas
                if c["ventana"] == ventana
                and c["semilla"] == 0
                and c["combo"] == combo
            )
            ratio = item["historial"][0]["rec"] / item["historial"][0]["lin"]
            assert ratio == pytest.approx(por_ventana[ventana])
            ratios.append(ratio)
        assert float(np.median(ratios)) == pytest.approx(valor)


@pytest.mark.real
@pytest.mark.skipif(not HAY, reason="sin las 5 campanas rl en data/")
@pytest.mark.parametrize("campana", KHP)
def test_predictions_x5_y_alterna(campana):
    series = sorted(p.parent.name for p in (DATA / campana).glob("*/predictions_x5.parquet"))
    assert len(series) == 6

    cargada = compare.load_campaign(
        DATA, campana, alterna="x5", nombre=f"{campana}@x5"
    )
    assert cargada.alterna
    assert cargada.metricas is None
    assert len(cargada.predictions) > 0
    assert set(cargada.predictions["serie"]) == set(series)

    comparison = compare.build([campana, f"{campana}@x5"], data_dir=DATA, nombre="rl")
    assert f"{campana}@x5" in comparison.campanas
    tabla = comparison.tabla
    filas = tabla[
        (tabla["campana"] == f"{campana}@x5")
        & (tabla["metrica"] == "rmse")
    ]
    assert len(filas) > 0
    assert filas["valor"].notna().all()


@pytest.mark.real
@pytest.mark.skipif(not HAY, reason="sin las 5 campanas rl en data/")
@pytest.mark.parametrize("campana", TODAS)
def test_hp_predicciones_tramos_semillas_y_cortes(campana):
    esperados = {20, 30} if campana in AE else {10, 20, 30}
    tabla = pd.read_parquet(
        _zona(campana) / "hp_predicciones.parquet",
        columns=["variante", "corte", "semilla", "tramo"],
    )

    assert set(tabla["variante"]) == {"aprendida"}
    assert set(tabla["tramo"]) == {"valid", "test", "bloques"}
    assert set(pd.to_numeric(tabla["semilla"]).unique()) == {-1, 0, 1, 2}
    assert set(pd.to_numeric(tabla["corte"]).unique()) == esperados
    assert not any("calib" in columna for columna in tabla.columns)
