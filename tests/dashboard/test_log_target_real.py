"""Cierre de `log-target`: las 3 campañas log con datos reales (design 15)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc import campaigns
from sinca.train import compare

RAIZ = Path(__file__).resolve().parents[2]
NUEVAS = (
    "dmda-meteo-log-20261207-1643",
    "aedmd-meteo-mlp-b0-log-20261207-1641",
    "aedmd-meteo-conv-b0-log-20261207-1639",
)
# cada log frente a su homóloga sin transformación (design 14).
PARES = {
    "dmda-meteo-log-20261207-1643": "dmda-meteo-sin-pesos-20261205-1958",
    "aedmd-meteo-mlp-b0-log-20261207-1641": "aedmd-meteo-mlp-b0-20261206-0213",
    "aedmd-meteo-conv-b0-log-20261207-1639": "aedmd-meteo-conv-b0-20261206-0215",
}
# `ae-dmd` y `ae-dmd-gec`: siguen en Modelos. 011 y `dmd-ampliado`: en DMD.
MODELOS_SIGUEN = (
    "aedmd-meteo-mlp-b1-20261206-0207",
    "aedmd-meteo-conv-b1-20261206-0209",
    "aedmd-cal-mlp-b1-20261206-0210",
    "aedmd-cal-conv-b1-20261206-0212",
    "aedmd-meteo-mlp-b0-20261206-0213",
    "aedmd-meteo-conv-b0-20261206-0215",
    "aedmdg-conv-b05-20261207-0237",
    "aedmdg-mlp-b05-20261207-0239",
    "aedmdg-conv-b0-20261207-0240",
    "aedmdg-mlp-b0-20261207-0242",
)
DMD_SIGUEN = (
    "dmd-base-sin-pesos-20261202-0014",
    "dmd-meteo-sin-pesos-20261202-0015",
    "dmda-meteo-sin-pesos-20261205-1958",
    "dmda-meteo-cal-sin-pesos-20261205-1959",
)
CONFIGS = {
    "dmda-meteo-log-20261207-1643": 72,
    "aedmd-meteo-mlp-b0-log-20261207-1641": 12,
    "aedmd-meteo-conv-b0-log-20261207-1639": 12,
}
EPISODIOS = (
    "tp",
    "fn",
    "fp",
    "tn",
    "accuracy",
    "recall",
    "precision",
    "f1",
    "rmse",
)
def _carpeta(campana: str) -> Path:
    return RAIZ / "data" / "training" / campana


def _zona(campana: str) -> Path:
    return _carpeta(campana) / "zona"


def _series(campana: str) -> list[str]:
    """Carpetas de serie con `predictions_bc.parquet`."""
    return sorted(
        carpeta.name
        for carpeta in _carpeta(campana).iterdir()
        if (carpeta / "predictions_bc.parquet").is_file()
    )


HAY_NUEVAS = all(
    (_carpeta(nombre) / "zona" / "log.json").is_file() for nombre in NUEVAS
)
HAY_PARES = HAY_NUEVAS and all(
    (_carpeta(homologa) / "metricas.parquet").is_file()
    for homologa in PARES.values()
)
HAY_ANTERIORES = all(
    (_carpeta(nombre) / "metricas.parquet").is_file()
    for nombre in MODELOS_SIGUEN + DMD_SIGUEN
)


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 3 campañas log en data/")
def test_logs_en_modelos_y_solo_la_dmd_en_dmd():
    """Las 3 aparecen en Modelos; la DMD log entra a DMD, las AE no."""
    modelos = {c.nombre for c in campaigns.listar(RAIZ / "data").campanas}
    dmd = {c.nombre for c in campaigns.listar_dmd(RAIZ / "data").campanas}

    assert set(NUEVAS) <= modelos
    assert "dmda-meteo-log-20261207-1643" in dmd
    assert {
        "aedmd-meteo-mlp-b0-log-20261207-1641",
        "aedmd-meteo-conv-b0-log-20261207-1639",
    }.isdisjoint(dmd)


@pytest.mark.real
@pytest.mark.skipif(not HAY_ANTERIORES, reason="sin las campañas anteriores en data/")
def test_anteriores_siguen_cargando_como_antes():
    """`ae-dmd`, `ae-dmd-gec`, 011 y `dmd-ampliado` conservan su pestaña."""
    modelos = {c.nombre for c in campaigns.listar(RAIZ / "data").campanas}
    dmd = {c.nombre for c in campaigns.listar_dmd(RAIZ / "data").campanas}

    assert set(MODELOS_SIGUEN) <= modelos
    assert set(DMD_SIGUEN) <= dmd
    assert not set(MODELOS_SIGUEN) & dmd


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 3 campañas log en data/")
@pytest.mark.parametrize("campana", NUEVAS)
def test_predictions_bc_mismas_claves(campana):
    """La alterna trae las mismas filas que la principal y `y_pred` finito."""
    series = _series(campana)

    assert len(series) == 6
    for serie in series:
        principal = pd.read_parquet(_carpeta(campana) / serie / "predictions.parquet")
        alterna = pd.read_parquet(_carpeta(campana) / serie / "predictions_bc.parquet")
        assert list(alterna.columns) == list(principal.columns)
        assert len(alterna) == len(principal)
        pd.testing.assert_frame_equal(
            alterna[["ventana", "tramo", "timestamp", "y_true"]],
            principal[["ventana", "tramo", "timestamp", "y_true"]],
        )
        assert np.isfinite(alterna["y_pred"].to_numpy(dtype=float)).all()


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 3 campañas log en data/")
@pytest.mark.parametrize("campana", NUEVAS)
def test_configs_y_control_test(campana):
    """`configs.json` con 72 (DMDc) o 12 (AE) configs y el `control_test`."""
    configs = json.loads((_zona(campana) / "configs.json").read_text(encoding="utf-8"))

    assert {"elegida", "configs", "control_test"} <= set(configs)
    assert len(configs["configs"]) == CONFIGS[campana]
    for entrada in configs["configs"]:
        assert {"config", "puntaje", "f1", "en_tolerancia", "elegida"} <= set(entrada)
    assert sum(bool(entrada["elegida"]) for entrada in configs["configs"]) == 1
    assert {"mejor_rmse", "elegida"} <= set(configs["control_test"])


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 3 campañas log en data/")
@pytest.mark.parametrize("campana", NUEVAS)
def test_log_json_37_ventanas_por_6_por_24(campana):
    """`log.json`: 37 × 6 × 24 celdas finitas o listadas en `sin_corregir`."""
    log = json.loads((_zona(campana) / "log.json").read_text(encoding="utf-8"))

    assert log["transformacion"] == "log1p"
    assert len(log["sigma2"]) == 37
    assert set(log["sigma2"]) == set(log["n"]) == set(log["tope"])
    sin_corregir = {
        (ventana, slug, paso) for ventana, slug, paso in log["sin_corregir"]
    }
    for ventana, por_serie in log["sigma2"].items():
        assert len(por_serie) == 6
        for slug, pasos in por_serie.items():
            assert len(pasos) == 24
            assert len(log["n"][ventana][slug]) == 24
            for paso, valor in enumerate(pasos):
                if (ventana, slug, paso) in sin_corregir:
                    continue
                assert np.isfinite(valor)
                assert valor >= 0
    assert set(log["recortes"]) == set(log["sigma2"])
    for ventana, por_tramo in log["recortes"].items():
        esperado = {"train", "test"} if ventana == "test" else {"train", "valid"}
        assert set(por_tramo) == esperado
        for por_serie in por_tramo.values():
            assert len(por_serie) == 6
            for cuenta in por_serie.values():
                assert cuenta["recortados"] <= cuenta["pasos"]


@pytest.mark.real
@pytest.mark.skipif(not HAY_PARES, reason="sin la pareja importada en data/")
@pytest.mark.parametrize("campana", NUEVAS)
def test_icap_zona_igual_a_compare(campana):
    """El `ICAP_zona` de `metricas.parquet` es el de `compare` de la principal."""
    comparison = compare.build(
        [campana, PARES[campana]],
        data_dir=RAIZ / "data" / "training",
        nombre="log-target-real",
    )
    tabla = comparison.tabla
    calculado = tabla[
        (tabla["campana"] == campana)
        & (tabla["base"] == "todas")
        & (tabla["serie"] == "icap_zona")
        & (tabla["tramo"] == "test")
        & (tabla["metrica"].isin(EPISODIOS))
    ]
    metricas = pd.read_parquet(_carpeta(campana) / "metricas.parquet")
    guardado = metricas[
        (metricas["serie"] == "icap_zona") & (metricas["tramo"] == "test")
    ]

    assert set(calculado["metrica"]) == set(guardado["metrica"]) == set(EPISODIOS)
    for _, fila in calculado.iterrows():
        almacenada = guardado[guardado["metrica"] == fila["metrica"]].iloc[0]
        assert float(fila["valor"]) == pytest.approx(float(almacenada["valor"]))
        assert int(fila["n"]) == int(almacenada["n"])
