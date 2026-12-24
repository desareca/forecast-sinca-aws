"""Cierre de `koopman`: las 4 campañas con datos reales (design 15)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc import cobertura, visibles
from sinca.train import compare, partition

RAIZ = Path(__file__).resolve().parents[2]
NUEVAS = (
    "koop-gru-cal-20261212-1155",
    "koop-gru-20261212-1156",
    "koop-mlp-cal-20261212-1157",
    "koop-mlp-20261212-1159",
)
# Las anteriores: `ae-dmd`, `ae-dmd-gec`, 011 (`dmd-entradas`) y `dmd-ampliado`.
AE_DMD = (
    "aedmd-meteo-mlp-b1-20261206-0207",
    "aedmd-meteo-conv-b1-20261206-0209",
    "aedmd-cal-mlp-b1-20261206-0210",
    "aedmd-cal-conv-b1-20261206-0212",
    "aedmd-meteo-mlp-b0-20261206-0213",
    "aedmd-meteo-conv-b0-20261206-0215",
)
AE_GEC = (
    "aedmdg-conv-b05-20261207-0237",
    "aedmdg-mlp-b05-20261207-0239",
    "aedmdg-conv-b0-20261207-0240",
    "aedmdg-mlp-b0-20261207-0242",
)
DMD_011 = (
    "dmd-sin-pesos-20261129-0125",
    "dmd-con-pesos-20261129-0127",
    "dmd-base-sin-pesos-20261202-0014",
    "dmd-meteo-sin-pesos-20261202-0015",
    "dmd-meteo-con-pesos-20261202-0017",
    "dmd-cal-sin-pesos-20261202-0027",
    "dmd-cal-con-pesos-20261202-0031",
    "dmd-meteo-cal-sin-pesos-20261202-0002",
)
DMD_AMPLIADO = (
    "dmda-meteo-sin-pesos-20261205-1958",
    "dmda-meteo-cal-sin-pesos-20261205-1959",
)
ANTERIORES = AE_DMD + AE_GEC + DMD_011 + DMD_AMPLIADO

HAY_NUEVAS = all(
    (RAIZ / "data" / "training" / nombre / "zona" / "koopman_linealidad.parquet").is_file()
    for nombre in NUEVAS
)
HAY_ANTERIORES = all(
    (RAIZ / "data" / "training" / nombre / "metricas.parquet").is_file()
    for nombre in ANTERIORES
)


def _carpeta(campana: str) -> Path:
    return RAIZ / "data" / "training" / campana


def _zona(campana: str) -> Path:
    return _carpeta(campana) / "zona"


def _series(campana: str) -> list[str]:
    return sorted(
        carpeta.name
        for carpeta in _carpeta(campana).iterdir()
        if (carpeta / "predictions.parquet").is_file()
    )


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 4 campañas koopman en data/")
def test_koopman_en_modelos_y_fuera_del_resto():
    """Los 4 Koopman visibles cargan en Modelos y quedan fuera de DMD."""
    catalogo = visibles.cargar(RAIZ / "data")
    carpetas = {modelo.carpeta.name for modelo in catalogo.modelos}
    koopman = [modelo for modelo in catalogo.modelos if modelo.familia == "Koopman"]

    assert not set(NUEVAS) & carpetas
    assert {modelo.id for modelo in koopman} == {
        "rl-khp-modal",
        "rl-khp-modal@x5",
        "rl-khp-ridge",
        "rl-khp-ridge@x5",
    }
    for modelo in koopman:
        assert cobertura.motivo(cobertura.MODELOS, modelo) is None
        assert cobertura.motivo(cobertura.DMD, modelo) == (
            "sin modos DMD: modelo koopman_hp"
        )
        assert cobertura.motivo(cobertura.DIAGNOSTICO, modelo) == (
            cobertura.MOTIVO_SIN_OPERADORES
        )
        assert cobertura.motivo(cobertura.AE, modelo) is None


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 4 campañas koopman en data/")
@pytest.mark.parametrize("campana", NUEVAS)
def test_configs_de_2_con_control_test(campana):
    """`configs.json`: 2 configs (d 64 y 128), una elegida y `control_test`."""
    configs = json.loads((_zona(campana) / "configs.json").read_text(encoding="utf-8"))

    assert {"elegida", "configs", "control_test"} <= set(configs)
    assert len(configs["configs"]) == 2
    assert {c["config"]["d"] for c in configs["configs"]} == {64, 128}
    assert sum(bool(c["elegida"]) for c in configs["configs"]) == 1
    assert all(np.isfinite(c["puntaje"]) and c["lambda_max"] < 1 for c in configs["configs"])
    assert {"mejor_rmse", "elegida"} <= set(configs["control_test"])
    for lado in ("mejor_rmse", "elegida"):
        assert {"config", "rmse_pond", "f1", "dias"} <= set(configs["control_test"][lado])
        assert np.isfinite(configs["control_test"][lado]["rmse_pond"])


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 4 campañas koopman en data/")
@pytest.mark.parametrize("campana", NUEVAS)
def test_linealidad_cubre_las_valid_y_el_test(campana):
    """`koopman_linealidad`: 35 ventanas valid con filas (2023-01 no tiene) y test."""
    lin = pd.read_parquet(_zona(campana) / "koopman_linealidad.parquet")

    assert list(lin.columns) == [
        "ventana", "semilla", "tramo", "zona", "variante", "k", "num", "den", "n",
    ]
    assert set(lin["k"]) == set(range(1, 25))
    assert set(lin["variante"]) == {"aprendida", "ridge"}
    assert set(lin["tramo"]) == {"valid", "test"}
    assert set(lin["zona"]) == {"gec", "fuera"}
    assert set(lin["semilla"]) == {0, 1, 2}
    # 2023-01 no tiene filas evaluables en valid (spec: ventana sin filas de valid).
    assert set(lin.loc[lin["tramo"] == "valid", "ventana"]) == (
        set(partition.windows()) - {"2023-01"}
    )
    assert set(lin.loc[lin["tramo"] == "test", "ventana"]) == {partition.TEST_WINDOW}
    assert (lin["n"] > 0).all()
    assert np.isfinite(lin[["num", "den"]]).all(axis=None)


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 4 campañas koopman en data/")
@pytest.mark.parametrize("campana", NUEVAS)
def test_variantes_ridge_y_pre_por_serie(campana):
    """Cada serie trae `predictions_ridge`, `predictions_pre` y sus métricas."""
    series = _series(campana)

    assert len(series) == 6
    for serie in series:
        principal = pd.read_parquet(_carpeta(campana) / serie / "predictions.parquet")
        for sufijo in ("ridge", "pre"):
            carpeta = _carpeta(campana) / serie
            alterna = pd.read_parquet(carpeta / f"predictions_{sufijo}.parquet")
            assert (carpeta / f"metrics_{sufijo}.json").is_file()
            assert list(alterna.columns) == list(principal.columns)
            pd.testing.assert_frame_equal(
                alterna[["ventana", "tramo", "timestamp", "y_true"]],
                principal[["ventana", "tramo", "timestamp", "y_true"]],
            )
            assert np.isfinite(alterna["y_pred"].to_numpy(dtype=float)).all()


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 4 campañas koopman en data/")
def test_compare_acepta_ridge_y_pre():
    """`compare` lee `<campaña>@ridge` y `<campaña>@pre`."""
    campana = NUEVAS[0]
    comparison = compare.build(
        [f"{campana}@ridge", f"{campana}@pre"],
        data_dir=RAIZ / "data" / "training",
        nombre="koopman-real",
    )

    assert set(comparison.campanas) == {f"{campana}@ridge", f"{campana}@pre"}
    assert not comparison.tabla.empty
    assert set(comparison.tabla["campana"]) == set(comparison.campanas)
    assert set(comparison.tabla["base"]) == {"todas", "comunes"}
    valores = comparison.tabla["valor"].to_numpy(dtype=float)
    assert np.isfinite(valores).any()


@pytest.mark.real
@pytest.mark.skipif(not HAY_ANTERIORES, reason="sin las campañas anteriores en data/")
def test_anteriores_siguen_cargando():
    """Las AE viejas quedan ocultas; las DMD visibles siguen."""
    catalogo = visibles.cargar(RAIZ / "data")
    carpetas = {modelo.carpeta.name for modelo in catalogo.modelos}
    ids = {modelo.id for modelo in catalogo.modelos}

    assert not set(AE_DMD + AE_GEC) & carpetas
    assert {
        "dmd-sin-pesos",
        "dmd-con-pesos",
        "dmda-meteo-sin-pesos",
        "dmda-meteo-cal-sin-pesos",
    } <= ids
