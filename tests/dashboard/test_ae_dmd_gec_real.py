"""Cierre de `ae-dmd-gec`: las 4 campañas GEC con datos reales (design 15)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from sinca.dashboard.calc import campaigns
from sinca.ingest.store import Store
from sinca.train import partition, zona_frame

RAIZ = Path(__file__).resolve().parents[2]
NUEVAS = (
    "aedmdg-conv-b05-20261207-0237",
    "aedmdg-mlp-b05-20261207-0239",
    "aedmdg-conv-b0-20261207-0240",
    "aedmdg-mlp-b0-20261207-0242",
)
# `ae-dmd`: sigue en Modelos. 011 (`dmd-entradas`) y `dmd-ampliado`: en DMD.
MODELOS_SIGUEN = (
    "aedmd-meteo-mlp-b1-20261206-0207",
    "aedmd-meteo-conv-b1-20261206-0209",
    "aedmd-cal-mlp-b1-20261206-0210",
    "aedmd-cal-conv-b1-20261206-0212",
    "aedmd-meteo-mlp-b0-20261206-0213",
    "aedmd-meteo-conv-b0-20261206-0215",
)
DMD_SIGUEN = (
    "dmd-base-sin-pesos-20261202-0014",
    "dmd-meteo-sin-pesos-20261202-0015",
    "dmda-meteo-sin-pesos-20261205-1958",
    "dmda-meteo-cal-sin-pesos-20261205-1959",
)
HAY_NUEVAS = all(
    (RAIZ / "data" / "training" / nombre / "zona" / "curvas.json").is_file()
    for nombre in NUEVAS
)
HAY_ANTERIORES = all(
    (RAIZ / "data" / "training" / nombre / "metricas.parquet").is_file()
    for nombre in MODELOS_SIGUEN + DMD_SIGUEN
)


def _carpeta(campana: str) -> Path:
    return RAIZ / "data" / "training" / campana


def _zona(campana: str) -> Path:
    return _carpeta(campana) / "zona"


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 4 campañas ae-dmd-gec en data/")
def test_cuatro_en_modelos_y_fuera_de_dmd():
    """Las 4 aparecen en Modelos y ninguna en la pestaña DMD."""
    modelos = {c.nombre for c in campaigns.listar(RAIZ / "data").campanas}
    dmd = {c.nombre for c in campaigns.listar_dmd(RAIZ / "data").campanas}

    assert set(NUEVAS) <= modelos
    assert not set(NUEVAS) & dmd


@pytest.mark.real
@pytest.mark.skipif(not HAY_ANTERIORES, reason="sin las campañas anteriores en data/")
def test_anteriores_siguen_cargando_como_antes():
    """`ae-dmd`, `dmd-ampliado` y 011 conservan su pestaña."""
    modelos = {c.nombre for c in campaigns.listar(RAIZ / "data").campanas}
    dmd = {c.nombre for c in campaigns.listar_dmd(RAIZ / "data").campanas}

    assert set(MODELOS_SIGUEN) <= modelos
    assert set(DMD_SIGUEN) <= dmd
    assert not set(MODELOS_SIGUEN) & dmd


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 4 campañas ae-dmd-gec en data/")
@pytest.mark.parametrize("campana", NUEVAS)
def test_configs_con_9_entradas(campana):
    """`configs.json`: 9 configs en orden, la elegida dentro del 5 % y `control_test`."""
    configs = json.loads((_zona(campana) / "configs.json").read_text(encoding="utf-8"))
    pares = [(c["config"]["d"], c["config"]["ridge"]) for c in configs["configs"]]

    assert pares == [
        (d, ridge)
        for d in (64, 128, 256)
        for ridge in (1e-3, 1e-4, 1e-5)
    ]
    assert {"control_test", "elegida"} <= set(configs)
    for entrada in configs["configs"]:
        assert {"puntaje", "f1", "rmse_rec", "lambda_max", "mejor_epoca_mediana"} <= set(
            entrada
        )
    tolerancia = [c for c in configs["configs"] if c["en_tolerancia"]]
    elegida = min(tolerancia, key=lambda c: (-c["f1"], c["puntaje"]))
    assert elegida["config"] == configs["elegida"]
    assert elegida["elegida"] is True


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 4 campañas ae-dmd-gec en data/")
@pytest.mark.parametrize("campana", NUEVAS)
def test_control_test_igual_a_metricas(campana):
    """El control de test de la elegida coincide con `metricas.parquet`."""
    configs = json.loads((_zona(campana) / "configs.json").read_text(encoding="utf-8"))
    elegida = configs["control_test"]["elegida"]
    metricas = pd.read_parquet(_carpeta(campana) / "metricas.parquet")
    metricas = metricas[metricas["tramo"] == "test"]

    rmse = metricas[
        (metricas["serie"] == "_campana") & (metricas["metrica"] == "rmse_pond")
    ]
    assert float(rmse["valor"].iloc[0]) == pytest.approx(elegida["rmse_pond"])
    f1 = metricas[
        (metricas["serie"] == "icap_zona")
        & (metricas["metrica"] == "f1")
        & (metricas["ventana"] == "test")
    ]
    assert float(f1["valor"].iloc[0]) == pytest.approx(elegida["f1"])


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 4 campañas ae-dmd-gec en data/")
@pytest.mark.parametrize("campana", NUEVAS)
def test_curvas_cubren_gec_y_reajuste(campana):
    """`curvas.json` trae las 18 GEC, las 35 valid del reajuste y el ajuste de `test`."""
    curvas = json.loads((_zona(campana) / "curvas.json").read_text(encoding="utf-8"))
    params = json.loads((_zona(campana) / "params.json").read_text(encoding="utf-8"))
    ae = params["ae"]

    busqueda = curvas["busqueda"]
    gec = {e["ventana"] for e in busqueda}
    assert len(busqueda) == 162
    assert gec == {
        f"{anio}-{mes:02d}" for anio in (2023, 2024, 2025) for mes in range(4, 10)
    }
    assert all(15 <= e["epocas"] <= 60 for e in busqueda)
    assert all(1 <= e["mejor_epoca"] <= e["epocas"] for e in busqueda)

    reajuste = curvas["reajuste"]
    assert len(reajuste) == 111
    assert {e["origen"] for e in reajuste} <= {"busqueda", "reajuste", "fijo"}
    con_valid = {e["ventana"] for e in reajuste if e["origen"] in {"busqueda", "reajuste"}}
    assert len(con_valid) == 35
    assert {e["ventana"] for e in reajuste if e["origen"] == "fijo"} == {
        "2023-01",
        "test",
    }

    assert ae["busqueda"] == "gec"
    assert ae["mejores_epocas"]["n"] == 105
    assert curvas["test"]["epocas"] == ae["epocas_test"]
    baja = ae["epoca_baja_lr"] if ae["epoca_baja_lr"] < ae["epocas_test"] else None
    assert curvas["test"].get("baja_lr_en") == baja
    assert "epocas" not in ae and "paso_ventanas" not in ae


@pytest.mark.real
@pytest.mark.skipif(not HAY_NUEVAS, reason="sin las 4 campañas ae-dmd-gec en data/")
@pytest.mark.parametrize("campana", NUEVAS)
def test_reconstruccion_cubre_el_test(campana, monkeypatch):
    """`reconstruccion.parquet`: 6 series, una fila por hora del test, sin columnas vacías."""
    monkeypatch.setenv("SINCA_DATA_DIR", str(RAIZ / "data"))
    params = json.loads((_zona(campana) / "params.json").read_text(encoding="utf-8"))
    frame = zona_frame.load(
        Store(str(RAIZ / "data")), entradas=tuple(params["entradas"])
    )
    ventana = zona_frame.ventana_data(frame, partition.TEST_WINDOW)
    ini, fin = ventana.tramos["test"]
    rec = pd.read_parquet(_zona(campana) / "reconstruccion.parquet")

    assert list(rec.columns) == list(frame.slugs)
    assert len(rec) == fin - ini + 1
    assert not rec.isna().all().any()
    assert rec.notna().any(axis=None)
