"""Cierre de `koopman-hp-lin`: la campana `khp-mlp-lc` (design 11)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from sinca.dashboard.calc import cobertura
from sinca.train import hp_lin_analisis as hl

RAIZ = Path(__file__).resolve().parents[2]
CAMPANA = "khp-mlp-lc-20261215-2228"
ZONA = RAIZ / "data" / "training" / CAMPANA / "zona"
HAY = (ZONA / "verificacion.json").is_file()


@pytest.mark.real
@pytest.mark.skipif(not HAY, reason="sin la campana khp-mlp-lc en data/")
def test_busqueda_fuera_de_modelos():
    """La campana carga en cobertura con motivo de busqueda."""
    incluidas, fuera = cobertura.seccion(cobertura.MODELOS, RAIZ / "data")
    nombres = {item.nombre for item in incluidas}
    motivos = {item.nombre: motivo for item, motivo in fuera}

    assert CAMPANA not in nombres
    assert motivos[CAMPANA] == cobertura.MOTIVO_BUSQUEDA
    assert cobertura.motivo(cobertura.MODELOS, ZONA.parent) == (
        cobertura.MOTIVO_BUSQUEDA
    )


@pytest.mark.real
@pytest.mark.skipif(not HAY, reason="sin la campana khp-mlp-lc en data/")
def test_configs_y_semillas():
    """`configs.json` trae 12 filas y `por_semilla` de 3."""
    doc = json.loads((ZONA / "configs.json").read_text(encoding="utf-8"))
    filas = doc["configs"]

    assert len(filas) == 12
    for fila in filas:
        assert fila["semillas"] == [0, 1, 2]
        assert [item["semilla"] for item in fila["por_semilla"]] == [0, 1, 2]


@pytest.mark.real
@pytest.mark.skipif(not HAY, reason="sin la campana khp-mlp-lc en data/")
def test_verificacion_sin_faltantes():
    """`verificacion.json` sin faltantes ni vacios."""
    doc = json.loads((ZONA / "verificacion.json").read_text(encoding="utf-8"))

    assert doc == {"faltan": [], "vacios": []}


@pytest.mark.real
@pytest.mark.skipif(not HAY, reason="sin la campana khp-mlp-lc en data/")
def test_redes_de_busqueda():
    """La busqueda guarda las 60 redes pedidas (5 ventanas x 3 combos x 4 cortes)."""
    redes = ZONA / "redes"

    assert len(list(redes.glob("*.pt"))) == 60


@pytest.mark.real
@pytest.mark.skipif(not HAY, reason="sin la campana khp-mlp-lc en data/")
def test_hp_predicciones_con_ensamble_y_semillas():
    """`hp_predicciones` trae `semilla = -1` y las 3 semillas."""
    hp = pd.read_parquet(ZONA / "hp_predicciones.parquet")

    assert set(hp["semilla"].unique().tolist()) == {-1, 0, 1, 2}
    ensamble = hp[hp["semilla"] == -1][["combo", "corte"]].drop_duplicates()
    assert len(ensamble) == 12


@pytest.mark.real
@pytest.mark.skipif(not HAY, reason="sin la campana khp-mlp-lc en data/")
def test_hp_linealidad_trae_la_elegida_en_las_12_ventanas():
    """`hp_linealidad` trae la elegida (aprendida) en las 12 ventanas de busqueda."""
    doc = json.loads((ZONA / "configs.json").read_text(encoding="utf-8"))
    elegida = doc["elegida"]
    combo = hl.combo_id(float(elegida["w_lin_factor"]), elegida["param_r"])
    corte = int(elegida["corte"])
    df = pd.read_parquet(ZONA / "hp_linealidad.parquet")
    filas = df[
        (df["tramo"] == "valid")
        & (df["variante"] == "aprendida")
        & (df["combo"] == combo)
        & (pd.to_numeric(df["corte"], errors="coerce") == corte)
    ]
    ventanas = {str(v) for v in filas["ventana"].dropna().unique()}

    assert len(ventanas) == 12
    assert "test" not in ventanas
    assert set(filas["semilla"].unique().tolist()) == {0, 1, 2}
