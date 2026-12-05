"""Tests de `dashboard/data.py`: recorte por rango y carga local."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import streamlit as st

from sinca.dashboard.data import (
    EDA_CUTOFF,
    clip,
    load_calidad_imputacion,
    load_features,
    load_feriados,
    load_imputacion,
    load_meteo_zona,
    load_open_meteo,
    load_quarantine,
    load_quarantine_reasons,
    load_sinca,
    pull_info,
)
from sinca.features.imputacion import Imputacion

RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"
HAY_VALIDATED = (DATA / "validated" / "sinca").is_dir()


def test_clip_eda_no_deja_2026():
    df = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2025-12-31 23:00", "2026-01-01 00:00"]
            ).tz_localize("America/Santiago")
        }
    )

    out = clip(df, "eda")

    assert len(out) == 1
    assert out["timestamp"].max() < EDA_CUTOFF


def test_clip_completo_no_recorta():
    df = pd.DataFrame({"timestamp": pd.to_datetime(["2026-05-01"], utc=True)})
    assert len(clip(df, "completo")) == 1


def test_clip_rango_desconocido():
    import pytest

    with pytest.raises(ValueError):
        clip(pd.DataFrame({"timestamp": []}), "otro")


def test_eda_no_carga_2026():
    df = load_sinca("eda")
    assert not df.empty
    assert df["timestamp"].max() < EDA_CUTOFF


def test_completo_incluye_2026():
    df = load_sinca("completo")
    assert df["timestamp"].max() >= EDA_CUTOFF


def test_meteo_y_feriados_se_recortan():
    assert load_open_meteo("eda")["timestamp"].max() < EDA_CUTOFF
    assert pd.to_datetime(load_feriados("eda")["fecha"]).max().date() < EDA_CUTOFF.date()


def test_features_se_construyen_despues_del_corte():
    features = load_features("eda")

    # El último target posible usa hasta 2025-12-31 23:00: t = corte - 25 h.
    ultimo = pd.Timestamp("2025-12-30 23:00", tz="America/Santiago")
    assert features["timestamp"].max() == ultimo
    assert features["target"].notna().all()
    assert features["timestamp"].max() < EDA_CUTOFF


def test_cuarentena_por_motivo():
    df = load_quarantine()
    reasons = load_quarantine_reasons()

    assert len(df) == 3
    assert set(reasons.columns) == {"estacion", "motivo", "filas"}
    assert set(reasons["estacion"]) == {"Las Encinas"}
    assert reasons["filas"].sum() == len(df)
    assert "pm10:fuera_de_rango" in set(reasons["motivo"])


def test_pull_info():
    info = pull_info()
    assert info["src"] == "sintetico"
    assert info["last_validated_date"]


def test_load_meteo_zona_con_fixture():
    frame = load_meteo_zona()
    assert frame.meteo is None or isinstance(frame.meteo, pd.DataFrame)


def test_load_imputacion_con_fixture():
    imp = load_imputacion()
    tabla, ajustes = load_calidad_imputacion()

    assert isinstance(imp, Imputacion)
    assert isinstance(imp.valores, pd.DataFrame)
    assert list(tabla.columns) == [
        "variable",
        "metodo",
        "largo",
        "n_huecos",
        "n",
        "cobertura",
        "rmse",
        "mae",
        "sesgo",
        "rmse_interp",
    ]
    assert isinstance(ajustes, pd.DataFrame)


@pytest.mark.real
@pytest.mark.skipif(not HAY_VALIDATED, reason="sin data/validated real")
def test_load_imputacion_con_datos_reales(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))

    imp = load_imputacion()
    tabla, _ = load_calidad_imputacion()

    assert not imp.valores.empty
    assert imp.valores.shape[1] == 12
    assert not tabla.empty


@pytest.mark.real
@pytest.mark.skipif(not HAY_VALIDATED, reason="sin data/validated real")
def test_load_meteo_zona_columnas_reales(monkeypatch):
    from sinca.ingest.store import Store
    from sinca.train import config as train_config
    from sinca.train import data as train_data
    from sinca.train import entradas as train_entradas

    st.cache_data.clear()
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    frame = load_meteo_zona()

    store = Store(str(DATA))
    estaciones = sorted({train_config.SERIES[slug][0] for slug in train_config.ALL_SERIES})
    sinca, open_meteo, feriados = train_data.load_validated(store, estaciones)
    frames = {
        slug: train_data.series_frame(
            sinca, open_meteo, feriados, *train_config.SERIES[slug]
        )
        for slug in train_config.ALL_SERIES
    }
    esperadas = [
        f"{estacion}|{variable}"
        for estacion, variable in train_entradas.series_meteo(frames)
    ]

    assert frame.meteo is not None
    assert list(frame.meteo.columns) == esperadas
    assert len(esperadas) == 9
