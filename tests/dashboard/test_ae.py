"""Tests de `dashboard/calc/ae.py` (design 7, tramo 7)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc import ae, cobertura, visibles
from sinca.dashboard.data import data_dir
from sinca.ingest.config import TIMEZONE
from sinca.train import config


def _folder(datos_sinteticos, clave: str):
    return data_dir() / "training" / datos_sinteticos["training"][clave]


# --- Selector y lectores tolerantes ------------------------------------------
def test_listar_ae_incluye_ae_y_koopman_y_excluye_con_motivo(datos_sinteticos):
    training = datos_sinteticos["training"]
    incluidas, excluidas = ae.listar_ae(data_dir())

    claves = {visibles.clave(item) for item in incluidas}
    assert {
        training["ae_fija"],
        training["ae_gec"],
        training["ae_log"],
        training["ae_khp"],
        f"{training['ae_khp']}@x5",
    } <= claves
    motivos = {item.carpeta.name: motivo for item, motivo in excluidas}
    assert motivos[training["dmd"]] == cobertura.MOTIVO_SIN_HP_CURVAS


def test_lectores_tolerantes(datos_sinteticos):
    fija = _folder(datos_sinteticos, "ae_fija")

    assert ae.leer_configs(fija)["elegida"]
    assert ae.leer_hp_curvas(fija)["curvas"]
    assert not ae.leer_reconstruccion(fija).empty
    assert ae.leer_configs(data_dir() / "training" / "no-existe") == {}
    assert ae.leer_hp_curvas(data_dir() / "training" / "no-existe") == {}
    assert ae.leer_reconstruccion(data_dir() / "training" / "no-existe").empty


# --- Reconstrucción -----------------------------------------------------------
def test_reconstruccion_corte_final_y_ensamble_por_defecto(datos_sinteticos):
    fija = _folder(datos_sinteticos, "ae_fija")

    rec = ae.reconstruccion(fija, tramo="test")

    assert len(rec) == 48
    assert rec.index[0] == pd.Timestamp("2026-01-01", tz=TIMEZONE)
    assert list(rec.columns) == list(config.ALL_SERIES)
    # 20 + 100 (corte 30) + 0 (semilla -1)
    assert rec.iloc[0]["pm25-plc2"] == pytest.approx(120.0)


def test_reconstruccion_corte_y_semilla_explicitos(datos_sinteticos):
    fija = _folder(datos_sinteticos, "ae_fija")

    rec = ae.reconstruccion(fija, tramo="test", corte=20, semilla=0)

    # 20 + 0 (corte 20) + 1 (semilla 0)
    assert rec.iloc[0]["pm25-plc2"] == pytest.approx(21.0)


def test_reconstruccion_tramo_valid(datos_sinteticos):
    fija = _folder(datos_sinteticos, "ae_fija")

    rec = ae.reconstruccion(fija, tramo="valid")

    assert len(rec) == 48
    assert rec.index[0] == pd.Timestamp("2025-12-01", tz=TIMEZONE)


def test_reconstruccion_lee_solo_la_serie_y_el_tramo(
    datos_sinteticos, monkeypatch
):
    fija = _folder(datos_sinteticos, "ae_fija")
    lecturas = []
    original = ae.pq.read_table

    def espia(path, *args, **kwargs):
        lecturas.append((kwargs.get("columns"), kwargs.get("filters")))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(ae.pq, "read_table", espia)
    frame = ae.leer_reconstruccion(fija, tramo="valid", serie="pm25-plc2")

    assert set(frame["tramo"]) == {"valid"}
    assert "pm25-plc2" in frame.columns
    assert not any(
        columna in frame.columns
        for columna in config.ALL_SERIES
        if columna != "pm25-plc2"
    )
    columnas, filtros = lecturas[-1]
    assert "pm25-plc2" in columnas
    assert not any(
        columna in columnas
        for columna in config.ALL_SERIES
        if columna != "pm25-plc2"
    )
    assert filtros == [("tramo", "==", "valid")]


def test_reconstruccion_x5_filtra_el_combo(datos_sinteticos):
    khp = _folder(datos_sinteticos, "ae_khp")

    base = ae.reconstruccion(khp, tramo="test", x5=False)
    x5 = ae.reconstruccion(khp, tramo="test", x5=True)

    # base: 20 + 100 (corte 30); x5: + 1000 del combo x5_sigmoide
    assert base.iloc[0]["pm25-plc2"] == pytest.approx(120.0)
    assert x5.iloc[0]["pm25-plc2"] == pytest.approx(1120.0)


def test_mensual_error_constante_de_2():
    index = pd.date_range("2026-02-01", periods=24 * 10, freq="h", tz=TIMEZONE)
    h = np.arange(len(index), dtype=float)
    real = pd.DataFrame({"pm25-plc2": 20.0 + np.sin(2 * np.pi * h / 24.0)}, index=index)
    rec = real + 2.0

    out = ae.mensual(rec, real)

    assert len(out) == 1
    assert out.loc[0, "serie"] == "pm25-plc2"
    assert out.loc[0, "mes"] == "2026-02"
    assert out.loc[0, "rmse"] == pytest.approx(2.0)
    assert out.loc[0, "sesgo"] == pytest.approx(2.0)
    assert out.loc[0, "n"] == len(index)


def test_mensual_serie_sin_columna_se_salta():
    index = pd.date_range("2026-02-01", periods=3, freq="h", tz=TIMEZONE)
    real = pd.DataFrame({"otra": [1.0, 2.0, 3.0]}, index=index)
    rec = pd.DataFrame({"pm25-plc2": [2.0, 3.0, 4.0]}, index=index)

    assert ae.mensual(rec, real).empty


# --- Curvas de entrenamiento --------------------------------------------------
def test_curvas_hp_ae_sin_epoca_0_y_pred_nula_con_beta_0(datos_sinteticos):
    fija = _folder(datos_sinteticos, "ae_fija")
    log = _folder(datos_sinteticos, "ae_log")

    curvas = ae.curvas_hp(ae.leer_hp_curvas(fija))

    assert list(curvas.columns) == list(ae.CURVAS_COLUMNS)
    assert len(curvas) == 60
    assert sorted(set(curvas["epoca"])) == list(range(1, 31))
    assert curvas["pred"].notna().all()

    curvas_log = ae.curvas_hp(ae.leer_hp_curvas(log))
    assert curvas_log["pred"].isna().all()
    assert curvas_log["rec"].notna().all()


def test_curvas_hp_koopman_con_epoca_0_y_curva_pre(datos_sinteticos):
    khp = _folder(datos_sinteticos, "ae_khp")
    doc = ae.leer_hp_curvas(khp)

    curvas = ae.curvas_hp(doc)
    curva = curvas[curvas["combo"].astype(str) == "x1_sigmoide"]

    assert len(curva) == 31
    assert sorted(set(curva["epoca"])) == list(range(0, 31))
    assert curva["lin"].notna().all()
    assert curva["num_lin"].notna().all()
    assert curva["den_lin"].notna().all()
    assert set(curvas["combo"].astype(str)) == {"x1_sigmoide", "x5_sigmoide"}

    pre = ae.curva_pre_hp(doc)
    assert list(pre.columns) == list(ae.CURVA_PRE_COLUMNS)
    assert len(pre) == 60
    assert sorted(set(pre["epoca"])) == list(range(1, 31))


# --- Configs ------------------------------------------------------------------
def test_configs_ae_de_una_fila_sin_columna_elegida(datos_sinteticos):
    fija = _folder(datos_sinteticos, "ae_fija")
    doc = ae.leer_configs(fija)

    tabla = ae.configs(doc)

    assert len(tabla) == 1
    assert "elegida" not in tabla.columns
    assert {"d", "ridge", "corte"} <= set(tabla.columns)
    assert "puntaje" not in tabla.columns
    assert "control_test" not in tabla.columns
    assert "en_tolerancia" not in tabla.columns
    assert ae.sin_eleccion(doc) is True
    assert ae.elegida(doc)["corte"] == 30


def test_configs_sin_sin_eleccion_mantiene_elegida():
    doc = {
        "elegida": {"d": 64},
        "configs": [{"d": 64, "elegida": True}, {"d": 32}],
    }

    tabla = ae.configs(doc)

    assert "elegida" in tabla.columns
    assert int(tabla["elegida"].sum()) == 1


def test_configs_koopman_por_combo_y_corte(datos_sinteticos):
    khp = _folder(datos_sinteticos, "ae_khp")

    tabla = ae.configs(ae.leer_configs(khp))

    assert len(tabla) == 4
    assert {"combo", "corte", "puntaje"} <= set(tabla.columns)
    assert "d" not in tabla.columns
    assert not {"f1", "tp", "fp", "fn", "dias", "en_tolerancia"} & set(
        tabla.columns
    )
    assert "elegida" not in tabla.columns
    fila = tabla[
        (tabla["corte"] == 30) & tabla["combo"].str.contains("w_lin_factor=1.0")
    ].iloc[0]
    assert fila["corte"] == pytest.approx(30)


def test_configs_vacio():
    assert ae.configs({}).empty
    assert ae.elegida({}) == {}
    assert ae.sin_eleccion({}) is False
