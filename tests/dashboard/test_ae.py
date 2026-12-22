"""Tests de `dashboard/calc/ae.py` (design 9, tramo 9)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc import ae, cobertura
from sinca.dashboard.data import data_dir
from sinca.ingest.config import TIMEZONE
from sinca.train import config, partition


def _folder(datos_sinteticos, clave: str):
    return data_dir() / "training" / datos_sinteticos["training"][clave]


# --- 9.1 Selector y lectores tolerantes --------------------------------------
def test_listar_ae_incluye_las_ae_y_excluye_con_motivo(datos_sinteticos):
    training = datos_sinteticos["training"]
    incluidas, excluidas = ae.listar_ae(data_dir())

    nombres = {item.carpeta.name for item in incluidas}
    assert {training["ae_fija"], training["ae_gec"], training["ae_log"]} <= nombres
    motivos = {item.carpeta.name: motivo for item, motivo in excluidas}
    assert motivos[training["dmd"]] == cobertura.MOTIVO_SIN_HP_CURVAS


def test_lectores_tolerantes(datos_sinteticos):
    fija = _folder(datos_sinteticos, "ae_fija")
    gec = _folder(datos_sinteticos, "ae_gec")

    assert ae.leer_configs(fija)["configs"]
    assert ae.leer_entrenamiento(fija)["semillas"]
    assert ae.leer_curvas(fija) == {}
    assert ae.leer_curvas(gec)["busqueda"]
    assert ae.leer_configs(data_dir() / "training" / "no-existe") == {}


# --- 9.2 Reconstrucción -------------------------------------------------------
def test_indice_7800_horas_desde_el_test():
    indice = ae.indice_reconstruccion(7800)

    assert len(indice) == 7800
    assert indice[0] == pd.Timestamp(partition.TEST_INI, tz=TIMEZONE)
    assert indice[-1] == pd.Timestamp("2026-11-21 23:00", tz=TIMEZONE)
    assert (indice[1] - indice[0]) == pd.Timedelta("1h")


def test_reconstruccion_cubre_el_test_del_fixture(datos_sinteticos):
    fija = _folder(datos_sinteticos, "ae_fija")

    rec = ae.reconstruccion(fija)

    assert rec.shape == (7800, len(config.ALL_SERIES))
    assert rec.index[0] == pd.Timestamp(partition.TEST_INI, tz=TIMEZONE)
    assert list(rec.columns) == list(config.ALL_SERIES)


def test_indice_que_no_calza_da_error():
    indice = ae.indice_reconstruccion(24)
    predicciones = pd.DataFrame(
        {"tramo": ["test"], "timestamp": [indice[-1] + pd.Timedelta("1h")]}
    )

    with pytest.raises(ae.IndiceNoCalza):
        ae.verificar_indice(indice, predicciones)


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


# --- 9.3 Curvas ---------------------------------------------------------------
def test_entrenamiento_tolera_pred_nula(datos_sinteticos):
    log = _folder(datos_sinteticos, "ae_log")

    curvas = ae.curvas_entrenamiento(ae.leer_entrenamiento(log))

    assert len(curvas) == 20
    assert curvas["rec"].notna().all()
    assert curvas["pred"].isna().all()


def test_curvas_entrenamiento_por_semilla(datos_sinteticos):
    fija = _folder(datos_sinteticos, "ae_fija")

    curvas = ae.curvas_entrenamiento(ae.leer_entrenamiento(fija))

    assert list(curvas.columns) == list(ae.CURVAS_COLUMNS)
    assert list(curvas["epoca"]) == list(range(1, 21))
    assert curvas["pred"].notna().all()


def test_curva_busqueda_marca_mejor_epoca_baja_lr_y_parada(datos_sinteticos):
    gec = _folder(datos_sinteticos, "ae_gec")

    curva = ae.curva_busqueda(ae.leer_curvas(gec))

    assert curva is not None
    assert curva["epocas"] == 20
    assert curva["mejor_epoca"] == 15
    assert curva["baja_lr"] == (8,)
    assert sorted(set(curva["curvas"]["epoca"])) == list(range(1, 21))
    assert set(curva["curvas"]["ridge"]) == {"0.001", "0.0001"}
    assert len(curva["curvas"]) == 40


def test_curva_busqueda_sin_coincidencia():
    assert ae.curva_busqueda({}, d=16) is None
    assert ae.curva_busqueda({"busqueda": []}) is None


def test_histogramas_de_busqueda_y_reajuste(datos_sinteticos):
    gec = _folder(datos_sinteticos, "ae_gec")

    hist = ae.histogramas(ae.leer_curvas(gec))

    assert list(hist.columns) == list(ae.HISTOGRAMA_COLUMNS)
    assert len(hist) == 4
    pares = set(zip(hist["origen"], hist["tipo"]))
    assert pares == {
        (origen, tipo)
        for origen in ae.HISTOGRAMA_ORIGENES
        for tipo in ae.HISTOGRAMA_TIPOS
    }
    mejor = hist[(hist["origen"] == "busqueda") & (hist["tipo"] == "mejor_epoca")]
    assert mejor.iloc[0]["epoca"] == 15
    assert mejor.iloc[0]["n"] == 1


def test_epocas_del_test(datos_sinteticos):
    gec = _folder(datos_sinteticos, "ae_gec")
    fija = _folder(datos_sinteticos, "ae_fija")

    assert ae.epocas_test(ae.leer_curvas(gec)) == {"epocas": 9, "baja_lr_en": 6}
    assert ae.epocas_test(ae.leer_curvas(fija)) == {"epocas": None, "baja_lr_en": None}


# --- 9.4 Configs --------------------------------------------------------------
def test_configs_gec_con_mejor_epoca_mediana(datos_sinteticos):
    gec = _folder(datos_sinteticos, "ae_gec")

    tabla = ae.configs(ae.leer_configs(gec))

    assert len(tabla) == 9
    assert "mejor_epoca_mediana" in tabla.columns
    assert tabla["elegida"].sum() == 1
    assert tabla.loc[tabla["elegida"], "ridge"].iloc[0] == pytest.approx(0.0001)
    assert set(ae.CONFIGS_COLUMNS) <= set(tabla.columns)


def test_configs_fijas_sin_mejor_epoca_mediana(datos_sinteticos):
    fija = _folder(datos_sinteticos, "ae_fija")

    tabla = ae.configs(ae.leer_configs(fija))

    assert len(tabla) == 12
    assert "mejor_epoca_mediana" not in tabla.columns
    assert tabla["elegida"].sum() == 1


def test_control_test_dos_filas(datos_sinteticos):
    fija = _folder(datos_sinteticos, "ae_fija")

    control = ae.control_test(ae.leer_configs(fija))

    assert list(control.columns) == list(ae.CONTROL_COLUMNS)
    assert list(control["criterio"]) == ["mejor rmse_pond", "elegida"]
    assert control.loc[0, "rmse_pond"] == pytest.approx(27.0)
    assert control.loc[1, "rmse_pond"] == pytest.approx(27.5)
