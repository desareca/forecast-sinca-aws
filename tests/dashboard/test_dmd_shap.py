"""Tests de `dashboard/calc/dmd_shap.py` (design 7)."""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from sinca.dashboard import models
from sinca.dashboard.calc import campaigns, dmd_shap, precalc
from sinca.ingest.store import Store
from sinca.train import zona_frame

from conftest import comparar_con_job

RAIZ = Path(__file__).resolve().parents[2]
REALES = ("dmd-sin-pesos-20261129-0125", "dmd-con-pesos-20261129-0127")
HAY_REALES = all(
    (RAIZ / "data" / "training" / nombre / "zona" / "operadores.npz").is_file()
    and (RAIZ / "data" / precalc.PRECALC_DIR / nombre / precalc.SHAP_FILE).is_file()
    for nombre in REALES
)

# Cifras del SHAP de 009 (suma de los aportes sobre horas y grupos, por salida)
# calculadas antes del Tramo 2; no deben cambiar (design 2).
REFERENCIA_009 = {
    "dmd-sin-pesos-20261129-0125": np.array(
        [
            1368.71655699,
            124.37528873,
            -296.03674247,
            -3671.99731593,
            1898.79794071,
            -3593.53408521,
        ]
    ),
    "dmd-con-pesos-20261129-0127": np.array(
        [
            -6606.65506444,
            -7385.99988981,
            -6145.17802737,
            -6081.44087331,
            -7194.27608543,
            -7212.49158883,
        ]
    ),
}


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture(autouse=True)
def _precalc(precalc_dmd):
    """El SHAP del dashboard se lee del precálculo (design 8)."""
    return precalc_dmd


def test_retardos_recorta_los_grupos_que_no_existen():
    assert dmd_shap.retardos(2) == ((0, 5),)
    assert len(dmd_shap.retardos(24)) == 2
    assert len(dmd_shap.retardos(48)) == 3
    assert len(dmd_shap.retardos(72)) == 4
    assert len(dmd_shap.retardos(96)) == 5
    assert len(dmd_shap.retardos(120)) == 6
    assert len(dmd_shap.retardos(144)) == 7
    assert dmd_shap.retardos(144) == dmd_shap.RETARDOS


@pytest.mark.parametrize(
    "h, grupos", [(24, 2), (48, 3), (72, 4), (96, 5), (144, 7)]
)
def test_retardos_segun_h(h, grupos):
    assert len(dmd_shap.grupos(("a",), h)) == grupos * 1


def test_shap_grupos_reparte_los_retardos():
    h, series = 8, 2
    desv = np.array([2.0, 3.0])
    aporte = np.arange(1, h * series + 1, dtype=float)[:, None] * np.ones((1, series))
    estados = np.zeros((1, h * series))
    estados[0, 6 * series] = 1.0  # serie 0, retardo 6 h: grupo 6-23

    salida = dmd_shap.shap_grupos(estados, aporte, desv, h)

    assert salida.shape == (1, series, 2 * series)
    np.testing.assert_allclose(salida[0, :, 2], 13.0 * desv)
    np.testing.assert_allclose(
        salida.sum(axis=2)[0], estados[0] @ aporte * desv
    )


def test_grupos_meteo_usan_los_retardos_dados():
    grupos = dmd_shap.grupos_meteo(("m1", "m2"), 48)

    assert [grupo.ini for grupo in grupos] == [0, 0]
    assert [grupo.fin for grupo in grupos] == [47, 47]
    assert {grupo.tipo for grupo in grupos} == {dmd_shap.TIPO_METEO}


def test_shap_meteo_suma_los_48_retardos():
    rng = np.random.default_rng(0)
    h, series, n_meteo, filas = 6, 2, 3, 4
    mp = h * series
    estados = rng.normal(size=(filas, mp + 48 * n_meteo))
    aporte = rng.normal(size=(mp + 48 * n_meteo, series))
    desv = np.array([2.0, 3.0])

    partes = dmd_shap.shap_meteo(estados, aporte, desv, h, series, 48)

    assert partes.shape == (filas, series, n_meteo)
    np.testing.assert_allclose(
        partes.sum(axis=2), (estados[:, mp:] @ aporte[mp:]) * desv
    )


def test_suma_del_fixture_iguala_el_predict(datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]

    shap = models.load_shap(campana)

    assert len(shap.horas) == 72
    assert shap.shap.shape == (72, 6, 6)
    assert [grupo.nombre for grupo in shap.grupos[:2]] == [
        "pm25-plc2 0-5 h",
        "pm10-plc2 0-5 h",
    ]
    np.testing.assert_allclose(shap.suma(), shap.predicho, rtol=0, atol=1e-6)


def test_aportes_suman_100_por_salida(datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]

    shap = models.load_shap(campana)
    tabla = dmd_shap.aportes(shap)

    assert list(tabla.columns) == list(dmd_shap.APORTES_COLUMNS)
    assert len(tabla) == len(shap.salidas) * len(shap.grupos)
    assert (tabla["valor"] >= 0).all()
    for _, grupo in tabla.groupby("salida"):
        assert float(grupo["pct"].sum()) == pytest.approx(100.0)

    entradas = dmd_shap.por_entrada(tabla)
    assert len(entradas) == len(shap.salidas) ** 2
    propias = dmd_shap.propia_vs_otras(tabla)
    assert list(propias["salida"]) == list(shap.salidas)
    assert (propias["pct_propia"] + propias["pct_otras"]).tolist() == pytest.approx(
        [100.0] * len(shap.salidas)
    )


def test_cuatro_grupos_de_retardo_con_h_72():
    salidas = ("a", "b")
    grupos = dmd_shap.grupos(salidas, 72)
    shap = dmd_shap.Shap(
        campana="",
        horas=pd.DatetimeIndex([]),
        shap=np.ones((2, len(salidas), len(grupos))),
        media=np.zeros(len(salidas)),
        desv=np.ones(len(salidas)),
        predicho=np.zeros((2, len(salidas))),
        grupos=grupos,
        salidas=salidas,
    )

    tabla = dmd_shap.por_retardo(dmd_shap.aportes(shap))

    assert len(grupos) == len(salidas) * 4
    assert set(tabla["retardo"]) == {"0-5 h", "6-23 h", "24-47 h", "48-71 h"}
    assert len(tabla) == len(salidas) * 4


def test_grupos_de_calendario_por_nombre():
    control = (
        "fourier_daily_sin",
        "fourier_daily_cos",
        "dow_sin",
        "dow_cos",
        "is_holiday",
        "gec_window",
    )

    grupos = dmd_shap.grupos_calendario(control)

    assert [grupo.serie for grupo in grupos] == [
        "hora",
        "día de la semana",
        "feriado",
        "GEC",
    ]
    assert {grupo.tipo for grupo in grupos} == {dmd_shap.TIPO_CALENDARIO}
    assert dmd_shap.grupos_calendario(("is_holiday",))[0].nombre == "feriado"


def test_grupos_sin_entradas_son_solo_mp():
    assert {grupo.tipo for grupo in dmd_shap.grupos(("a", "b"), 72)} == {
        dmd_shap.TIPO_MP
    }


def test_clave_de_cache_usa_el_mtime_del_precalculo(precalc_dmd):
    campana = precalc_dmd["training"]["dmd"]
    path = precalc.ruta(
        Path(precalc_dmd["root"]), campana, precalc.SHAP_FILE
    )

    assert models.precalc_key(campana, precalc.SHAP_FILE) == (
        f"{campana}/{precalc.SHAP_FILE}:{path.stat().st_mtime_ns}"
    )


@pytest.mark.skipif(not HAY_REALES, reason="sin campañas DMD reales en data/")
@pytest.mark.parametrize(
    "campana",
    [REALES[0], pytest.param(REALES[1], marks=pytest.mark.real)],
)
def test_suma_con_datos_reales(monkeypatch, campana):
    """La campaña 009 (0125) no lleva `real`: es la lectura real mínima de `make test`."""
    monkeypatch.setenv("SINCA_DATA_DIR", str(RAIZ / "data"))

    shap = models.load_shap(campana)

    assert len(shap.horas) > 0
    assert shap.shap.shape[1] == 6
    assert len(shap.grupos) == 24
    assert len(shap.horas) == 6966
    np.testing.assert_allclose(
        shap.shap.sum(axis=(0, 2)), REFERENCIA_009[campana], rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(shap.suma(), shap.predicho, rtol=0, atol=1e-6)
    comparar_con_job(shap, RAIZ / "data" / "training" / campana, atol=1e-4)


BASE = "dmd-base-sin-pesos-20261202-0014"
HAY_BASE = (
    (RAIZ / "data" / "training" / BASE / "zona" / "operadores.npz").is_file()
    and (RAIZ / "data" / precalc.PRECALC_DIR / BASE / precalc.SHAP_FILE).is_file()
)


@pytest.mark.real
@pytest.mark.skipif(not HAY_BASE, reason="sin campaña DMD base real en data/")
def test_suma_con_la_base_real(monkeypatch):
    monkeypatch.setenv("SINCA_DATA_DIR", str(RAIZ / "data"))

    shap = models.load_shap(BASE)

    assert len(shap.grupos) == 30
    np.testing.assert_allclose(shap.suma(), shap.predicho, rtol=0, atol=1e-6)
    comparar_con_job(shap, RAIZ / "data" / "training" / BASE, atol=1e-4)


def test_suma_del_fixture_h_96_iguala_el_job(datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd_base96"]
    carpeta = datos_sinteticos["root"] / "training" / campana

    shap = models.load_shap(campana)

    assert len(shap.grupos) == 30
    np.testing.assert_allclose(shap.suma(), shap.predicho, rtol=0, atol=1e-6)
    comparar_con_job(shap, carpeta, atol=1e-6)


def test_suma_del_fixture_con_calendario_iguala_el_job(datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd_cal"]
    carpeta = datos_sinteticos["root"] / "training" / campana

    shap = models.load_shap(campana)

    assert shap.shap.shape[1] == 6
    assert len(shap.grupos) == 6 + 4
    tipos = [grupo.tipo for grupo in shap.grupos]
    assert tipos[:6] == [dmd_shap.TIPO_MP] * 6
    assert tipos[6:] == [dmd_shap.TIPO_CALENDARIO] * 4
    np.testing.assert_allclose(shap.suma(), shap.predicho, rtol=0, atol=1e-6)
    comparar_con_job(shap, carpeta, atol=1e-6)


CALENDARIO = ("dmd-cal-sin-pesos-20261202-0027", "dmd-cal-con-pesos-20261202-0031")
HAY_CALENDARIO = all(
    (RAIZ / "data" / "training" / nombre / "zona" / "operadores.npz").is_file()
    for nombre in CALENDARIO
)


@pytest.mark.real
@pytest.mark.skipif(not HAY_CALENDARIO, reason="sin campañas con calendario en data/")
@pytest.mark.parametrize("campana", CALENDARIO)
def test_suma_con_calendario_real(monkeypatch, campana):
    monkeypatch.setenv("SINCA_DATA_DIR", str(RAIZ / "data"))

    shap = models.load_shap(campana)

    assert len(shap.grupos) == 30 + 4
    assert {grupo.tipo for grupo in shap.grupos[-4:]} == {dmd_shap.TIPO_CALENDARIO}
    np.testing.assert_allclose(shap.suma(), shap.predicho, rtol=0, atol=1e-6)
    comparar_con_job(shap, RAIZ / "data" / "training" / campana, atol=1e-4)


def test_suma_del_fixture_con_meteo_y_calendario_iguala_el_job(datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd_meteo_cal"]
    carpeta = datos_sinteticos["root"] / "training" / campana

    shap = models.load_shap(campana)

    assert shap.shap.shape[1] == 6
    assert len(shap.grupos) == 6 + 5 + 4
    tipos = [grupo.tipo for grupo in shap.grupos]
    assert tipos[:6] == [dmd_shap.TIPO_MP] * 6
    assert tipos[6:11] == [dmd_shap.TIPO_METEO] * 5
    assert tipos[11:] == [dmd_shap.TIPO_CALENDARIO] * 4
    np.testing.assert_allclose(shap.suma(), shap.predicho, rtol=0, atol=1e-6)
    comparar_con_job(shap, carpeta, atol=1e-6)


def test_cargar_usa_la_meteo_guardada_sin_imputar(datos_sinteticos, monkeypatch):
    campana = datos_sinteticos["training"]["dmd_meteo_cal"]
    carpeta = datos_sinteticos["root"] / "training" / campana

    def espia(*args, **kwargs):
        raise AssertionError("no debe imputar con meteo_test.parquet")

    monkeypatch.setattr(zona_frame, "imputar_meteo", espia)
    shap = models.load_shap(campana)

    np.testing.assert_allclose(shap.suma(), shap.predicho, rtol=0, atol=1e-6)
    comparar_con_job(shap, carpeta, atol=1e-6)


def test_cargar_sin_meteo_guardada_reimputa_igual(datos_sinteticos, tmp_path, monkeypatch):
    campana = datos_sinteticos["training"]["dmd_meteo_cal"]
    origen = datos_sinteticos["root"] / "training" / campana / "zona"
    destino = tmp_path / campana / "zona"
    destino.mkdir(parents=True)
    for nombre in ("params.json", "operadores.npz"):
        shutil.copy(origen / nombre, destino / nombre)

    con = dmd_shap.cargar(Store(str(datos_sinteticos["root"])), origen, campana)

    llamados: list[int] = []
    original = zona_frame.imputar_meteo

    def espia(*args, **kwargs):
        llamados.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(zona_frame, "imputar_meteo", espia)
    sin = dmd_shap.cargar(Store(str(datos_sinteticos["root"])), destino, campana)

    assert llamados
    np.testing.assert_allclose(sin.suma(), con.suma(), rtol=0, atol=1e-12)
    np.testing.assert_allclose(sin.predicho, con.predicho, rtol=0, atol=1e-12)
    assert [grupo.nombre for grupo in sin.grupos] == [
        grupo.nombre for grupo in con.grupos
    ]


def test_aportes_con_meteo_suman_100_y_las_tablas_son_solo_mp(datos_sinteticos):
    shap = models.load_shap(datos_sinteticos["training"]["dmd_meteo_cal"])
    tabla = dmd_shap.aportes(shap)

    assert set(tabla["tipo"]) == {
        dmd_shap.TIPO_MP,
        dmd_shap.TIPO_METEO,
        dmd_shap.TIPO_CALENDARIO,
    }
    for _, grupo in tabla.groupby("salida"):
        assert float(grupo["pct"].sum()) == pytest.approx(100.0)

    retardos = dmd_shap.por_retardo(tabla)
    assert set(retardos["retardo"]) == {"0-5 h"}
    propias = dmd_shap.propia_vs_otras(tabla)
    assert (propias["pct_propia"] + propias["pct_otras"] < 100.0).all()


METEO = (
    "dmd-meteo-sin-pesos-20261202-0015",
    "dmd-meteo-con-pesos-20261202-0017",
    "dmd-meteo-cal-sin-pesos-20261202-0002",
)
HAY_METEO = all(
    (RAIZ / "data" / "training" / nombre / "zona" / "operadores.npz").is_file()
    for nombre in METEO
)
@pytest.mark.real
@pytest.mark.skipif(not HAY_METEO, reason="sin campañas con meteo en data/")
@pytest.mark.parametrize("campana", METEO)
def test_suma_con_meteo_real(monkeypatch, campana):
    monkeypatch.setenv("SINCA_DATA_DIR", str(RAIZ / "data"))

    shap = models.load_shap(campana)

    assert [grupo.tipo for grupo in shap.grupos].count(dmd_shap.TIPO_METEO) == 5
    np.testing.assert_allclose(shap.suma(), shap.predicho, rtol=0, atol=1e-6)
    comparar_con_job(shap, RAIZ / "data" / "training" / campana, atol=1e-4)


def test_cargar_rechaza_dim_estado_que_no_calza(datos_sinteticos, monkeypatch):
    campana = datos_sinteticos["training"]["dmd"]
    zona = datos_sinteticos["root"] / "training" / campana / "zona"
    monkeypatch.setattr(
        dmd_shap, "zona_info", lambda folder: campaigns.ZonaInfo(h=2, dim_estado=1)
    )

    with pytest.raises(ValueError, match="dim_estado"):
        dmd_shap.cargar(Store(str(datos_sinteticos["root"])), zona, campana)


def test_soporta_meteo_y_calendario():
    assert dmd_shap.ENTRADAS_SOPORTADAS == ("meteo", "calendario")


def test_cargar_rechaza_entradas_no_soportadas(tmp_path):
    zona = tmp_path / "zona"
    zona.mkdir()
    (zona / "params.json").write_text('{"entradas": ["nieve"]}', encoding="utf-8")

    with pytest.raises(ValueError, match="nieve"):
        dmd_shap.cargar(Store(str(tmp_path)), zona, "x")


def test_cargar_rechaza_operadores_que_no_calzan(datos_sinteticos, tmp_path):
    campana = datos_sinteticos["training"]["dmd_cal"]
    origen = datos_sinteticos["root"] / "training" / campana / "zona"
    zona = tmp_path / "campana" / "zona"
    zona.mkdir(parents=True)
    shutil.copy(origen / "params.json", zona / "params.json")
    with np.load(origen / "operadores.npz") as data:
        arrays = {nombre: data[nombre].copy() for nombre in data.files}
    arrays["test_media"] = arrays["test_media"] + 1.0
    np.savez(zona / "operadores.npz", **arrays)

    with pytest.raises(ValueError, match="validated/"):
        dmd_shap.cargar(Store(str(datos_sinteticos["root"])), zona, campana)


def test_cargar_rechaza_control_que_no_calza(datos_sinteticos, tmp_path):
    campana = datos_sinteticos["training"]["dmd_cal"]
    origen = datos_sinteticos["root"] / "training" / campana / "zona"
    zona = tmp_path / "campana" / "zona"
    zona.mkdir(parents=True)
    shutil.copy(origen / "params.json", zona / "params.json")
    with np.load(origen / "operadores.npz") as data:
        arrays = {nombre: data[nombre].copy() for nombre in data.files}
    arrays["test_cmedia"] = arrays["test_cmedia"] + 0.5
    np.savez(zona / "operadores.npz", **arrays)

    with pytest.raises(ValueError, match="validated/"):
        dmd_shap.cargar(Store(str(datos_sinteticos["root"])), zona, campana)


def _shap_minimo(tmp_path, horas: int = 3):
    """Shap de 2 series con `carpeta/<serie>/predictions.parquet` del job."""
    index = pd.date_range("2026-01-01", periods=horas, freq="h", tz="America/Santiago")
    salidas = ("a", "b")
    shap = dmd_shap.Shap(
        campana="x",
        horas=index,
        shap=np.zeros((horas, len(salidas), 0)),
        media=np.zeros(len(salidas)),
        desv=np.ones(len(salidas)),
        predicho=np.zeros((horas, len(salidas))),
        grupos=(),
        salidas=salidas,
        target=np.full((horas, len(salidas)), 1.0),
    )
    for serie in salidas:
        (tmp_path / serie).mkdir()
        pd.DataFrame(
            {
                "ventana": "test",
                "tramo": "test",
                "timestamp": index,
                "y_true": 1.0,
                "y_pred": 0.0,
            }
        ).to_parquet(tmp_path / serie / "predictions.parquet", index=False)
    return shap


def test_comparar_con_job_exige_las_mismas_horas(tmp_path):
    shap = _shap_minimo(tmp_path)
    comparar_con_job(shap, tmp_path)

    path = tmp_path / "a" / "predictions.parquet"
    job = pd.read_parquet(path)
    extra = job.iloc[[-1]].copy()
    extra["timestamp"] = pd.Timestamp(extra["timestamp"].iloc[0]) + pd.Timedelta(hours=1)
    pd.concat([job, extra], ignore_index=True).to_parquet(path, index=False)

    with pytest.raises(AssertionError, match="sobran"):
        comparar_con_job(shap, tmp_path)


def test_comparar_con_job_exige_que_no_falte_ninguna(tmp_path):
    shap = _shap_minimo(tmp_path)
    path = tmp_path / "b" / "predictions.parquet"
    pd.read_parquet(path).iloc[:-1].to_parquet(path, index=False)

    with pytest.raises(AssertionError, match="faltan"):
        comparar_con_job(shap, tmp_path)


# Las 8 campañas DMD (2 de 009 y 6 de 011): suma exacta contra `predicho` y el
# `predictions.parquet` del job (tramo 5, tarea 5.4).
OCHO = (
    "dmd-sin-pesos-20261129-0125",
    "dmd-con-pesos-20261129-0127",
    "dmd-base-sin-pesos-20261202-0014",
    "dmd-meteo-sin-pesos-20261202-0015",
    "dmd-meteo-con-pesos-20261202-0017",
    "dmd-cal-sin-pesos-20261202-0027",
    "dmd-cal-con-pesos-20261202-0031",
    "dmd-meteo-cal-sin-pesos-20261202-0002",
)
HAY_OCHO = all(
    (RAIZ / "data" / "training" / nombre / "zona" / "operadores.npz").is_file()
    for nombre in OCHO
)


@pytest.mark.real
@pytest.mark.skipif(not HAY_OCHO, reason="sin las 8 campañas DMD en data/")
@pytest.mark.parametrize("campana", OCHO)
def test_suma_exacta_con_las_ocho(monkeypatch, campana):
    monkeypatch.setenv("SINCA_DATA_DIR", str(RAIZ / "data"))

    shap = models.load_shap(campana)

    np.testing.assert_allclose(shap.suma(), shap.predicho, rtol=0, atol=1e-6)
    comparar_con_job(shap, RAIZ / "data" / "training" / campana, atol=1e-4)
