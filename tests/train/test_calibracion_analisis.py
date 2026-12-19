"""Tests sinteticos de `calibracion_analisis` (D65, design 11)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from sinca.train import calibracion_analisis as ca
from sinca.train import config, hp_sp_analisis as ha

ROOT = Path(__file__).resolve().parents[2]


def _script_analisis():
    path = ROOT / "scripts" / "analisis_calibracion.py"
    spec = importlib.util.spec_from_file_location("analisis_calibracion", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- Filas comunes y regla D65 ------------------------------------------------
def test_filas_comunes_exige_finitas_en_todas_las_predicciones():
    a = np.array([[1.0, 2.0], [3.0, np.nan], [5.0, 6.0]])
    b = np.array([[1.0, 2.0], [3.0, 4.0], [np.inf, 6.0]])

    assert ca.filas_comunes([a, b]).tolist() == [True, False, False]


@pytest.mark.parametrize(
    "rmse,f1,ref_rmse,ref_f1",
    [
        (0.97 * 20.0, 0.78, 20.0, 0.80),
        (0.98 * 20.0 - 1e-9, 0.77, 20.0, 0.80),
    ],
)
def test_regla_i_bordes_validos(rmse, f1, ref_rmse, ref_f1):
    regla = ca.evaluar_regla(rmse, f1, ref_rmse, ref_f1)
    assert regla["i"] is True
    assert regla["mejora"] is True


@pytest.mark.parametrize(
    "rmse,f1",
    [
        (0.98 * 20.0, 0.80),  # rmse en el borde: no es estricto
        (0.97 * 20.0, 0.77 - 0.0001),  # F1 bajo ref - 0,03
    ],
)
def test_regla_i_bordes_invalidos(rmse, f1):
    regla = ca.evaluar_regla(rmse, f1, 20.0, 0.80)
    assert regla["i"] is False


def test_regla_ii_bordes():
    ok = ca.evaluar_regla(1.02 * 20.0, 0.83, 20.0, 0.80)
    assert ok["ii"] is True and ok["mejora"] is True
    assert ca.evaluar_regla(20.0, 0.8299, 20.0, 0.80)["ii"] is False
    assert ca.evaluar_regla(1.02 * 20.0 + 0.01, 0.83, 20.0, 0.80)["ii"] is False


def test_regla_escenario_spec_097_y_f1_menos_002():
    regla = ca.evaluar_regla(0.97 * 100.0, 0.78, 100.0, 0.80)

    assert regla == {"i": True, "ii": False, "mejora": True}
    assert ca.veredicto(regla) == "i"


# --- Criterios (a1), (a2) y (b) ----------------------------------------------
def test_criterio_a1_dentro_de_uno_por_ciento():
    assert ca.criterio_a1(17.4, 17.3) is True
    assert ca.criterio_a1(17.8, 17.3) is False
    assert ca.criterio_a1(17.3 * 1.01 + 1e-6, 17.3) is False
    assert ca.criterio_a1(17.3 * 0.99 - 1e-6, 17.3) is False
    assert ca.criterio_a1(None) is False


def test_criterio_b_limites():
    assert ca.criterio_b(1.02 * 20.0, 0.77, 20.0, 0.80) is True
    assert ca.criterio_b(1.0201 * 20.0, 0.80, 20.0, 0.80) is False
    assert ca.criterio_b(20.0, 0.77 - 0.0001, 20.0, 0.80) is False


def test_baja_rmse_a2():
    assert ca.baja_rmse(17.0, 17.5) is True
    assert ca.baja_rmse(17.5, 17.0) is False
    assert ca.baja_rmse(17.0, 17.0) is False
    assert ca.baja_rmse(None, 17.0) is False


# --- Regla del Grupo 2 contra su control -------------------------------------
def test_evaluar_grupo2_usa_el_control_como_referencia():
    control = {"rmse_pond": 20.0, "f1": 0.80}
    calibrada = {"rmse_pond": 0.97 * 20.0, "f1": 0.78}

    regla = ca.evaluar_grupo2(calibrada, control)

    assert regla == {"i": True, "ii": False, "mejora": True, "veredicto": "i"}


def test_evaluar_grupo2_misma_red_no_mejora():
    valor = {"rmse_pond": 20.0, "f1": 0.80}

    regla = ca.evaluar_grupo2(valor, dict(valor))

    assert regla["mejora"] is False
    assert regla["veredicto"] == "no"


@pytest.mark.parametrize(
    "rmse,f1,esperado",
    [
        (1.02 * 20.0, 0.83, {"i": False, "ii": True, "mejora": True, "veredicto": "ii"}),
        (0.98 * 20.0, 0.80, {"i": False, "ii": False, "mejora": False, "veredicto": "no"}),
        (0.97 * 20.0, 0.77 - 0.0001, {"i": False, "ii": False, "mejora": False, "veredicto": "no"}),
        (1.02 * 20.0 + 0.01, 0.83, {"i": False, "ii": False, "mejora": False, "veredicto": "no"}),
    ],
)
def test_evaluar_grupo2_bordes_de_la_regla(rmse, f1, esperado):
    regla = ca.evaluar_grupo2(
        {"rmse_pond": rmse, "f1": f1}, {"rmse_pond": 20.0, "f1": 0.80}
    )

    assert regla == esperado


def test_evaluar_grupo2_sin_datos_no_mejora():
    assert ca.evaluar_grupo2({}, {"rmse_pond": 20.0, "f1": 0.80})["mejora"] is False
    assert ca.evaluar_grupo2(None, None)["veredicto"] == "no"


# --- Resumen de a, b, c por serie y epoca ------------------------------------
def test_resumen_parametros_por_serie_y_epoca():
    filas = [
        {"serie": "pm25-plc2", "epoca": 2, "a": -1.0, "b": 1.1, "c": 0.2},
        {"serie": "pm25-plc2", "epoca": 2, "a": -3.0, "b": np.nan, "c": 0.4},
        {"serie": "pm25-plc2", "epoca": 1, "a": 0.0, "b": 1.0, "c": 0.0},
        {"serie": "otra", "epoca": 9, "a": 5.0, "b": 1.0, "c": 0.0},
    ]

    resumen = ca.resumen_parametros(
        filas, ("pm25-plc2",), campos=("a", "b", "c")
    )

    assert [r["epoca"] for r in resumen] == [1, 2]
    assert resumen[0]["n"] == 1
    assert resumen[0]["a_med"] == pytest.approx(0.0)
    assert resumen[1]["n"] == 2
    assert resumen[1]["a_med"] == pytest.approx(-2.0)
    assert resumen[1]["a_min"] == pytest.approx(-3.0)
    assert resumen[1]["a_max"] == pytest.approx(-1.0)
    assert resumen[1]["b_med"] == pytest.approx(1.1)
    assert resumen[1]["c_med"] == pytest.approx(0.3)

    sin_epoca = ca.resumen_parametros(
        filas, ("pm25-plc2",), campos=("a",), por_epoca=False
    )
    assert len(sin_epoca) == 1
    assert "epoca" not in sin_epoca[0]
    assert sin_epoca[0]["a_med"] == pytest.approx(-1.0)


# --- Bootstrap de semanas ----------------------------------------------------
def test_indices_bootstrap_reproducible_y_con_suma_de_semanas():
    m1 = ca.indices_bootstrap(12, n_boot=50, seed=7)
    m2 = ca.indices_bootstrap(12, n_boot=50, seed=7)
    m3 = ca.indices_bootstrap(12, n_boot=50, seed=8)

    assert np.array_equal(m1, m2)
    assert not np.array_equal(m1, m3)
    assert m1.shape == (50, 12)
    assert np.allclose(m1.sum(axis=1), 12)


def _est_simple(num, den, conteos):
    return {
        "num": np.asarray(num, dtype=float),
        "den": np.asarray(den, dtype=float),
        "conteos": np.asarray(conteos, dtype=float),
    }


def test_metricas_desde_estadisticas_a_mano():
    # 2 semanas, 2 ventanas, 1 serie: rmse = sqrt(num/den) por ventana y prom.
    num = np.array([[[4.0], [16.0]], [[9.0], [9.0]]])
    den = np.ones((2, 2, 1))
    conteos = np.array([[2.0, 1.0, 1.0, 0.0], [1.0, 1.0, 2.0, 0.0]])
    est = _est_simple(num, den, conteos)

    base = ca.metricas_desde_estadisticas(est)
    # ventana 0: num 4+9, den 2 -> sqrt(6,5); ventana 1: num 16+9 -> 5/sqrt2
    esperado_rmse = (np.sqrt(13.0 / 2.0) + np.sqrt(25.0 / 2.0)) / 2.0
    assert base["rmse_pond"] == pytest.approx(esperado_rmse)
    # conteos: tp=3, fp=2, fn=3 -> f1 = 6/(6+2+3)
    assert base["f1"] == pytest.approx(6.0 / 11.0)

    # Solo la semana 0 (multiplicidad [1, 0]): ventana 0 sqrt(4), ventana1 sqrt(16).
    primera = ca.metricas_desde_estadisticas(est, [1.0, 0.0])
    assert primera["rmse_pond"] == pytest.approx((2.0 + 4.0) / 2.0)
    assert primera["f1"] == pytest.approx(2 * 2.0 / (2 * 2.0 + 1.0 + 1.0))


def test_bootstrap_diferencia_constante_da_intervalo_puntual_y_reproducible():
    # a tiene error 2 y b error 4 en todas las semanas -> dif rmse = -2.
    est_a = _est_simple(
        np.array([[[4.0], [4.0]], [[4.0], [4.0]]]),
        np.ones((2, 2, 1)),
        np.tile([2.0, 1.0, 1.0, 0.0], (2, 1)),
    )
    est_b = _est_simple(
        np.array([[[16.0], [16.0]], [[16.0], [16.0]]]),
        np.ones((2, 2, 1)),
        np.tile([2.0, 1.0, 1.0, 0.0], (2, 1)),
    )

    r1 = ca.bootstrap_diferencia(est_a, est_b, n_boot=40, seed=3)
    r2 = ca.bootstrap_diferencia(est_a, est_b, n_boot=40, seed=3)

    assert r1 == r2
    assert r1["rmse_pond"]["dif"] == pytest.approx(2.0 - 4.0)
    assert r1["rmse_pond"]["lo"] == pytest.approx(-2.0)
    assert r1["rmse_pond"]["hi"] == pytest.approx(-2.0)
    assert r1["f1"]["dif"] == pytest.approx(0.0)
    assert r1["n_semanas"] == 2
    assert r1["n_boot"] == 40


def _ventana_sintetica():
    horas = 24 * 10
    idx = pd.date_range(
        "2023-01-02 00:00", periods=horas, freq="h", tz="America/Santiago"
    )
    rng = np.random.default_rng(0)
    target = np.zeros((horas, len(config.ALL_SERIES)))
    pred = np.zeros_like(target)
    for s in range(target.shape[1]):
        base = 30.0 if s % 2 == 0 else 80.0
        target[:, s] = base + 10.0 * np.sin(np.arange(horas) / 24.0)
        target[23::24, s] = 120.0 if s % 2 == 0 else 300.0
        pred[:, s] = target[:, s] + rng.normal(0.0, 4.0, size=horas)
    pred[50, 0] = np.nan
    umbrales = np.array(
        [50.0 if config.SERIES[slug][1] == "pm25" else 150.0 for slug in config.ALL_SERIES]
    )
    ventana = SimpleNamespace(
        nombre="2023-01",
        index=idx,
        target=target,
        umbrales=umbrales,
        tramos={"train": (0, 47), "valid": (0, horas - 1)},
    )
    return ventana, target, pred


def test_estadisticas_semanas_reproducen_metricas_tramo():
    ventana, _target, pred = _ventana_sintetica()
    comunes = ca.filas_comunes([pred])
    filas = {"2023-01": comunes}

    est = ca.estadisticas_semanas(
        {"2023-01": ventana}, {"2023-01": pred}, filas=filas
    )
    agg = ca.metricas_desde_estadisticas(est)
    esperado = ha.metricas_tramo(ventana, pred, filas=comunes, tramo="valid")

    assert agg["rmse_pond"] == pytest.approx(esperado["rmse_pond"], rel=1e-12)
    assert agg["f1"] == pytest.approx(esperado["f1"], abs=1e-12)
    assert len(est["semanas"]) == 2


# --- Script de analisis: campana faltante y faltantes en verificacion ---------
def test_script_falla_si_falta_una_campana(tmp_path):
    script = _script_analisis()
    carpeta = tmp_path / "otra-20260101-0000"
    carpeta.mkdir()
    (carpeta / "campaign.json").write_text(
        json.dumps({"nombre": "otra"}), encoding="utf-8"
    )

    with pytest.raises(FileNotFoundError, match="cal-dmdc"):
        script._encontrar_campana(tmp_path, "cal-dmdc")


def test_script_falla_si_verificacion_tiene_faltantes(tmp_path):
    script = _script_analisis()
    zona = tmp_path / "zona"
    zona.mkdir()
    (zona / "verificacion.json").write_text(
        json.dumps({"faltan": ["zona/hp_corte.parquet"], "vacios": []}),
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="cal-khp-lc"):
        script._verificar_salidas(tmp_path, "cal-khp-lc")
