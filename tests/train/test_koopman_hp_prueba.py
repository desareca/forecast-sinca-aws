"""Prueba corta de `koopman_hp` (design 12 y 13): chequeos, cota y flujo."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from sinca.train import zona_frame

TZ = "America/Santiago"
UMBRAL6 = np.array([50.0, 150.0, 50.0, 150.0, 50.0, 150.0])


# --- Chequeos (design 13) ------------------------------------------------------
def _caso(**cambios) -> dict:
    caso = {
        "aumentado": False,
        "decoder": "mlp",
        "tiempos": {},
        "cota": {"busqueda": 1.0, "reajuste": 1.0},
        "verificacion": {
            "busqueda": {"faltan": [], "vacios": []},
            "reajuste": {"faltan": [], "vacios": []},
        },
        "redes": 4,
        "lambda_max": 0.99,
        "cond_P": {"busqueda": {1: 10.0}, "reajuste": {1: 10.0}},
        "r": 0.99,
        "red_reproduce": 1e-6,
        "v_fija": None,
        "semilla0": 1e-6,
    }
    caso.update(cambios)
    return caso


def _chequeo(doc: dict, nombre: str) -> dict:
    from sinca.train import koopman_hp

    return next(c for c in koopman_hp.chequear_prueba_hp(doc) if c["nombre"] == nombre)


def test_chequear_salidas_faltante_y_vacio():
    caso = _caso()
    caso["verificacion"]["busqueda"]["faltan"] = ["zona/hp_error.parquet"]
    chequeo = _chequeo({"casos": {"mlp": caso}}, "salidas")
    assert chequeo["parada"] is True
    assert chequeo["valor"]["faltan"] == {
        "mlp:busqueda": ["zona/hp_error.parquet"]
    }

    caso = _caso()
    caso["verificacion"]["reajuste"]["vacios"] = ["zona/hp_curvas.json"]
    chequeo = _chequeo({"casos": {"mlp": caso}}, "salidas")
    assert chequeo["parada"] is True
    assert chequeo["valor"]["vacios"] == {"mlp:reajuste": ["zona/hp_curvas.json"]}

    chequeo = _chequeo({"casos": {"mlp": _caso()}}, "salidas")
    assert chequeo["parada"] is False


def test_chequear_nan():
    assert _chequeo({"casos": {"mlp": _caso()}}, "nan")["parada"] is False
    caso = _caso(tiempos={"pre": float("inf"), "ent": 1.0})
    chequeo = _chequeo({"casos": {"mlp": caso}}, "nan")
    assert chequeo["parada"] is True
    assert chequeo["valor"] >= 1


def test_chequear_lambda_en_el_borde():
    assert _chequeo({"casos": {"mlp": _caso(lambda_max=1.0)}}, "lambda")["parada"] is True
    assert (
        _chequeo({"casos": {"mlp": _caso(lambda_max=0.999)}}, "lambda")["parada"]
        is False
    )
    assert (
        _chequeo({"casos": {"mlp": _caso(lambda_max=float("nan"))}}, "lambda")[
            "parada"
        ]
        is True
    )


def test_chequear_cond_p_en_el_borde():
    def con(valor):
        return {"casos": {"mlp": _caso(cond_P={"busqueda": {1: valor}, "reajuste": {}})}}

    assert _chequeo(con(1e8), "cond_P")["parada"] is False
    assert _chequeo(con(1.0000001e8), "cond_P")["parada"] is True
    assert _chequeo(con(float("nan")), "cond_P")["parada"] is True
    assert _chequeo(con(5e7), "cond_P")["parada"] is False


def test_chequear_red_reproduce_en_el_borde():
    assert (
        _chequeo({"casos": {"mlp": _caso(red_reproduce=1e-5)}}, "red_reproduce")[
            "parada"
        ]
        is False
    )
    assert (
        _chequeo({"casos": {"mlp": _caso(red_reproduce=1.1e-5)}}, "red_reproduce")[
            "parada"
        ]
        is True
    )


def test_chequear_v_fija_solo_con_aumentado():
    assert (
        _chequeo({"casos": {"mlp": _caso(v_fija=None)}}, "v_fija")["parada"] is False
    )
    assert (
        _chequeo({"casos": {"mlp_aug": _caso(v_fija=1e-6)}}, "v_fija")["parada"]
        is False
    )
    assert (
        _chequeo({"casos": {"mlp_aug": _caso(v_fija=1.1e-6)}}, "v_fija")["parada"]
        is True
    )


def test_chequear_cotas_en_el_borde():
    caso = _caso(cota={"busqueda": 10.0, "reajuste": 9.9})
    assert _chequeo({"casos": {"mlp": caso}}, "cota_busqueda")["parada"] is False
    assert _chequeo({"casos": {"mlp": caso}}, "cota_reajuste")["parada"] is False
    caso = _caso(cota={"busqueda": 10.2, "reajuste": 9.9})
    assert _chequeo({"casos": {"mlp": caso}}, "cota_busqueda")["parada"] is True
    caso = _caso(cota={"busqueda": 9.9, "reajuste": 10.2})
    assert _chequeo({"casos": {"mlp": caso}}, "cota_reajuste")["parada"] is True


def test_chequear_informativos():
    chequeo = _chequeo({"casos": {"mlp": _caso(r=0.77)}}, "r")
    assert chequeo["parada"] is False
    assert chequeo["valor"] == pytest.approx(0.77)
    chequeo = _chequeo({"casos": {"mlp": _caso(semilla0=3e-3)}}, "semilla0")
    assert chequeo["parada"] is False
    assert chequeo["valor"] == pytest.approx(3e-3)


def test_cota_horas_hp_con_tiempos_conocidos():
    from sinca.train import koopman_hp

    tiempos = {"pre": 2.0, "ent": 3.0, "corte": 10.0, "v": 5.0}
    busqueda = (13 * 2.0 + 78 * (60 * 3.0 + 4 * 10.0) + 13 * 5.0) / 3600
    reajuste = (111 * (2.0 + 60 * 3.0 + 10.0) + 9 * 10.0 + 37 * 5.0) / 3600
    assert koopman_hp.cota_horas_hp(tiempos, "busqueda") == pytest.approx(busqueda)
    assert koopman_hp.cota_horas_hp(tiempos, "reajuste") == pytest.approx(reajuste)
    tres_tres = (39 * 2.0 + 117 * (60 * 3.0 + 4 * 10.0) + 39 * 5.0) / 3600
    assert koopman_hp.cota_horas_hp(
        tiempos, "busqueda", n_combos=3, n_semillas=3
    ) == pytest.approx(tres_tres)
    assert koopman_hp.cota_horas_hp(
        tiempos, "busqueda", n_combos=3, n_semillas=3
    ) == pytest.approx((39 * 2.0 + 117 * (180.0 + 40.0) + 39 * 5.0) / 3600)
    assert koopman_hp.cota_horas_hp(
        tiempos, "busqueda", epocas=60, n_cortes=4
    ) == pytest.approx(koopman_hp.cota_horas_hp(tiempos, "busqueda"))


def test_cota_horas_hp_calibracion_suma_bloques_al_corte():
    from sinca.train import koopman_hp

    tiempos = {"pre": 2.0, "ent": 3.0, "corte": 10.0, "v": 5.0, "bloques": 4.0}
    sin = koopman_hp.cota_horas_hp(tiempos, "busqueda")
    assert sin == pytest.approx(koopman_hp.cota_horas_hp(tiempos, "busqueda", calibracion=False))
    busqueda = (13 * 2.0 + 78 * (60 * 3.0 + 4 * (10.0 + 4.0)) + 13 * 5.0) / 3600
    reajuste = (111 * (2.0 + 60 * 3.0 + 10.0 + 4.0) + 9 * (10.0 + 4.0) + 37 * 5.0) / 3600
    assert koopman_hp.cota_horas_hp(
        tiempos, "busqueda", calibracion=True
    ) == pytest.approx(busqueda)
    assert koopman_hp.cota_horas_hp(
        tiempos, "reajuste", calibracion=True
    ) == pytest.approx(reajuste)


def test_cota_horas_hp_epocas_y_cortes():
    from sinca.train import koopman_hp

    tiempos = {"pre": 2.0, "ent": 3.0, "corte": 10.0, "v": 0.0}
    esperado = (13 * 3 * 2.0 + 78 * (30 * 3.0 + 4 * 10.0)) / 3600
    assert koopman_hp.cota_horas_hp(
        tiempos, "busqueda", n_combos=2, n_semillas=3, epocas=30, n_cortes=4
    ) == pytest.approx(esperado)


def test_cota_horas_hp_ventanas_y_w_lin_base():
    """Relanzamiento (design 10): ventanas = 37 y 4 mediciones de w_lin_base."""
    from sinca.train import koopman_hp

    tiempos = {"pre": 2.0, "ent": 3.0, "corte": 10.0, "v": 5.0}
    base = (13 * 2.0 + 78 * (60 * 3.0 + 4 * 10.0) + 13 * 5.0) / 3600
    assert koopman_hp.cota_horas_hp(tiempos, "busqueda") == pytest.approx(base)
    esperado = (
        37 * 3 * 2.0
        + 37 * 2 * 3 * (30 * 3.0 + 3 * 10.0)
        + 37 * 3 * 5.0
        + 4 * 3.0
    ) / 3600
    assert koopman_hp.cota_horas_hp(
        tiempos,
        "busqueda",
        n_combos=2,
        n_semillas=3,
        epocas=30,
        n_cortes=3,
        n_ventanas=37,
        n_w_lin_base=4,
    ) == pytest.approx(esperado)
    assert koopman_hp.cota_horas_hp(
        tiempos,
        "fija",
        n_combos=2,
        n_semillas=3,
        epocas=30,
        n_cortes=3,
        n_ventanas=37,
        n_w_lin_base=4,
    ) == pytest.approx(esperado)


# --- Flujo sintetico (design 12) ------------------------------------------------
def _ventana_hp(nombre: str, tramos: dict, n: int = 200) -> object:
    """Ventana sintetica `[MP 6 ; meteo 5]` con los tramos pedidos."""
    index = pd.date_range(pd.Timestamp("2025-01-01", tz=TZ), periods=n, freq="h")
    horas = np.arange(n, dtype=float)
    rng = np.random.default_rng(0)
    raw = np.column_stack(
        [10.0 + 3.0 * np.sin(2 * np.pi * horas / 24.0 + i) + i for i in range(6)]
    )
    raw = raw + 0.1 * rng.standard_normal(raw.shape)
    media = raw[:141].mean(axis=0)
    desv = raw[:141].std(axis=0)
    z = (raw - media) / desv
    met_raw = np.column_stack(
        [5.0 + 2.0 * np.cos(2 * np.pi * horas / 24.0 + j) for j in range(5)]
    )
    meteo = (met_raw - met_raw[:141].mean(axis=0)) / met_raw[:141].std(axis=0)
    return zona_frame.Ventana(
        nombre=nombre,
        index=index,
        z=z,
        raw=raw,
        observado=np.ones((n, 6), dtype=bool),
        target=0.9 * raw + 1.0,
        media=media,
        desv=desv,
        umbrales=UMBRAL6,
        tramos=tramos,
        meteo=meteo,
        meteo_observado=np.ones(meteo.shape, dtype=bool),
        c=None,
    )


def test_model_prueba_sintetico(monkeypatch):
    pytest.importorskip("torch")
    from sinca.train import koopman_hp

    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    koopman_hp.limpiar_cache_v()
    koopman_hp.limpiar_cache_pre()
    w1 = _ventana_hp("w1", {"train": (0, 140), "valid": (141, 199)})
    w2 = _ventana_hp("w2", {"train": (0, 140), "valid": (141, 199)})
    test = _ventana_hp(
        "test",
        {"train": (0, 140), "test": (141, 199), "ref": (141, 150)},
    )
    parciales: list[dict] = []

    doc = koopman_hp._model_prueba_hp(
        [w1, w2],
        test,
        {"h": 12, "m": 2, "seed": 0},
        escritor=lambda d: parciales.append(json.loads(json.dumps(d))),
        epocas=2,
        d=72,
        cortes=(1, 2),
        semillas=2,
    )

    assert set(doc["casos"]) == {"mlp", "mlp_aug", "lineal", "lineal_aug"}
    nombres = {chequeo["nombre"] for chequeo in doc["chequeos"]}
    assert {
        "salidas",
        "nan",
        "lambda",
        "cond_P",
        "red_reproduce",
        "v_fija",
        "cota_busqueda",
        "cota_reajuste",
    } <= nombres
    for nombre, caso in doc["casos"].items():
        assert np.isfinite(caso["w_lin_base"])
        assert set(caso["tiempos"]) == {"pre", "pre_epoca", "ent", "corte", "v"}
        for clave, valor in caso["tiempos"].items():
            assert np.isfinite(valor) and valor >= 0, (nombre, clave)
        assert caso["curva_pre"]
        assert caso["verificacion"]["busqueda"] == {"faltan": [], "vacios": []}
        assert caso["verificacion"]["reajuste"] == {"faltan": [], "vacios": []}
        assert caso["redes"] == 6  # 1 valid x 2 semillas + 2 cortes x 2 semillas
        assert caso["red_reproduce"] is not None and caso["red_reproduce"] <= 1e-5
        if caso["aumentado"]:
            assert caso["v_fija"] is not None and caso["v_fija"] <= 1e-6
        else:
            assert caso["v_fija"] is None
        assert caso["semilla0"] is not None and caso["semilla0"] <= 1e-4
        assert caso["lambda_max"] < 1.0
        assert np.isfinite(caso["cota"]["busqueda"])
        assert np.isfinite(caso["cota"]["reajuste"])
        assert caso["cond_P"]["busqueda"] and caso["cond_P"]["reajuste"]
    assert all(chequeo["parada"] is False for chequeo in doc["chequeos"])

    # El documento se reescribe por etapas y siempre es JSON legible.
    assert len(parciales) >= 5
    for parcial in parciales:
        json.dumps(parcial)
    assert parciales[0]["casos"] == {}
    assert set(parciales[-1]["casos"]) == set(doc["casos"])
