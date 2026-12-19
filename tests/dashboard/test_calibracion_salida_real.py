"""Cierre de `calibracion-salida`: campanas importadas y `calibracion.json` (D65)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data" / "training"
COMPARACION = RAIZ / "data" / "comparacion"
SERIES = (
    "pm25-plc2",
    "pm10-plc2",
    "pm25-nie",
    "pm10-nie",
    "pm25-enc",
    "pm10-enc",
)

G1 = {
    "cal-dmdc": "cal-dmdc-20261217-2223",
    "cal-ae-b0": "cal-ae-b0-20261217-2222",
    "cal-khp-lc": "cal-khp-lc-20261217-2219",
    "cal-khp-rid-c": "cal-khp-rid-c-20261217-2220",
}
G2 = {
    "calep-ae-b0": "calep-ae-b0-20261218-1504",
    "calep-ae-b0-ctl": "calep-ae-b0-ctl-20261218-1505",
    "calep-khp-lc": "calep-khp-lc-20261218-1501",
    "calep-khp-lc-ctl": "calep-khp-lc-ctl-20261218-1502",
    "calep-khp-rid-c": "calep-khp-rid-c-20261218-1458",
    "calep-khp-rid-c-ctl": "calep-khp-rid-c-ctl-20261218-1459",
}
TODAS = {**G1, **G2}
CONTROLES = tuple(nombre for nombre in G2 if nombre.endswith("-ctl"))
KOOPMAN = (
    "cal-khp-lc",
    "cal-khp-rid-c",
    "calep-khp-lc",
    "calep-khp-lc-ctl",
    "calep-khp-rid-c",
    "calep-khp-rid-c-ctl",
)
FILAS = {
    "cal-dmdc": 222,
    "cal-ae-b0": 666,
    "cal-khp-lc": 234,
    "cal-khp-rid-c": 234,
    "calep-ae-b0": 666,
    "calep-ae-b0-ctl": 666,
    "calep-khp-lc": 234,
    "calep-khp-lc-ctl": 234,
    "calep-khp-rid-c": 234,
    "calep-khp-rid-c-ctl": 234,
}
HAY = all(
    (DATA / carpeta / "zona" / "calibracion.json").is_file()
    for carpeta in TODAS.values()
)
real = pytest.mark.real
skip = pytest.mark.skipif(not HAY, reason="sin las campanas cal/calep en data/")


def _zona(nombre: str) -> Path:
    return DATA / TODAS[nombre] / "zona"


def _json(nombre: str, archivo: str):
    return json.loads((_zona(nombre) / archivo).read_text(encoding="utf-8"))


@real
@skip
@pytest.mark.parametrize("nombre", sorted(TODAS))
def test_calibracion_json_por_campana(nombre):
    """`calibracion.json` trae `a`, `b` (y `c`, `epoca` en G2) finitos por serie."""
    params = _json(nombre, "params.json")["params"]["calibracion"]
    doc = _json(nombre, "calibracion.json")
    grupo2 = nombre in G2

    assert params["modo"] == ("epoca" if grupo2 else "final")
    assert params["control"] is nombre.endswith("-ctl")
    assert doc["modo"] == params["modo"]
    assert doc["alpha"] == pytest.approx(0.02)
    assert doc["control"] is params["control"]
    filas = doc["filas"]
    assert len(filas) == FILAS[nombre]
    for fila in filas:
        assert fila["serie"] in SERIES
        assert fila["ventana"]
        assert fila["n"] > 0
        assert np.isfinite(fila["a"]) and np.isfinite(fila["b"])
        if grupo2:
            assert np.isfinite(fila["c"])
            assert isinstance(fila["epoca"], int) and fila["epoca"] >= 1


@real
@skip
@pytest.mark.parametrize("nombre", sorted(TODAS))
def test_ventanas_semillas_y_combo(nombre):
    """Ventanas, semillas y combo/corte de cada campana en `filas`."""
    filas = _json(nombre, "calibracion.json")["filas"]
    ventanas = {fila["ventana"] for fila in filas}
    series = {fila["serie"] for fila in filas}

    assert series == set(SERIES)
    if nombre == "cal-dmdc":
        assert len(ventanas) == 37
        assert all("semilla" not in fila for fila in filas)
    elif nombre in ("cal-ae-b0", "calep-ae-b0", "calep-ae-b0-ctl"):
        assert len(ventanas) == 37
        assert {fila["semilla"] for fila in filas} == {0, 1, 2}
    else:
        assert len(ventanas) == 13
        assert {fila["semilla"] for fila in filas} == {0, 1, 2}
        assert len({(fila["combo"], fila["corte"]) for fila in filas}) == 1


@real
@skip
@pytest.mark.parametrize("nombre", CONTROLES)
def test_controles_grupo2_en_identidad(nombre):
    """Los controles del Grupo 2 quedan con `a = 0`, `b = 1`, `c = 0`."""
    doc = _json(nombre, "calibracion.json")

    assert doc["control"] is True
    assert doc["filas"]
    for fila in doc["filas"]:
        assert fila["a"] == 0.0
        assert fila["b"] == 1.0
        assert fila["c"] == 0.0


@real
@skip
@pytest.mark.parametrize("nombre", sorted(TODAS))
def test_bloques_apartados_registrados(nombre):
    """`bloques` trae 37 ventanas (AE) o 13 (Koopman) con % perdido y días."""
    doc = _json(nombre, "calibracion.json")
    bloques = doc.get("bloques")

    if nombre == "cal-dmdc":
        assert not bloques
        return

    assert isinstance(bloques, dict)
    esperadas = 37 if nombre in (
        "cal-ae-b0",
        "calep-ae-b0",
        "calep-ae-b0-ctl",
    ) else 13
    assert len(bloques) == esperadas
    for registro in bloques.values():
        assert registro["pares_train"] > 0
        pct = registro["pares_perdidos_pct"]
        assert np.isfinite(pct) and 0 < pct <= 25
        calculado = 100.0 * registro["pares_perdidos"] / registro["pares_train"]
        assert pct == pytest.approx(calculado, abs=1e-9)
        filas = registro["filas_calibracion"]
        dias = registro["dias_episodio"]
        assert set(filas) == set(SERIES) and set(dias) == set(SERIES)
        assert all(valor > 0 for valor in filas.values())
        assert all(valor >= 0 for valor in dias.values())


@real
@skip
@pytest.mark.parametrize("nombre", KOOPMAN)
def test_verificacion_sin_faltantes(nombre):
    """`verificacion.json` de Koopman sin faltantes ni vacios."""
    doc = _json(nombre, "verificacion.json")

    assert doc == {"faltan": [], "vacios": []}


@real
@skip
@pytest.mark.parametrize("nombre", sorted(TODAS))
def test_salida_calibrada_y_alternativa(nombre):
    """Cada campana entrega la salida calibrada y la sin calibrar de la misma red."""
    if nombre in KOOPMAN:
        path = _zona(nombre) / "hp_predicciones.parquet"
        df = pd.read_parquet(
            path,
            columns=["variante", "semilla", "tramo", *SERIES],
        )
        df = df[(df["semilla"] == -1) & (df["tramo"] == "test")]
        cal = df[df["variante"] == "aprendida"]
        alt = df[df["variante"] == "sin_calibrar"]
        assert not cal.empty and len(cal) == len(alt)
        x = cal[list(SERIES)].to_numpy(dtype=float)
        y = alt[list(SERIES)].to_numpy(dtype=float)
        assert np.isfinite(x).any() and np.isfinite(y).any()
        assert np.array_equal(np.isfinite(x), np.isfinite(y))
        ok = np.isfinite(x)
        dif = float(np.max(np.abs(x[ok] - y[ok])))
        if nombre.endswith("-ctl"):
            assert dif == 0.0
        else:
            assert dif > 1e-6
        return

    for slug in SERIES:
        base = DATA / TODAS[nombre] / slug
        cal = pd.read_parquet(base / "predictions.parquet")
        alt = pd.read_parquet(base / "predictions_bc.parquet")
        assert len(cal) == len(alt)
        cal = cal[cal["tramo"] == "test"]
        alt = alt[alt["tramo"] == "test"]
        x = cal["y_pred"].to_numpy(dtype=float)
        y = alt["y_pred"].to_numpy(dtype=float)
        ok = np.isfinite(x) & np.isfinite(y)
        assert ok.any()
        if nombre.endswith("-ctl"):
            assert np.max(np.abs(x[ok] - y[ok])) == 0.0
        else:
            assert np.max(np.abs(x[ok] - y[ok])) > 1e-6


@real
@skip
@pytest.mark.parametrize("nombre", sorted(G2))
def test_configs_grupo2_con_trio_y_epoca(nombre):
    """`configs.json` del Grupo 2 trae `a`, `b`, `c`, `n` y `epoca`."""
    doc = _json(nombre, "configs.json")
    fila = doc["configs"][0]
    a = np.asarray(fila["a"], dtype=float)
    b = np.asarray(fila["b"], dtype=float)
    c = np.asarray(fila["c"], dtype=float)

    assert a.shape == b.shape == c.shape == (6,)
    assert np.isfinite(a).all() and np.isfinite(b).all() and np.isfinite(c).all()
    assert len(fila["n"]) == 6 and all(valor > 0 for valor in fila["n"])
    assert isinstance(fila["epoca"], int) and fila["epoca"] >= 1
    if nombre in CONTROLES:
        assert np.all(a == 0.0) and np.all(b == 1.0) and np.all(c == 0.0)
    else:
        assert (a <= 1e-9).all()
        assert (b >= 1.0 - 1e-9).all() and (b <= 2.0 + 1e-9).all()
        assert (c >= -1e-9).all()


@real
@skip
def test_analisis_g1_y_g2_escritos():
    """Los dos analisis existen y citan las campanas de su grupo."""
    g1 = (COMPARACION / "calibracion-salida-g1.md").read_text(encoding="utf-8")
    g2 = (COMPARACION / "calibracion-salida-g2.md").read_text(encoding="utf-8")

    assert "# calibracion-salida: Grupo 1" in g1
    assert "Regla D65" in g1 and "(a1)" in g1 and "(b)" in g1
    assert all(nombre in g1 for nombre in (*G1, "dmda-meteo-cal-sin-pesos"))
    assert "# calibracion-salida: Grupo 2" in g2
    assert "Regla D65 contra el control" in g2
    assert all(nombre in g2 for nombre in G2)
