"""Tests de DMD/DMDc de la calibracion offline (tareas 3.1-3.3)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.train import calibracion_offline as co, dmd, dmdc, zona_frame
from sinca.train.zona_frame import Ventana

TZ = "America/Santiago"
ROOT = Path(__file__).resolve().parents[2]


def _script():
    path = ROOT / "scripts" / "calibracion_offline.py"
    spec = importlib.util.spec_from_file_location("calibracion_offline_dmd", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _base_ventana(n: int = 40) -> dict:
    index = pd.date_range("2023-04-01", periods=n, freq="h", tz=TZ)
    horas = np.arange(n, dtype=float)[:, None]
    raw = 20.0 + horas + np.arange(6, dtype=float)[None, :]
    media = raw.mean(axis=0)
    desv = raw.std(axis=0, ddof=0)
    return {
        "nombre": "2023-04",
        "index": index,
        "z": (raw - media) / desv,
        "raw": raw,
        "observado": np.ones(raw.shape, dtype=bool),
        "target": 1.5 * raw + 3.0,
        "media": media,
        "desv": desv,
        "umbrales": np.array([50.0, 150.0, 50.0, 150.0, 50.0, 150.0]),
        "tramos": {"train": (0, n - 1), "valid": (0, n - 1)},
    }


def _ortogonal(dim: int, r: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(dim, r)))
    return q


# --- 3.1 Prediccion del train desde operadores --------------------------------
def test_predecir_rango_dmd_igual_a_predict() -> None:
    kwargs = _base_ventana()
    ventana = Ventana(**kwargs)
    h, r = 2, 3
    dim = h * 6
    rng = np.random.default_rng(1)
    K = rng.normal(size=(r, r)) * 0.2
    U = _ortogonal(dim, r, seed=2)

    salida = co.predecir_rango(
        ventana, K, U, h, 1, len(ventana.index) - 1, modelo="dmd"
    )

    lo = max(1, h - 1)
    esperado = np.full((len(ventana.index) - 1, 6), np.nan)
    esperado[lo - 1 :] = dmd.predict(
        K,
        U,
        dmd.states_in(ventana.z, h, lo, len(ventana.index) - 1),
        ventana.observado[lo:],
        ventana.media,
        ventana.desv,
    )
    np.testing.assert_allclose(salida, esperado, equal_nan=True)


@pytest.mark.parametrize("con_control", [False, True])
def test_predecir_rango_dmdc_igual_a_predict(con_control: bool) -> None:
    kwargs = _base_ventana()
    n = len(kwargs["index"])
    if con_control:
        rng = np.random.default_rng(9)
        kwargs["c"] = rng.normal(
            size=(n + zona_frame.CONTROL_EXTRA_HOURS, 2)
        )
    ventana = Ventana(**kwargs)
    h, m, r = 2, 2, 3
    dim = h * 6 + m * 5
    rng = np.random.default_rng(3)
    K = rng.normal(size=(r, r)) * 0.2
    U = _ortogonal(dim, r, seed=4)
    B = rng.normal(size=(r, 2)) if con_control else None
    ventana.meteo = rng.normal(size=(n, 5))

    salida = co.predecir_rango(
        ventana,
        K,
        U,
        h,
        0,
        n - 1,
        modelo="dmd_entradas",
        B=B,
        m=m,
    )

    lo = max(0, h - 1, m - 1)
    esperado = np.full((n, 6), np.nan)
    esperado[lo:] = dmdc.predict(
        dmdc.states_in(ventana, h, lo, n - 1, m),
        ventana.observado[lo:],
        None if ventana.c is None else ventana.c[lo : n + dmdc.STEPS - 1],
        K,
        B,
        U,
        ventana.media,
        ventana.desv,
    )
    np.testing.assert_allclose(salida, esperado, equal_nan=True)


def test_resolucion_lista_dmd() -> None:
    modulo = _script()
    assert list(modulo.CAMPANAS_DMD) == [
        "dmd-sin-pesos",
        "dmd-con-pesos",
        "dmd-cal-sin-pesos",
        "dmd-cal-con-pesos",
        "dmd-meteo-sin-pesos",
        "dmd-meteo-con-pesos",
        "dmd-meteo-cal-sin-pesos",
        "dmda-meteo-sin-pesos",
        "dmda-meteo-cal-sin-pesos",
        "dmda-meteo-log",
    ]
    assert "dmd-base-sin-pesos" not in modulo.CAMPANAS


def test_leer_operadores_y_modelo_desconocido() -> None:
    datos = {
        "2023-04_K": np.eye(2),
        "2023-04_U": np.eye(2),
        "2023-04_B": np.ones((2, 1)),
        "2023-05_K": np.eye(2),
        "2023-05_U": np.eye(2),
    }
    K, U, B = co.leer_operadores(datos, "2023-04")
    assert K.shape == (2, 2) and U.shape == (2, 2) and B.shape == (2, 1)
    assert co.leer_operadores(datos, "2023-05")[2] is None
    with pytest.raises(ValueError):
        co.leer_operadores(datos, "2023-06")
    with pytest.raises(ValueError):
        co.predecir_rango(
            Ventana(**_base_ventana()), np.eye(1), np.ones((6, 1)), 1, 0, 1,
            modelo="otro",
        )
