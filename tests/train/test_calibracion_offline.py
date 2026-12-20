"""Tests del nucleo de calibracion offline (D67, tareas 1.1, 1.3, 1.4)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.train import calibracion, calibracion_offline as co, config, gec
from sinca.train.zona_frame import Ventana

TZ = "America/Santiago"


def _ventana(index=None, n: int = 24) -> Ventana:
    if index is None:
        index = pd.date_range("2023-04-01", periods=n, freq="h", tz=TZ)
    n = len(index)
    horas = np.arange(n, dtype=float)[:, None]
    raw = 20.0 + horas + np.arange(6, dtype=float)[None, :]
    target = 1.5 * raw + 3.0
    media = raw.mean(axis=0)
    desv = raw.std(axis=0, ddof=0)
    z = (raw - media) / desv
    return Ventana(
        nombre="2023-04",
        index=pd.DatetimeIndex(index),
        z=z,
        raw=raw,
        observado=np.ones(raw.shape, dtype=bool),
        target=target,
        media=media,
        desv=desv,
        umbrales=np.array([50.0, 150.0, 50.0, 150.0, 50.0, 150.0]),
        tramos={"train": (0, n - 1), "valid": (0, n - 1)},
    )


# --- 1.1 Ajuste y aplicacion --------------------------------------------------
def test_identidad_v0_y_v241() -> None:
    yhat = np.array([0.0, 2.5, 10.0, 100.0])
    assert co.aplicar_v0(yhat, 0.0, 1.0).tolist() == yhat.tolist()
    x_t = np.array([0.0, 60.0, 200.0, 200.0])
    umbral = 50.0
    mask = np.array([True, False, True, True])
    salida = co.aplicar_v241(yhat, x_t, umbral, mask, 0.0, 1.0, 0.0)
    assert salida.tolist() == yhat.tolist()


def test_recorte_a_cero_v241() -> None:
    yhat = np.array([1.0, 10.0, 20.0])
    x_t = np.zeros(3)
    mask = np.ones(3, dtype=bool)
    salida = co.aplicar_v241(yhat, x_t, 50.0, mask, -5.0, 1.0, 0.0)
    sin_recorte = calibracion.aplicar_v241(yhat, x_t, 50.0, mask, -5.0, 1.0, 0.0)
    assert sin_recorte[0] < 0.0
    assert salida.tolist() == [0.0, 5.0, 15.0]


def test_filas_nan_fuera_del_ajuste() -> None:
    y = np.array([12.0, np.nan, 32.0, 42.0])
    yhat = np.array([10.0, 20.0, 30.0, np.inf])
    a, b, n = co.ajustar_v0(y, yhat, 50.0)
    assert n == 2
    assert (a, b) == pytest.approx((2.0, 1.0))
    assert (a, b) == pytest.approx(
        calibracion.ajustar(np.array([12.0, 32.0]), np.array([10.0, 30.0]), 50.0)
    )

    x_t = np.array([100.0, np.inf, 60.0, 60.0])
    mask = np.ones(4, dtype=bool)
    a2, b2, c2, n2 = co.ajustar_v241(y, yhat, x_t, 50.0, mask)
    assert n2 == 2
    limpio = co.ajustar_v241(
        np.array([12.0, 32.0]),
        np.array([10.0, 30.0]),
        np.array([100.0, 60.0]),
        50.0,
        np.ones(2, dtype=bool),
    )
    assert (a2, b2, c2) == pytest.approx(limpio[:3])


def test_v241_sin_gec_da_identidad() -> None:
    y = np.array([10.0, 20.0, 30.0])
    yhat = np.array([8.0, 15.0, 25.0])
    x_t = np.array([60.0, 70.0, 80.0])
    a, b, c, n = co.ajustar_v241(
        y, yhat, x_t, 50.0, np.zeros(3, dtype=bool)
    )
    assert (a, b, c) == (0.0, 1.0, 0.0)
    assert n == 3


def test_mismos_valores_que_calibracion_a_mano() -> None:
    rng = np.random.default_rng(4)
    n = 80
    yhat = np.linspace(5.0, 120.0, n)
    y = 2.0 + 0.9 * yhat + rng.normal(0.0, 2.0, size=n)
    umbral = np.array([50.0, 150.0] * 3, dtype=float)
    x_t = 40.0 + 30.0 * rng.random((n, 6))
    mask = gec.zone_mask(pd.date_range("2023-07-01", periods=n, freq="h", tz=TZ))

    for s in range(6):
        a, b, cont = co.ajustar_v0(y, yhat, umbral[s])
        assert cont == n
        assert (a, b) == calibracion.ajustar(y, yhat, umbral[s])
        assert np.array_equal(
            co.aplicar_v0(yhat, a, b),
            np.maximum(0.0, calibracion.aplicar(yhat, a, b)),
        )

        a2, b2, c2, cont2 = co.ajustar_v241(
            y, yhat, x_t[:, s], umbral[s], mask
        )
        assert cont2 == n
        assert (a2, b2, c2) == calibracion.ajustar_v241(
            y, yhat, x_t[:, s], umbral[s], mask
        )
        esperado = np.maximum(
            0.0,
            calibracion.aplicar_v241(
                yhat, x_t[:, s], umbral[s], mask, a2, b2, c2
            ),
        )
        assert np.array_equal(
            co.aplicar_v241(yhat, x_t[:, s], umbral[s], mask, a2, b2, c2),
            esperado,
        )


# --- 1.3 Lectura de bloques ----------------------------------------------------
def _hp_frame(ventana: Ventana, combo=None, semilla=-1, corte=30, tramo="bloques",
              variante="aprendida", sufijo=0.0):
    stamps = ventana.index[[5, 7, 10]]
    datos = {
        "variante": [variante] * 3,
        "corte": [corte] * 3,
        "combo": [combo] * 3,
        "semilla": [semilla] * 3,
        "tramo": [tramo] * 3,
        "ventana": [ventana.nombre] * 3,
        "timestamp": stamps,
    }
    for s, slug in enumerate(config.ALL_SERIES):
        valores = ventana.target[[5, 7, 10], s] * 0.5 + sufijo + s
        datos[slug] = valores
    # La fila central (ts[7]) es NaN en todas las series.
    for slug in config.ALL_SERIES:
        datos[slug][1] = np.nan
    return pd.DataFrame(datos)


def test_leer_bloques_ae_alinea_y_descarta_nan(tmp_path: Path) -> None:
    ventana = _ventana()
    ruta = tmp_path / "hp_predicciones.parquet"
    base = _hp_frame(ventana)
    ruido = pd.concat(
        [
            base,
            _hp_frame(ventana, semilla=0),
            _hp_frame(ventana, corte=20),
            _hp_frame(ventana, tramo="valid"),
            _hp_frame(ventana, variante="otra"),
        ],
        ignore_index=True,
    )
    ruido.to_parquet(ruta, index=False)

    datos = co.leer_bloques(ruta, ventana, 30, combo=None)

    assert list(datos.timestamps) == list(ventana.index[[5, 10]])
    assert datos.y.shape == (2, 6)
    assert datos.yhat.shape == (2, 6)
    assert datos.y == pytest.approx(ventana.target[[5, 10]])
    assert datos.yhat == pytest.approx(
        base[list(config.ALL_SERIES)].to_numpy()[[0, 2]]
    )
    assert datos.x_t == pytest.approx(
        calibracion.media_movil_24h(ventana.raw)[[5, 10]]
    )
    assert datos.mask_gec.tolist() == gec.zone_mask(ventana.index[[5, 10]]).tolist()
    assert datos.umbrales.tolist() == ventana.umbrales.tolist()


def test_leer_bloques_koopman_por_combo(tmp_path: Path) -> None:
    ventana = _ventana()
    ruta = tmp_path / "hp_predicciones.parquet"
    x1 = _hp_frame(ventana, combo="x1_sigmoide", sufijo=0.0)
    x5 = _hp_frame(ventana, combo="x5_sigmoide", sufijo=100.0)
    pd.concat([x1, x5], ignore_index=True).to_parquet(ruta, index=False)

    datos_x1 = co.leer_bloques(ruta, ventana, 30, combo="x1_sigmoide")
    datos_x5 = co.leer_bloques(ruta, ventana, 30, combo="x5_sigmoide")

    assert list(datos_x1.timestamps) == list(ventana.index[[5, 10]])
    assert list(datos_x5.timestamps) == list(ventana.index[[5, 10]])
    assert datos_x1.yhat == pytest.approx(
        x1[list(config.ALL_SERIES)].to_numpy()[[0, 2]]
    )
    assert datos_x5.yhat == pytest.approx(
        x5[list(config.ALL_SERIES)].to_numpy()[[0, 2]]
    )
    assert datos_x5.yhat - datos_x1.yhat == pytest.approx(100.0)


# --- 1.4 Escritura de alternas y JSON -----------------------------------------
def _carpeta_base(tmp_path: Path, ventana: Ventana, con_x5: bool = False) -> Path:
    carpeta = tmp_path / "campana"
    for s, slug in enumerate(config.ALL_SERIES):
        run = carpeta / slug
        run.mkdir(parents=True)
        filas = []
        for i, pos in enumerate((0, 2, 4, 6)):
            filas.append(
                {
                    "ventana": ventana.nombre,
                    "tramo": "valid",
                    "timestamp": ventana.index[pos],
                    "y_true": float(ventana.target[pos, s]),
                    "y_pred": 10.0 + i + s,
                }
            )
        base = pd.DataFrame(filas)
        base.to_parquet(run / "predictions.parquet", index=False)
        if con_x5:
            alterna = base.copy()
            alterna["y_pred"] = alterna["y_pred"] + 5.0
            alterna.to_parquet(run / "predictions_x5.parquet", index=False)
    return carpeta


def _filas_identidad(ventana: Ventana, *, combo=None, c: bool = False) -> list[dict]:
    filas = []
    for slug in config.ALL_SERIES:
        if c:
            filas.append(
                co.fila_parametros(
                    ventana.nombre, slug, 0.0, 1.0, 12, c=0.0, combo=combo
                )
            )
        else:
            filas.append(
                co.fila_parametros(ventana.nombre, slug, 0.0, 1.0, 12, combo=combo)
            )
    return filas


def test_guardar_campana_identidad_y_json(tmp_path: Path) -> None:
    ventana = _ventana()
    carpeta = _carpeta_base(tmp_path, ventana)
    contextos = {ventana.nombre: co.contexto_ventana(ventana)}
    filas_v0 = _filas_identidad(ventana)
    filas_v241 = _filas_identidad(ventana, c=True)

    co.guardar_campana(
        carpeta, filas_v0, filas_v241, contextos, ajuste="bloques"
    )

    for slug in config.ALL_SERIES:
        base = pd.read_parquet(carpeta / slug / "predictions.parquet")
        v0 = pd.read_parquet(carpeta / slug / "predictions_v0.parquet")
        v241 = pd.read_parquet(carpeta / slug / "predictions_v241.parquet")
        assert list(v0.columns) == list(co.COLUMNAS_SALIDA)
        assert list(v241.columns) == list(co.COLUMNAS_SALIDA)
        pd.testing.assert_frame_equal(v0, base[list(co.COLUMNAS_SALIDA)])
        pd.testing.assert_frame_equal(v241, base[list(co.COLUMNAS_SALIDA)])
        assert not (carpeta / slug / "predictions_x5_v0.parquet").exists()

    doc_v0 = json.loads((carpeta / "zona" / "calibracion_v0.json").read_text())
    doc_v241 = json.loads((carpeta / "zona" / "calibracion_v241.json").read_text())
    assert doc_v0["modo"] == "v0"
    assert doc_v0["alpha"] == pytest.approx(calibracion.ALPHA)
    assert doc_v0["ajuste"] == "bloques"
    assert doc_v241["modo"] == "v241"
    assert doc_v241["ajuste"] == "bloques"
    assert len(doc_v0["filas"]) == len(config.ALL_SERIES)
    assert len(doc_v241["filas"]) == len(config.ALL_SERIES)
    assert all("combo" not in fila for fila in doc_v0["filas"])
    assert all("c" not in fila for fila in doc_v0["filas"])
    assert all(fila["c"] == 0.0 for fila in doc_v241["filas"])
    assert {fila["serie"] for fila in doc_v0["filas"]} == set(config.ALL_SERIES)


def test_guardar_campana_koopman_x5_y_combo(tmp_path: Path) -> None:
    ventana = _ventana()
    carpeta = _carpeta_base(tmp_path, ventana, con_x5=True)
    contextos = {ventana.nombre: co.contexto_ventana(ventana)}
    filas_v0 = _filas_identidad(ventana, combo="x1_sigmoide")
    filas_v241 = _filas_identidad(ventana, combo="x1_sigmoide", c=True)
    filas_x5_v0 = _filas_identidad(ventana, combo="x5_sigmoide")
    filas_x5_v241 = _filas_identidad(ventana, combo="x5_sigmoide", c=True)

    co.guardar_campana(
        carpeta,
        filas_v0,
        filas_v241,
        contextos,
        filas_x5_v0=filas_x5_v0,
        filas_x5_v241=filas_x5_v241,
        ajuste="bloques",
    )

    for slug in config.ALL_SERIES:
        base = pd.read_parquet(carpeta / slug / "predictions.parquet")
        base_x5 = pd.read_parquet(carpeta / slug / "predictions_x5.parquet")
        x5_v0 = pd.read_parquet(carpeta / slug / "predictions_x5_v0.parquet")
        x5_v241 = pd.read_parquet(carpeta / slug / "predictions_x5_v241.parquet")
        pd.testing.assert_frame_equal(x5_v0, base_x5[list(co.COLUMNAS_SALIDA)])
        pd.testing.assert_frame_equal(x5_v241, base_x5[list(co.COLUMNAS_SALIDA)])
        assert set(base["y_pred"]) == set(
            pd.read_parquet(carpeta / slug / "predictions_v0.parquet")["y_pred"]
        )

    for archivo in ("calibracion_v0.json", "calibracion_v241.json"):
        doc = json.loads((carpeta / "zona" / archivo).read_text())
        assert len(doc["filas"]) == 2 * len(config.ALL_SERIES)
        assert {fila["combo"] for fila in doc["filas"]} == {
            "x1_sigmoide",
            "x5_sigmoide",
        }
