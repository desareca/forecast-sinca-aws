"""Tests sinteticos de `scripts/calibracion_variantes.py --guardar` (P1-P3)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.train.zona_frame import Ventana

ROOT = Path(__file__).resolve().parents[2]
TZ = "America/Santiago"


def _script():
    path = ROOT / "scripts" / "calibracion_variantes.py"
    spec = importlib.util.spec_from_file_location("calibracion_variantes_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _ventana(nombre, index, tramos, raw=None, target=None, media=None, desv=None, umbral=80.0):
    n = len(index)
    raw = np.full((n, 6), 10.0) if raw is None else np.asarray(raw, dtype=float)
    target = raw.copy() if target is None else np.asarray(target, dtype=float)
    media = (
        np.zeros(6) if media is None else np.asarray(media, dtype=float)
    )
    desv = (
        np.ones(6) if desv is None else np.asarray(desv, dtype=float)
    )
    z = (raw - media) / desv
    return Ventana(
        nombre=nombre,
        index=pd.DatetimeIndex(index),
        z=z,
        raw=raw,
        observado=np.ones(raw.shape, dtype=bool),
        target=target,
        media=media,
        desv=desv,
        umbrales=np.full(6, float(umbral)),
        tramos=tramos,
    )


def _escribir_predicciones_base(carpeta, filas_por_slug):
    for slug, df in filas_por_slug.items():
        d = carpeta / slug
        d.mkdir(parents=True, exist_ok=True)
        df.to_parquet(d / "predictions.parquet", index=False)


def _base_sintetica(index, ventanas):
    filas = []
    for s, slug in enumerate(
        ("pm25-plc2", "pm10-plc2", "pm25-nie", "pm10-nie", "pm25-enc", "pm10-enc")
    ):
        partes = []
        for i, (ventana, tramo, posiciones) in enumerate(ventanas):
            ts = index[posiciones]
            partes.append(
                pd.DataFrame(
                    {
                        "ventana": str(ventana),
                        "tramo": tramo,
                        "timestamp": ts,
                        "y_true": 100.0 + 10.0 * s + np.arange(len(ts)) + i,
                        "y_pred": np.zeros(len(ts)),
                    }
                )
            )
        filas.append(pd.concat(partes, ignore_index=True))
    return filas


# --- Calculo: cotas y aplicacion solo en GEC ---------------------------------
def test_v241_respeta_cotas():
    mod = _script()
    rng = np.random.default_rng(0)
    n = 200
    ts = pd.date_range("2023-04-01", periods=n, freq="h", tz=TZ)
    umbral = np.array([50.0, 150.0, 50.0, 150.0, 50.0, 150.0])
    x_t = 60.0 + 20.0 * rng.random((n, 6))
    yhat = np.column_stack(
        [10.0 + 0.5 * np.arange(n) / 10 + rng.normal(0, 1, n) for _ in range(6)]
    )
    y = yhat.copy()
    y[:, 0] = 10.0 + 0.5 * yhat[:, 0]
    y[:, 1] = -5.0 + 1.5 * yhat[:, 1]
    y[:, 2] = yhat[:, 2] + 5.0 * np.maximum(0.0, x_t[:, 2] - umbral[2])
    y[:, 3] = 30.0 - 0.5 * yhat[:, 3]
    y[:, 4] = 2.0 + 1.8 * yhat[:, 4]
    mask = np.ones(n, dtype=bool)
    ajuste = mod._ajustar_unidad(y, yhat, x_t, umbral, mask, ts)["V2+V4+V1"]
    for s in range(6):
        a, b, c = ajuste[s]
        assert a <= 0.0
        assert b >= 1.0
        assert c >= 0.0


def test_v241_c_solo_sobre_correcto_y_aplicacion_solo_gec():
    mod = _script()
    ts = pd.date_range("2023-04-01", periods=40, freq="h", tz=TZ)
    umbral = np.array([50.0, 50.0, 50.0, 50.0, 50.0, 50.0])
    x_t = np.full((40, 6), 60.0)
    yhat = 10.0 + np.arange(40)[:, None] * 0.5 * np.ones((1, 6))
    z = np.maximum(0.0, x_t - umbral)
    y = yhat + 5.0 * z
    ajuste = mod._ajustar_unidad(
        y, yhat, x_t, umbral, np.ones(40, dtype=bool), ts
    )["V2+V4+V1"]
    for s in range(6):
        assert ajuste[s][0] == pytest.approx(0.0, abs=1e-9)
        assert ajuste[s][1] == pytest.approx(1.0, abs=1e-9)
        assert ajuste[s][2] == pytest.approx(5.0, abs=1e-9)

    mask = np.array([True, False, True, False])
    yh = np.array([[10.0, 20.0], [10.0, 20.0], [30.0, 40.0], [30.0, 40.0]])
    xt = np.full_like(yh, 100.0)
    u = np.array([50.0, 50.0])
    params = {"V2+V4+V1": {0: (-2.0, 1.5, 0.5), 1: (-1.0, 1.2, 0.3)}}
    salida = mod._aplicar_variante("V2+V4+V1", params, yh, xt, u, mask)
    # Fuera de GEC queda max(0, yhat), sin calibrar.
    assert salida[1].tolist() == pytest.approx([10.0, 20.0])
    assert salida[3].tolist() == pytest.approx([30.0, 40.0])
    # En GEC: max(0, a + b * (yhat + c * max(0, x_t - k))).
    for i in (0, 2):
        for s in (0, 1):
            a, b, c = params["V2+V4+V1"][s]
            esperado = max(0.0, a + b * (yh[i, s] + c * (xt[i, s] - u[s])))
            assert salida[i, s] == pytest.approx(esperado)


# --- Contrato de archivos -----------------------------------------------------
def test_guardar_campana_copia_y_true_y_respeta_contrato(tmp_path):
    mod = _script()
    carpeta = tmp_path / "cal-x"
    index = pd.date_range("2023-04-01", periods=20, freq="h", tz=TZ)
    ventanas = [
        ("2023-04", "valid", [0, 2, 4, 5, 7, 9]),
        ("test", "test", [10, 11, 13, 15, 18, 19]),
    ]
    bases = _base_sintetica(index, ventanas)
    slugs = list(mod.SERIES)
    _escribir_predicciones_base(
        carpeta, {slug: base for slug, base in zip(slugs, bases)}
    )

    preds = {}
    for ventana, tramo, posiciones in (
        ("2023-04", "valid", slice(0, 10)),
        ("test", "test", slice(10, 20)),
    ):
        idx = index[posiciones]
        arr = np.empty((len(idx), 6), dtype=float)
        for s in range(6):
            arr[:, s] = 1000.0 + 100.0 * s + np.arange(len(idx)) + (
                0.0 if tramo == "valid" else 10.0
            )
        preds[(ventana, tramo)] = (idx, arr)

    filas = [
        {"ventana": "2023-04", "serie": "pm25-plc2", "a": 0.0, "b": 1.2, "c": 0.0, "n": 10}
    ]
    mod._guardar_campana(carpeta, preds, filas, "dmdc")

    for s, slug in enumerate(slugs):
        out = pd.read_parquet(carpeta / slug / "predictions_v241.parquet")
        base = bases[s]
        assert list(out.columns) == list(mod.V241_COLUMNAS)
        assert len(out) == len(base)
        assert set(out["tramo"].unique()) == {"valid", "test"}
        assert np.array_equal(out["y_true"].to_numpy(), base["y_true"].to_numpy())
        for row, base_row in zip(out.itertuples(index=False), base.itertuples(index=False)):
            ini = 0 if base_row.tramo == "valid" else 10
            pos = index.get_loc(base_row.timestamp) - ini
            esperado = 1000.0 + 100.0 * s + pos + (0.0 if base_row.tramo == "valid" else 10.0)
            assert row.y_pred == pytest.approx(esperado)

    doc = json.loads((carpeta / "zona" / "calibracion_v241.json").read_text())
    assert doc["modo"] == "v241"
    assert doc["alpha"] == pytest.approx(mod.ALPHA)
    assert doc["ajuste"] == "dmdc"
    assert doc["filas"] == filas


def test_componer_rechaza_tramo_fuera_de_valid_test():
    mod = _script()
    ts = pd.Timestamp("2023-04-01", tz=TZ)
    base = pd.DataFrame(
        {"ventana": ["x"], "tramo": ["ref"], "timestamp": [ts], "y_true": [1.0]}
    )
    calc = pd.DataFrame(
        {"ventana": ["x"], "tramo": ["ref"], "timestamp": [ts], "y_pred": [2.0]}
    )
    with pytest.raises(ValueError, match="valid/test"):
        mod._componer_predicciones(base, calc, "x")


# --- DMDc: operadores y todo el train -----------------------------------------
def test_guardar_dmdc_calcula_v241_en_valid_y_test(tmp_path):
    mod = _script()
    carpeta = tmp_path / "cal-dmdc"
    (carpeta / "zona").mkdir(parents=True)
    index = pd.date_range("2023-04-01", periods=240, freq="h", tz=TZ)
    h = np.arange(240, dtype=float)
    raw = 30.0 + 5.0 * np.sin(2.0 * np.pi * h / 24.0)[:, None] + np.arange(6)[None, :] * 0.5
    target = 1.2 * raw
    media = raw.mean(axis=0)
    desv = raw.std(axis=0, ddof=0)
    vent_valid = _ventana(
        "2023-04", index, {"train": (0, 159), "valid": (160, 199)},
        raw=raw, target=target, media=media, desv=desv,
    )
    vent_test = _ventana(
        "test", index, {"train": (0, 159), "test": (160, 199)},
        raw=raw, target=target, media=media, desv=desv,
    )
    ventas = {"2023-04": vent_valid, "test": vent_test}
    ops = {}
    for nombre in ventas:
        ops[f"{nombre}_K"] = np.eye(6)
        ops[f"{nombre}_U"] = np.eye(6)
    np.savez(carpeta / "zona" / "operadores.npz", **ops)
    (carpeta / "zona" / "params.json").write_text(
        json.dumps({"elegida": {"h": 1, "m": 1}}), encoding="utf-8"
    )
    ventanas_base = [
        ("2023-04", "valid", np.arange(160, 200)),
        ("test", "test", np.arange(160, 200)),
    ]
    bases = _base_sintetica(index, ventanas_base)
    slugs = list(mod.SERIES)
    _escribir_predicciones_base(
        carpeta, {slug: base for slug, base in zip(slugs, bases)}
    )

    preds, filas = mod._guardar_dmdc(carpeta, None, ventas)
    assert len(filas) == 12
    for fila in filas:
        assert fila["a"] <= 0.0
        assert fila["b"] >= 1.0
        assert fila["c"] >= 0.0
        assert fila["a"] == pytest.approx(0.0, abs=1e-9)
        assert fila["b"] == pytest.approx(1.2, abs=1e-9)
        assert fila["c"] == pytest.approx(0.0, abs=1e-9)
        assert fila["n"] == 160
        assert "semilla" not in fila and "combo" not in fila and "corte" not in fila

    mod._guardar_campana(carpeta, preds, filas, "dmdc")
    for s, slug in enumerate(slugs):
        out = pd.read_parquet(carpeta / slug / "predictions_v241.parquet")
        base = bases[s]
        assert np.array_equal(out["y_true"].to_numpy(), base["y_true"].to_numpy())
        # La prediccion sin calibrar reproduce raw (K=I, V=I, h=1).
        idx = out["timestamp"].to_numpy()
        posiciones = index.get_indexer(pd.DatetimeIndex(idx))
        assert np.allclose(out["y_pred"].to_numpy(), 1.2 * raw[posiciones, s])
        assert len(out) == len(base)


# --- AE: promedio de semillas -------------------------------------------------
def test_guardar_ae_ajusta_sobre_promedio_de_semillas(tmp_path):
    mod = _script()
    carpeta = tmp_path / "cal-ae"
    (carpeta / "zona").mkdir(parents=True)
    index = pd.date_range("2023-04-01", periods=240, freq="h", tz=TZ)
    raw = np.full((240, 6), 10.0)
    vent_valid = _ventana(
        "2023-04", index, {"train": (0, 159), "valid": (160, 199)}, raw=raw
    )
    vent_test = _ventana(
        "test", index, {"train": (0, 159), "test": (200, 239)}, raw=raw
    )
    ventas = {"2023-04": vent_valid, "test": vent_test}
    ts_bloques = index[:48]
    base_x = 20.0 + 0.5 * np.arange(48)[:, None] + np.arange(6)[None, :] * 0.1
    escalas = {0: 0.5, 1: 1.5, 2: 1.0}
    partes = []
    for nombre in ventas:
        for semilla, esc in escalas.items():
            for s, slug in enumerate(mod.SERIES):
                partes.append(
                    pd.DataFrame(
                        {
                            "ventana": str(nombre),
                            "semilla": semilla,
                            "serie": slug,
                            "timestamp": ts_bloques,
                            "y_true": 1.2 * base_x[:, s],
                            "y_pred": esc * base_x[:, s],
                        }
                    )
                )
    pd.concat(partes, ignore_index=True).to_parquet(
        carpeta / "zona" / "bloques_predicciones.parquet", index=False
    )
    alt_partes = []
    for ventana, tramo, pos in (
        ("2023-04", "valid", np.arange(160, 200)),
        ("test", "test", np.arange(200, 240)),
    ):
        df = pd.DataFrame(
            {
                "ventana": ventana,
                "tramo": tramo,
                "timestamp": index[pos],
            }
        )
        for s, slug in enumerate(mod.SERIES):
            df[slug] = 50.0 + 0.3 * np.arange(len(pos)) + s
        alt_partes.append(df)
    alt_wide = pd.concat(alt_partes, ignore_index=True)
    ventanas_base = [
        ("2023-04", "valid", np.arange(160, 200)),
        ("test", "test", np.arange(200, 240)),
    ]
    bases = _base_sintetica(index, ventanas_base)
    slugs = list(mod.SERIES)
    _escribir_predicciones_base(
        carpeta, {slug: base for slug, base in zip(slugs, bases)}
    )

    preds, filas = mod._guardar_ae(carpeta, None, ventas, alt_wide)
    assert len(filas) == 12
    for fila in filas:
        assert fila["a"] == pytest.approx(0.0, abs=1e-9)
        assert fila["b"] == pytest.approx(1.2, abs=1e-9)
        assert fila["c"] == pytest.approx(0.0, abs=1e-9)
        assert fila["n"] == 48
        assert "semilla" not in fila and "combo" not in fila and "corte" not in fila

    mod._guardar_campana(carpeta, preds, filas, "ae_ensamble")
    doc = json.loads((carpeta / "zona" / "calibracion_v241.json").read_text())
    assert doc["ajuste"] == "ae_ensamble"
    for s, slug in enumerate(slugs):
        out = pd.read_parquet(carpeta / slug / "predictions_v241.parquet")
        base = bases[s]
        assert np.array_equal(out["y_true"].to_numpy(), base["y_true"].to_numpy())
        for row, base_row in zip(out.itertuples(index=False), base.itertuples(index=False)):
            pos = index.get_loc(base_row.timestamp)
            esperado = 1.2 * (50.0 + 0.3 * (pos - (160 if base_row.tramo == "valid" else 200)) + s)
            assert row.y_pred == pytest.approx(esperado)


# --- Koopman: por semilla, promedio y alternativa @bc -------------------------
def test_guardar_koopman_promedia_semillas_sin_modos_theta(tmp_path):
    mod = _script()
    carpeta = tmp_path / "cal-khp"
    (carpeta / "zona").mkdir(parents=True)
    combo = mod.hr.combo_id(5.0, "sigmoide")
    corte = 15
    (carpeta / "zona" / "configs.json").write_text(
        json.dumps(
            {
                "elegida": {
                    "w_lin_factor": 5.0,
                    "param_r": "sigmoide",
                    "corte": corte,
                }
            }
        ),
        encoding="utf-8",
    )
    index = pd.date_range("2023-04-01", periods=240, freq="h", tz=TZ)
    raw = np.full((240, 6), 10.0)
    vent_valid = _ventana(
        "2023-04", index, {"train": (0, 159), "valid": (160, 199)}, raw=raw
    )
    vent_test = _ventana(
        "test", index, {"train": (0, 159), "test": (200, 239)}, raw=raw
    )
    ventas = {"2023-04": vent_valid, "test": vent_test}
    filas_cal = [
        {
            "ventana": nombre,
            "semilla": semilla,
            "combo": combo,
            "corte": corte,
            "serie": slug,
            "a": 0.0,
            "b": 1.0,
            "n": 0,
        }
        for nombre in ventas
        for semilla in (0, 1, 2)
        for slug in mod.SERIES
    ]
    (carpeta / "zona" / "calibracion.json").write_text(
        json.dumps({"modo": "final", "alpha": 0.02, "filas": filas_cal}),
        encoding="utf-8",
    )
    ts_bloques = index[:48]
    bloques = []
    for nombre in ventas:
        for semilla in (0, 1, 2):
            for s, slug in enumerate(mod.SERIES):
                bloques.append(
                    pd.DataFrame(
                        {
                            "ventana": nombre,
                            "semilla": semilla,
                            "serie": slug,
                            "timestamp": ts_bloques,
                            "y_true": 20.0 + np.arange(48) + s * 0.1,
                            "y_pred": 20.0 + np.arange(48) + s * 0.1,
                        }
                    )
                )
    pd.concat(bloques, ignore_index=True).to_parquet(
        carpeta / "zona" / "bloques_predicciones.parquet", index=False
    )

    tramos_hp = [
        ("2023-04", "valid", np.arange(160, 200)),
        ("test", "test", np.arange(200, 240)),
    ]
    hp_partes = []
    for ventana, tramo, pos in tramos_hp:
        ts = index[pos]
        npos = len(pos)
        base_val = 10.0 + 0.01 * np.arange(npos)[:, None] + np.arange(6)[None, :]
        for semilla in (0, 1, 2):
            df = pd.DataFrame(
                {
                    "variante": "sin_calibrar",
                    "corte": corte,
                    "combo": combo,
                    "semilla": semilla,
                    "tramo": tramo,
                    "ventana": ventana,
                    "timestamp": ts,
                }
            )
            for s, slug in enumerate(mod.SERIES):
                df[slug] = (10.0 * semilla) + base_val[:, s]
            hp_partes.append(df)
        # Distractores que no deben entrar en v241 ni en @bc.
        for variante, semilla, combo_i, corte_i, valor in (
            ("aprendida", -1, combo, corte, 999.0),
            ("sin_calibrar", -1, combo, corte, 42.0),
            ("sin_calibrar", 0, "x9_sigmoide", corte, 888.0),
            ("sin_calibrar", 0, combo, 99, 777.0),
        ):
            df = pd.DataFrame(
                {
                    "variante": variante,
                    "corte": corte_i,
                    "combo": combo_i,
                    "semilla": semilla,
                    "tramo": tramo,
                    "ventana": ventana,
                    "timestamp": ts,
                }
            )
            for s, slug in enumerate(mod.SERIES):
                df[slug] = valor + np.arange(npos) * 0.0 + s
            hp_partes.append(df)
    pd.concat(hp_partes, ignore_index=True).to_parquet(
        carpeta / "zona" / "hp_predicciones.parquet", index=False
    )

    ventanas_base = [
        ("2023-04", "valid", np.arange(160, 170)),
        ("test", "test", np.arange(200, 210)),
    ]
    bases = _base_sintetica(index, ventanas_base)
    slugs = list(mod.SERIES)
    _escribir_predicciones_base(
        carpeta, {slug: base for slug, base in zip(slugs, bases)}
    )
    # No hay hp_modos/theta/bandas: el guardado no debe consultarlos.
    assert not (carpeta / "zona" / "hp_modos.parquet").exists()

    preds, filas = mod._guardar_koopman(carpeta, None, ventas)
    assert len(filas) == 2 * 3 * 6
    for fila in filas:
        assert fila["semilla"] in (0, 1, 2)
        assert fila["combo"] == combo
        assert fila["corte"] == corte
        assert fila["a"] <= 0.0
        assert fila["b"] >= 1.0
        assert fila["c"] >= 0.0
        assert fila["n"] == 48
    mod._guardar_campana(carpeta, preds, filas, "koopman_semilla")
    doc = json.loads((carpeta / "zona" / "calibracion_v241.json").read_text())
    assert doc["ajuste"] == "koopman_semilla"
    for s, slug in enumerate(slugs):
        out = pd.read_parquet(carpeta / slug / "predictions_v241.parquet")
        assert np.array_equal(out["y_true"].to_numpy(), bases[s]["y_true"].to_numpy())
        for row, base_row in zip(out.itertuples(index=False), bases[s].itertuples(index=False)):
            pos = index.get_loc(base_row.timestamp)
            rel = pos - (160 if base_row.tramo == "valid" else 200)
            esperado = 20.0 + 0.01 * rel + s
            assert row.y_pred == pytest.approx(esperado)

    # @bc de Koopman: escribe solo los que faltan y usa semilla -1 sin calibrar.
    existente = carpeta / slugs[0] / "predictions_bc.parquet"
    centinela = bases[0].assign(y_pred=-123.0)
    centinela.to_parquet(existente, index=False)
    escritas = mod._guardar_bc_koopman(carpeta)
    assert len(escritas) == 5
    assert pd.read_parquet(existente)["y_pred"].tolist() == [-123.0] * len(bases[0])
    for s, slug in enumerate(slugs[1:], start=1):
        bc = pd.read_parquet(carpeta / slug / "predictions_bc.parquet")
        assert list(bc.columns) == list(mod.V241_COLUMNAS)
        assert np.array_equal(bc["y_true"].to_numpy(), bases[s]["y_true"].to_numpy())
        for row, base_row in zip(bc.itertuples(index=False), bases[s].itertuples(index=False)):
            esperado = 42.0 + s
            assert row.y_pred == pytest.approx(esperado)
    assert mod._guardar_bc_koopman(carpeta) == []
