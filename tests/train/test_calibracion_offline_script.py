"""Test de integracion sintetico de `scripts/calibracion_offline.py` (2.1)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.ingest.store import Store, write_open_meteo, write_sinca
from sinca.train import calibracion_offline as co, config, zona_frame

ROOT = Path(__file__).resolve().parents[2]
TZ = "America/Santiago"
STATIONS = ("Padre Las Casas II", "Nielol", "Las Encinas")
VENTANAS = ("2023-04", "2023-05")
CORTE = 30


def _script():
    path = ROOT / "scripts" / "calibracion_offline.py"
    spec = importlib.util.spec_from_file_location("calibracion_offline_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _validar(data_root: Path) -> None:
    index = pd.date_range("2021-04-01", "2023-05-31 23:00", freq="h", tz=TZ)
    h = np.arange(len(index), dtype=float)
    partes = []
    for i, estacion in enumerate(STATIONS):
        partes.append(
            pd.DataFrame(
                {
                    "timestamp": index,
                    "estacion": estacion,
                    "pm25": (
                        20.0
                        + 8.0 * np.sin(2 * np.pi * h / 24.0 + i)
                        + 25.0 * (np.sin(2 * np.pi * h / (24.0 * 7.0)) > 0.9)
                    ),
                    "pm10": 30.0 + 12.0 * np.sin(2 * np.pi * h / 24.0 + i),
                    "temp": 10.0 + 6.0 * np.sin(2 * np.pi * h / 24.0 - 0.8),
                    "rhum": 70.0 + 10.0 * np.sin(2 * np.pi * h / 24.0 + 1.1),
                    "pres": 1005.0 + 3.0 * np.cos(2 * np.pi * h / 24.0),
                    "wspd": 2.0 + np.sin(2 * np.pi * h / 24.0 + 0.3),
                }
            )
        )
    store = Store(str(data_root))
    write_sinca(store, "validated", pd.concat(partes, ignore_index=True))
    write_open_meteo(
        store,
        "validated",
        pd.DataFrame(
            {
                "timestamp": index,
                "boundary_layer_height": 300.0 + 200.0 * np.sin(2 * np.pi * h / 24.0),
            }
        ),
    )


def _stamps(ventana: str) -> pd.DatetimeIndex:
    year, month = (int(p) for p in ventana.split("-"))
    return pd.date_range(
        pd.Timestamp(year=year, month=month, day=5, hour=1, tz=TZ),
        periods=8,
        freq="h",
    )


def _base() -> pd.DataFrame:
    filas = []
    for i, ventana in enumerate(VENTANAS):
        ts = _stamps(ventana)
        filas.append(
            pd.DataFrame(
                {
                    "ventana": ventana,
                    "tramo": "valid",
                    "timestamp": ts,
                    "y_true": 10.0 + np.arange(len(ts)) + i,
                    "y_pred": 4.0 + np.arange(len(ts)) + i,
                }
            )
        )
    return pd.concat(filas, ignore_index=True)


def _bloques(koopman: bool) -> pd.DataFrame:
    filas = []
    combos = ("x1_sigmoide", "x5_sigmoide") if koopman else (None,)
    for i, ventana in enumerate(VENTANAS):
        ts = _stamps(ventana)
        for combo in combos:
            datos: dict = {
                "variante": ["aprendida"] * len(ts),
                "corte": [CORTE] * len(ts),
                "combo": [combo] * len(ts),
                "semilla": [-1] * len(ts),
                "tramo": ["bloques"] * len(ts),
                "ventana": [ventana] * len(ts),
                "timestamp": ts,
            }
            base = 2.0 + 0.5 * np.arange(len(ts)) + i
            if combo == "x5_sigmoide":
                base = base + 100.0
            for s, slug in enumerate(config.ALL_SERIES):
                datos[slug] = base + s
            filas.append(pd.DataFrame(datos))
    # Semilla y corte que no son del ensamble ni del corte final.
    ruido = _bloques_ruido(koopman)
    return pd.concat([*filas, ruido], ignore_index=True)


def _bloques_ruido(koopman: bool) -> pd.DataFrame:
    ts = _stamps(VENTANAS[0])
    datos: dict = {
        "variante": ["aprendida"] * len(ts),
        "corte": [10] * len(ts),
        "combo": ["x1_sigmoide" if koopman else None] * len(ts),
        "semilla": [0] * len(ts),
        "tramo": ["bloques"] * len(ts),
        "ventana": [VENTANAS[0]] * len(ts),
        "timestamp": ts,
    }
    for slug in config.ALL_SERIES:
        datos[slug] = [np.nan] * len(ts)
    return pd.DataFrame(datos)


def _campana(
    data_dir: Path,
    nombre: str,
    modelo: str,
    *,
    descartada: bool = False,
    con_archivos: bool = True,
) -> Path:
    sufijo = "20261221-0000" if descartada else "20261220-0000"
    carpeta = data_dir / f"{nombre}-{sufijo}"
    carpeta.mkdir(parents=True)
    doc = {"nombre": nombre, "modelo": modelo, "campana": carpeta.name}
    (carpeta / "campaign.json").write_text(json.dumps(doc), encoding="utf-8")
    (carpeta / "descartes.json").write_text(
        json.dumps(
            {
                "campana": (
                    {"motivo": "prueba", "fecha": "2026-12-21"} if descartada else None
                ),
                "runs": {},
            }
        ),
        encoding="utf-8",
    )
    if not con_archivos:
        return carpeta
    koopman = modelo == "koopman_hp"
    zona = carpeta / "zona"
    zona.mkdir()
    (zona / "params.json").write_text(
        json.dumps({"elegida": {"corte": CORTE}}), encoding="utf-8"
    )
    _bloques(koopman).to_parquet(zona / "hp_predicciones.parquet", index=False)
    base = _base()
    for s, slug in enumerate(config.ALL_SERIES):
        run = carpeta / slug
        run.mkdir()
        base.to_parquet(run / "predictions.parquet", index=False)
        if koopman:
            x5 = base.copy()
            x5["y_pred"] = x5["y_pred"] + 5.0 + s
            x5.to_parquet(run / "predictions_x5.parquet", index=False)
    return carpeta


@pytest.fixture(scope="module")
def entorno(tmp_path_factory):
    root = tmp_path_factory.mktemp("calibracion_offline")
    data_root = root / "data"
    _validar(data_root)
    data_dir = data_root / "training"
    _campana(data_dir, "rl-ae-mlp", "ae_dmd")
    _campana(data_dir, "rl-ae-mlp", "ae_dmd", descartada=True, con_archivos=False)
    _campana(data_dir, "rl-khp-ridge", "koopman_hp")
    return root, data_dir


def _leer(ruta: Path) -> bytes:
    return ruta.read_bytes()


def test_encontrar_campana_ignora_descartada_y_toma_la_mas_nueva(entorno):
    _, data_dir = entorno
    modulo = _script()
    carpeta = modulo.encontrar_campana(data_dir, "rl-ae-mlp")
    assert carpeta.name == "rl-ae-mlp-20261220-0000"
    with pytest.raises(modulo.FaltaDato):
        modulo.encontrar_campana(data_dir, "rl-ae-conv")


def test_hp_sintetico_salidas_y_reproducible(entorno):
    root, data_dir = entorno
    modulo = _script()
    frame = zona_frame.load(Store(str(root / "data")))
    carpeta_ae = modulo.encontrar_campana(data_dir, "rl-ae-mlp")
    carpeta_k = modulo.encontrar_campana(data_dir, "rl-khp-ridge")

    salidas_ae = modulo.calibrar_hp(carpeta_ae, frame, VENTANAS)
    salidas_k = modulo.calibrar_hp(carpeta_k, frame, VENTANAS)
    assert set(salidas_ae) == {"v0", "v241", "json_v0", "json_v241"}
    assert set(salidas_k) == {
        "v0", "v241", "x5v0", "x5v241", "json_v0", "json_v241",
    }

    # AE: sin combo y sin archivos x5; Koopman: con combo y x5.
    for slug in config.ALL_SERIES:
        for archivo in ("predictions_v0.parquet", "predictions_v241.parquet"):
            assert (carpeta_ae / slug / archivo).is_file()
            assert (carpeta_k / slug / archivo).is_file()
        for archivo in ("predictions_x5_v0.parquet", "predictions_x5_v241.parquet"):
            assert not (carpeta_ae / slug / archivo).exists()
            assert (carpeta_k / slug / archivo).is_file()

    doc_ae = json.loads((carpeta_ae / "zona" / "calibracion_v0.json").read_text())
    doc_k = json.loads((carpeta_k / "zona" / "calibracion_v0.json").read_text())
    assert len(doc_ae["filas"]) == len(VENTANAS) * len(config.ALL_SERIES)
    assert all("combo" not in fila for fila in doc_ae["filas"])
    assert len(doc_k["filas"]) == 2 * len(VENTANAS) * len(config.ALL_SERIES)
    assert {fila["combo"] for fila in doc_k["filas"]} == {
        "x1_sigmoide", "x5_sigmoide",
    }
    doc_k241 = json.loads(
        (carpeta_k / "zona" / "calibracion_v241.json").read_text()
    )
    assert len(doc_k241["filas"]) == 2 * len(VENTANAS) * len(config.ALL_SERIES)
    for fila in doc_k241["filas"]:
        assert fila["a"] <= 0.0
        assert fila["b"] >= 1.0
        assert fila["c"] >= 0.0

    # Alternas con las mismas claves y y_true que la base; V0 con sus coeficientes.
    for slug in config.ALL_SERIES:
        base = pd.read_parquet(carpeta_k / slug / "predictions.parquet")
        base_x5 = pd.read_parquet(carpeta_k / slug / "predictions_x5.parquet")
        v0 = pd.read_parquet(carpeta_k / slug / "predictions_v0.parquet")
        v241 = pd.read_parquet(carpeta_k / slug / "predictions_v241.parquet")
        x5_v0 = pd.read_parquet(carpeta_k / slug / "predictions_x5_v0.parquet")
        x5_v241 = pd.read_parquet(carpeta_k / slug / "predictions_x5_v241.parquet")
        for alterna, origen in (
            (v0, base), (v241, base), (x5_v0, base_x5), (x5_v241, base_x5),
        ):
            pd.testing.assert_frame_equal(
                alterna[list(co.COLUMNAS_SALIDA)],
                origen[list(co.COLUMNAS_SALIDA)]
                .assign(y_pred=alterna["y_pred"].to_numpy()),
            )
            assert (alterna["y_pred"] >= 0.0).all()
            assert not alterna["y_pred"].isna().any()
        coef = {
            (fila["ventana"], fila["serie"], fila["combo"]): fila
            for fila in doc_k["filas"]
        }
        esperado_v0 = []
        esperado_x5 = []
        for _, fila in base.iterrows():
            c = coef[(fila["ventana"], slug, "x1_sigmoide")]
            esperado_v0.append(max(0.0, c["a"] + c["b"] * fila["y_pred"]))
        for _, fila in base_x5.iterrows():
            c = coef[(fila["ventana"], slug, "x5_sigmoide")]
            esperado_x5.append(max(0.0, c["a"] + c["b"] * fila["y_pred"]))
        assert v0["y_pred"].to_numpy() == pytest.approx(esperado_v0)
        assert x5_v0["y_pred"].to_numpy() == pytest.approx(esperado_x5)

    # Dos corridas dan archivos iguales.
    salidas = [
        p for p in sorted(carpeta_k.rglob("*"))
        if p.is_file()
        and (
            p.name in (
                "predictions_v0.parquet",
                "predictions_v241.parquet",
                "predictions_x5_v0.parquet",
                "predictions_x5_v241.parquet",
                "calibracion_v0.json",
                "calibracion_v241.json",
            )
        )
    ]
    assert len(salidas) == 6 * 4 + 2
    antes = {p.relative_to(carpeta_k): _leer(p) for p in salidas}
    modulo.calibrar_hp(carpeta_k, frame, VENTANAS)
    despues = {p.relative_to(carpeta_k): _leer(p) for p in salidas}
    assert antes.keys() == despues.keys()
    for clave in antes:
        assert antes[clave] == despues[clave]


def test_main_con_campana(entorno, monkeypatch):
    root, data_dir = entorno
    modulo = _script()
    frame = zona_frame.load(Store(str(root / "data")))
    monkeypatch.setattr(modulo, "VENTANAS", VENTANAS)
    monkeypatch.setattr(modulo.zona_frame, "load", lambda store, **kw: frame)

    carpeta_ae = modulo.encontrar_campana(data_dir, "rl-ae-mlp")
    for archivo in ("predictions_v0.parquet", "zona/calibracion_v0.json"):
        ruta = carpeta_ae / archivo
        if ruta.exists():
            ruta.unlink()

    assert modulo.main(["--data", str(data_dir), "--campana", "rl-ae-mlp"]) == 0
    assert (carpeta_ae / config.ALL_SERIES[0] / "predictions_v0.parquet").is_file()
    assert (carpeta_ae / "zona" / "calibracion_v0.json").is_file()
    assert modulo.main(["--data", str(data_dir), "--campana", "nope"]) == 1
