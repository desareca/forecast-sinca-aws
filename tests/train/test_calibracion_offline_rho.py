"""Test sintetico de rho offline (tarea 4.1, design 5)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.ingest.store import Store, write_open_meteo, write_sinca
from sinca.train import dmdc

ROOT = Path(__file__).resolve().parents[2]
TZ = "America/Santiago"
STATIONS = ("Padre Las Casas II", "Nielol", "Las Encinas")
VENTANAS = ("2023-04", "2023-05")
H = 4
R = 2


def _script():
    path = ROOT / "scripts" / "calibracion_offline.py"
    spec = importlib.util.spec_from_file_location(
        "calibracion_offline_rho", path
    )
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
                "boundary_layer_height": 300.0
                + 200.0 * np.sin(2 * np.pi * h / 24.0),
            }
        ),
    )


def _campana(
    data_dir: Path,
    nombre: str,
    modelo: str,
    *,
    entradas: tuple[str, ...] = (),
    m: int | None = None,
    seed: int = 0,
) -> Path:
    carpeta = data_dir / f"{nombre}-20261220-0000"
    (carpeta / "zona").mkdir(parents=True)
    params = {"entradas": list(entradas)} if entradas else {}
    doc = {"nombre": nombre, "modelo": modelo, "params": params}
    (carpeta / "campaign.json").write_text(json.dumps(doc), encoding="utf-8")
    (carpeta / "descartes.json").write_text(
        json.dumps({"campana": None, "runs": {}}), encoding="utf-8"
    )
    elegida = {"h": H}
    if m is not None:
        elegida["m"] = m
    (carpeta / "zona" / "params.json").write_text(
        json.dumps({"elegida": elegida}), encoding="utf-8"
    )
    meteo = 5 if "meteo" in entradas else 0
    m_eff = m if m is not None else dmdc.METEO_DELAYS
    dim = H * 6 + (m_eff * meteo if meteo else 0)
    rng = np.random.default_rng(seed)
    U = np.linalg.qr(rng.normal(size=(dim, R)))[0]
    K = rng.normal(size=(R, R)) * 0.1
    ops: dict[str, np.ndarray] = {}
    for nombre_ventana in VENTANAS:
        ops[f"{nombre_ventana}_K"] = K
        ops[f"{nombre_ventana}_U"] = U
        if "calendario" in entradas:
            ops[f"{nombre_ventana}_B"] = rng.normal(size=(R, 6)) * 0.1
    np.savez(carpeta / "zona" / "operadores.npz", **ops)
    return carpeta


@pytest.fixture(scope="module")
def entorno_rho(tmp_path_factory):
    root = tmp_path_factory.mktemp("calibracion_rho")
    data_root = root / "data"
    _validar(data_root)
    data_dir = data_root / "training"
    data_dir.mkdir(parents=True)
    carpetas = {
        "dmd-sin-pesos": _campana(
            data_dir, "dmd-sin-pesos", "dmd", seed=1
        ),
        "dmd-meteo-cal": _campana(
            data_dir,
            "dmd-meteo-cal",
            "dmd_entradas",
            entradas=("meteo", "calendario"),
            m=2,
            seed=2,
        ),
        "dmd-meteo-sin": _campana(
            data_dir,
            "dmd-meteo-sin",
            "dmd_entradas",
            entradas=("meteo",),
            seed=3,
        ),
    }
    return root, data_dir, carpetas


def test_carga_por_ruta_de_rho_dmdc():
    modulo = _script()
    rho_mod = modulo._cargar_rho_dmdc()
    assert Path(rho_mod.__file__).resolve() == (
        ROOT / "scripts" / "rho_dmdc.py"
    ).resolve()
    assert callable(rho_mod.medir_tramo)


def test_generar_rho_columnas_y_campanas(entorno_rho, tmp_path):
    _, data_dir, carpetas = entorno_rho
    modulo = _script()
    rho_mod = modulo._cargar_rho_dmdc()
    out_dir = tmp_path / "comparacion"

    path = modulo.generar_rho(
        data_dir,
        out_dir,
        nombres=("dmd-sin-pesos", "dmd-meteo-cal", "dmd-meteo-sin"),
        ventanas=VENTANAS,
    )
    tabla = pd.read_parquet(path)
    assert list(tabla.columns) == list(rho_mod.COLUMNAS_SUMAS)
    esperadas = {carpeta.name for carpeta in carpetas.values()}
    assert set(tabla["campana"]) == esperadas
    assert len(tabla) > 0
    assert set(tabla["ventana"]) == set(VENTANAS)
    assert set(tabla["tramo"]) == {"valid"}
    assert set(tabla["version"]) == set(rho_mod.rd.VERSIONES)
    assert not tabla["num"].isna().any()
    assert not tabla["quieto"].isna().any()
