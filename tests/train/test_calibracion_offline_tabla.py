"""Test sintetico de la tabla `calibracion-offline` (tarea 4.3, design 6)."""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.train import aggregate, compare, config

ROOT = Path(__file__).resolve().parents[2]
TZ = "America/Santiago"


def _script():
    path = ROOT / "scripts" / "calibracion_offline.py"
    spec = importlib.util.spec_from_file_location(
        "calibracion_offline_tabla", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _predicciones(factor: float, extra: float) -> pd.DataFrame:
    partes = []
    for ventana, tramo, inicio in (
        ("2023-04", "valid", "2023-04-01"),
        ("test", "test", "2026-01-01"),
    ):
        index = pd.date_range(inicio, periods=48, freq="h", tz=TZ)
        horas = index.hour.to_numpy()
        base = np.where(horas == 23, 80.0, 20.0)
        for serie in config.ALL_SERIES:
            y_true = base + 0.0
            y_pred = base * factor + extra
            partes.append(
                pd.DataFrame(
                    {
                        "ventana": ventana,
                        "tramo": tramo,
                        "timestamp": index,
                        "y_true": y_true,
                        "y_pred": y_pred,
                    }
                ).assign(serie=serie)
            )
    return pd.concat(partes, ignore_index=True)


def _escribir_metricas(data_dir: Path, carpeta: Path) -> None:
    campana = compare.load_campaign(data_dir, carpeta.name)
    rows = compare.campaign_rows(
        carpeta.name, compare.TODAS, campana.predictions, campana.pollutants
    )
    met = pd.DataFrame(rows)[
        ["campana", "serie", "ventana", "tramo", "metrica", "valor", "n"]
    ]
    met.to_parquet(carpeta / "metricas.parquet", index=False)


def _campana(
    data_dir: Path, nombre: str, modelo: str, koopman: bool
) -> Path:
    carpeta = data_dir / f"{nombre}-20261220-0000"
    carpeta.mkdir(parents=True)
    doc = {
        "nombre": nombre,
        "campana": carpeta.name,
        "modelo": modelo,
        "series": "todas",
    }
    (carpeta / "campaign.json").write_text(json.dumps(doc), encoding="utf-8")
    (carpeta / "descartes.json").write_text(
        json.dumps({"campana": None, "runs": {}}), encoding="utf-8"
    )
    variantes = {
        "predictions.parquet": _predicciones(0.80, 5.0),
        "predictions_v0.parquet": _predicciones(0.90, 2.0),
        "predictions_v241.parquet": _predicciones(0.95, 1.0),
    }
    if koopman:
        variantes["predictions_x5.parquet"] = _predicciones(0.75, 6.0)
        variantes["predictions_x5_v0.parquet"] = _predicciones(0.85, 3.0)
        variantes["predictions_x5_v241.parquet"] = _predicciones(0.92, 1.5)
    for slug in config.ALL_SERIES:
        run = carpeta / slug
        run.mkdir()
        for archivo, frame in variantes.items():
            frame.drop(columns=["serie"]).to_parquet(
                run / archivo, index=False
            )
    _escribir_metricas(data_dir, carpeta)
    return carpeta


@pytest.fixture(scope="module")
def entorno_tabla(tmp_path_factory):
    root = tmp_path_factory.mktemp("calibracion_tabla")
    data_dir = root / "data" / "training"
    data_dir.mkdir(parents=True)
    carpetas = {
        "rl-ae-mlp": _campana(data_dir, "rl-ae-mlp", "ae_dmd", False),
        "rl-khp-ridge": _campana(
            data_dir, "rl-khp-ridge", "koopman_hp", True
        ),
    }
    return root, data_dir, carpetas


def _valor_compare(comp: compare.Comparison, id_campana, serie, ventana, tramo, metrica):
    tabla = comp.tabla
    sel = (
        (tabla["campana"] == id_campana)
        & (tabla["base"] == compare.COMUNES)
        & (tabla["serie"] == serie)
        & (tabla["ventana"] == ventana)
        & (tabla["tramo"] == tramo)
        & (tabla["metrica"] == metrica)
    )
    assert sel.any()
    return float(tabla.loc[sel, "valor"].iloc[0])


def test_tabla_tres_modelos_columnas_y_sin(entorno_tabla):
    _, data_dir, carpetas = entorno_tabla
    modulo = _script()
    tabla = modulo.calcular_tabla(
        data_dir, nombres=("rl-ae-mlp", "rl-khp-ridge")
    )
    assert list(tabla.columns) == list(modulo.COLUMNAS_TABLA)
    assert len(tabla) == 3
    assert list(tabla["modelo"]) == [
        "rl-ae-mlp",
        "rl-khp-ridge",
        "rl-khp-ridge@x5",
    ]
    assert list(tabla["familia"]) == ["ae", "koopman", "koopman"]
    assert (tabla["horas_valid"] > 0).all()
    assert (tabla["horas_test"] > 0).all()
    for col in modulo.COLUMNAS_TABLA[2:-2]:
        assert tabla[col].notna().all()

    por_modelo = tabla.set_index("modelo")
    casos = (
        (
            "rl-ae-mlp",
            carpetas["rl-ae-mlp"].name,
            f"{carpetas['rl-ae-mlp'].name}@v0",
            f"{carpetas['rl-ae-mlp'].name}@v241",
        ),
        (
            "rl-khp-ridge",
            carpetas["rl-khp-ridge"].name,
            f"{carpetas['rl-khp-ridge'].name}@v0",
            f"{carpetas['rl-khp-ridge'].name}@v241",
        ),
        (
            "rl-khp-ridge@x5",
            f"{carpetas['rl-khp-ridge'].name}@x5",
            f"{carpetas['rl-khp-ridge'].name}@x5v0",
            f"{carpetas['rl-khp-ridge'].name}@x5v241",
        ),
    )
    for modelo, id_sin, id_v0, id_v241 in casos:
        comp = compare.build(
            [id_sin, id_v0, id_v241], data_dir, modelo
        )
        esperado = {
            "sin_rmse_pond_valid": _valor_compare(
                comp, id_sin, aggregate.CAMPANA_SERIES, aggregate.MEDIA,
                "valid", "rmse_pond",
            ),
            "sin_f1_valid": _valor_compare(
                comp, id_sin, aggregate.ICAP_SERIES, aggregate.TOTAL,
                "valid", "f1",
            ),
            "sin_rmse_pond_test": _valor_compare(
                comp, id_sin, aggregate.CAMPANA_SERIES,
                aggregate.MEDIA, "test", "rmse_pond",
            ),
            "sin_f1_test": _valor_compare(
                comp, id_sin, aggregate.ICAP_SERIES,
                aggregate.TEST_WINDOW, "test", "f1",
            ),
        }
        for col, valor in esperado.items():
            assert por_modelo.loc[modelo, col] == pytest.approx(valor)


def test_tabla_md_sin_recomendacion(entorno_tabla, tmp_path):
    _, data_dir, _ = entorno_tabla
    modulo = _script()
    out_dir = tmp_path / "comparacion"
    paths = modulo.escribir_tabla(
        data_dir, out_dir, nombres=("rl-ae-mlp", "rl-khp-ridge")
    )
    tabla = pd.read_parquet(paths["parquet"])
    assert list(tabla.columns) == list(modulo.COLUMNAS_TABLA)
    texto = paths["md"].read_text(encoding="utf-8")
    bajo = texto.lower()
    for palabra in ("recomend", "mejor", "veredicto", "conviene"):
        assert palabra not in bajo
    assert "| modelo |" in texto
    for modelo in ("rl-ae-mlp", "rl-khp-ridge", "rl-khp-ridge@x5"):
        assert modelo in texto


def test_tabla_sin_alternas_deja_sin_y_vacio(entorno_tabla, tmp_path):
    _, data_dir, carpetas = entorno_tabla
    modulo = _script()
    copia = tmp_path / "training"
    shutil.copytree(carpetas["rl-ae-mlp"], copia / carpetas["rl-ae-mlp"].name)
    for slug in config.ALL_SERIES:
        for archivo in (
            "predictions_v0.parquet",
            "predictions_v241.parquet",
        ):
            (copia / carpetas["rl-ae-mlp"].name / slug / archivo).unlink()
    tabla = modulo.calcular_tabla(copia, nombres=("rl-ae-mlp",))
    assert len(tabla) == 1
    fila = tabla.iloc[0]
    assert np.isfinite(fila["sin_rmse_pond_valid"])
    assert np.isfinite(fila["sin_rmse_pond_test"])
    assert np.isfinite(fila["sin_f1_valid"])
    assert np.isfinite(fila["sin_f1_test"])
    for version in ("v0", "v241"):
        for metrica in modulo.METRICAS_TABLA:
            assert pd.isna(fila[f"{version}_{metrica}"])
    assert int(fila["horas_valid"]) > 0
    assert int(fila["horas_test"]) > 0
