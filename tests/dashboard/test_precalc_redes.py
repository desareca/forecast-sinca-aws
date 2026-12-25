"""Tests de `scripts/precalc_redes.py` y de la atribución de redes."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc import atribucion, dmd_shap, precalc, redes_dinamica
from sinca.train import config

ROOT = Path(__file__).resolve().parents[2]


def _cargar_script():
    path = ROOT / "scripts" / "precalc_redes.py"
    spec = importlib.util.spec_from_file_location("precalc_redes", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


precalc_redes = _cargar_script()


@pytest.fixture()
def copia(datos_sinteticos, tmp_path):
    """Copia del `data/` sintético con `precalc/` limpio."""
    destino = tmp_path / "data"
    shutil.copytree(datos_sinteticos["root"], destino)
    carpeta = destino / precalc.PRECALC_DIR
    if carpeta.exists():
        shutil.rmtree(carpeta)
    return destino


def _preparar_campana(root: Path, nombre: str) -> str:
    """Campaña Koopman HP sintética con params.json y redes de mentira."""
    folder = root / "training" / nombre
    zona = folder / "zona"
    zona.mkdir(parents=True, exist_ok=True)
    (zona / "redes").mkdir(exist_ok=True)
    (zona / "params.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "modelo": "koopman_hp",
                "params": {"h": 2, "m": 2, "entradas": ["meteo"]},
                "entradas": ["meteo"],
                "meteo": [],
                "control": [],
            }
        ),
        encoding="utf-8",
    )
    for combo in ("x1_sigmoide", "x5_sigmoide"):
        for semilla in atribucion.SEMILLAS:
            (zona / "redes" / f"test_{combo}_s{semilla}_c30.pt").write_bytes(
                b"pt"
            )
    return nombre


def _shap_falso() -> dmd_shap.Shap:
    grupos = dmd_shap.grupos(config.ALL_SERIES, h=2)
    valores = np.ones((1, len(config.ALL_SERIES), len(grupos)))
    return dmd_shap.Shap(
        campana="c",
        horas=pd.DatetimeIndex(["2026-01-01"], tz="America/Santiago"),
        shap=valores,
        media=np.zeros(len(config.ALL_SERIES)),
        desv=np.ones(len(config.ALL_SERIES)),
        predicho=np.ones((1, len(config.ALL_SERIES))),
        grupos=grupos,
        salidas=tuple(config.ALL_SERIES),
    )


def _dinamica_falsa() -> dict:
    """Artefactos de dinámica de mentira, solo para la escritura del script."""
    vacio = pd.DataFrame({"x": [1]})
    return {
        precalc.VENTANAS_FILE: vacio,
        precalc.PARES_FILE: vacio,
        precalc.FORMAS_FILE: {"2023-01": np.zeros((2, 1), dtype=np.complex64)},
        precalc.ENERGIA_FILE: vacio,
        precalc.REPARTO_FILE: vacio,
        precalc.CONDICION_FILE: {"2023-01": 1.0},
    }


DINAMICA = list(redes_dinamica.ARCHIVOS_KOOPMAN)


def test_claves_sin_argumentos_son_los_rl_visibles(copia):
    claves = precalc_redes.claves(copia)
    base = "rl-khp-modal-20260101-0005"
    assert claves == [base, f"{base}@x5"]
    assert precalc_redes.claves(copia, ["x"]) == ["x"]


def test_solo_si_falta_forzar_y_fuentes(copia, monkeypatch):
    nombre = _preparar_campana(copia, "rl-khp-modal-20260101-0005")
    llamadas: list[str] = []
    llamadas_din: list[str] = []
    shap = _shap_falso()
    meta = {
        "metodo": atribucion.METODO,
        "pasos": atribucion.PASOS,
        "base": atribucion.BASE_TEXTO,
        "horas": 1,
        "semillas": list(atribucion.SEMILLAS),
        "error_completitud_medio": 0.0,
        "error_completitud_max": 0.0,
        "recon_max": 0.0,
    }

    def calcular(directory, clave, frames=None):
        llamadas.append(clave)
        return shap, meta

    def calcular_dinamica(directory, clave, frames=None, ventanas_lista=None):
        llamadas_din.append(clave)
        return _dinamica_falsa()

    monkeypatch.setattr(atribucion, "calcular", calcular)
    monkeypatch.setattr(redes_dinamica, "calcular", calcular_dinamica)

    primero = precalc_redes.procesar(copia, nombre)
    assert primero["errores"] == []
    assert primero["hechos"] == [*atribucion.ARCHIVOS, *DINAMICA]
    parquet = precalc.ruta(copia, nombre, atribucion.ATRIBUCION_FILE)
    doc_json = precalc.ruta(copia, nombre, atribucion.META_FILE)
    assert parquet.is_file() and doc_json.is_file()
    for archivo in DINAMICA:
        assert precalc.ruta(copia, nombre, archivo).is_file()
    tabla = pd.read_parquet(parquet)
    assert list(tabla.columns) == list(dmd_shap.APORTES_COLUMNS)
    assert json.loads(doc_json.read_text(encoding="utf-8")) == meta
    fuentes = json.loads(
        precalc.ruta(copia, nombre, precalc.FUENTES_FILE).read_text(encoding="utf-8")
    )
    base = f"training/{nombre}/zona"
    assert f"{base}/params.json" in fuentes
    for semilla in atribucion.SEMILLAS:
        assert f"{base}/redes/test_x1_sigmoide_s{semilla}_c30.pt" in fuentes
    assert any(nombre.startswith("validated/") for nombre in fuentes)
    assert len(llamadas) == 1 and len(llamadas_din) == 1

    mtime = parquet.stat().st_mtime_ns
    segundo = precalc_redes.procesar(copia, nombre)
    assert segundo["hechos"] == []
    assert segundo["omitidos"] == [*atribucion.ARCHIVOS, *DINAMICA]
    assert parquet.stat().st_mtime_ns == mtime
    assert len(llamadas) == 1 and len(llamadas_din) == 1

    viejo = 1_000_000_000
    os.utime(parquet, ns=(viejo, viejo))
    tercero = precalc_redes.procesar(copia, nombre, forzar=True)
    assert tercero["hechos"] == [*atribucion.ARCHIVOS, *DINAMICA]
    assert parquet.stat().st_mtime_ns != viejo
    assert len(llamadas) == 2 and len(llamadas_din) == 2


def test_error_de_un_modelo_no_corta_al_resto(copia, monkeypatch):
    base = "rl-khp-modal-20260101-0005"
    _preparar_campana(copia, base)
    shap = _shap_falso()
    meta = {"metodo": atribucion.METODO}
    monkeypatch.setenv("SINCA_DATA_DIR", str(copia))

    def calcular(directory, clave, frames=None):
        if clave == base:
            raise RuntimeError("red rota")
        return shap, meta

    def calcular_dinamica(directory, clave, frames=None, ventanas_lista=None):
        if clave == base:
            raise RuntimeError("red rota")
        return _dinamica_falsa()

    monkeypatch.setattr(atribucion, "calcular", calcular)
    monkeypatch.setattr(redes_dinamica, "calcular", calcular_dinamica)

    codigo = precalc_redes.main([base, f"{base}@x5"])

    assert codigo == 1
    assert not precalc.ruta(copia, base, atribucion.ATRIBUCION_FILE).exists()
    assert precalc.ruta(copia, f"{base}@x5", atribucion.ATRIBUCION_FILE).is_file()
    assert precalc.ruta(copia, f"{base}@x5", atribucion.META_FILE).is_file()


def test_guardia_falla_no_escribe_el_artefacto(copia, monkeypatch):
    nombre = _preparar_campana(copia, "rl-khp-modal-20260101-0005")

    def calcular(directory, clave, frames=None):
        raise atribucion.GuardiaError("reconstrucción del test difiere")

    def calcular_dinamica(directory, clave, frames=None, ventanas_lista=None):
        raise RuntimeError("sin red")

    monkeypatch.setattr(atribucion, "calcular", calcular)
    monkeypatch.setattr(redes_dinamica, "calcular", calcular_dinamica)

    resultado = precalc_redes.procesar(copia, nombre)

    assert resultado["hechos"] == []
    assert any("reconstrucción" in error for error in resultado["errores"])
    assert not precalc.ruta(copia, nombre, atribucion.ATRIBUCION_FILE).exists()
    assert not precalc.ruta(copia, nombre, atribucion.META_FILE).exists()
