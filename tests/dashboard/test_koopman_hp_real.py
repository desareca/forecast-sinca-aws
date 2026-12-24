"""Cierre de `koopman-hp`: las 8 campanas con datos reales (design 18)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc import cobertura, visibles
from sinca.ingest.store import Store
from sinca.train import aedmd, hp_analisis, koopman_hp, partition, zona_frame

RAIZ = Path(__file__).resolve().parents[2]
BUSQUEDA = (
    "khp-mlp-20261213-1211",
    "khp-mlp-aug-20261213-1209",
    "khp-lin-20261213-1213",
    "khp-lin-aug-20261213-1212",
)
REAJUSTE = (
    "khp-mlp-aj-20261213-2327",
    "khp-mlp-aug-aj-20261213-2325",
    "khp-lin-aj-20261213-2329",
    "khp-lin-aug-aj-20261213-2328",
)
KOOPMAN = (
    "koop-gru-cal-20261212-1155",
    "koop-gru-20261212-1156",
    "koop-mlp-cal-20261212-1157",
    "koop-mlp-20261212-1159",
)
ANTERIORES = (
    "aedmd-meteo-mlp-b0-20261206-0213",
    "aedmdg-mlp-b05-20261207-0239",
)
ANTERIORES_DMD = (
    "dmda-meteo-sin-pesos-20261205-1958",
    "dmda-meteo-cal-sin-pesos-20261205-1959",
)
HAY_OCHO = all(
    (RAIZ / "data" / "training" / nombre / "zona" / "verificacion.json").is_file()
    for nombre in BUSQUEDA + REAJUSTE
)
HAY_REDES = all(
    (RAIZ / "data" / "training" / nombre / "zona" / "redes").is_dir()
    for nombre in REAJUSTE
)
HAY_ANTERIORES = all(
    (RAIZ / "data" / "training" / nombre / "metricas.parquet").is_file()
    for nombre in KOOPMAN + ANTERIORES + ANTERIORES_DMD
)

_CACHE_FRAME: dict[tuple[str, ...], object] = {}


def _carpeta(campana: str) -> Path:
    return RAIZ / "data" / "training" / campana


def _zona(campana: str) -> Path:
    return _carpeta(campana) / "zona"


def _ventana_test(entradas: tuple[str, ...]):
    if entradas not in _CACHE_FRAME:
        frame = zona_frame.load(Store(str(RAIZ / "data")), entradas=entradas)
        _CACHE_FRAME[entradas] = zona_frame.ventana_data(
            frame, partition.TEST_WINDOW
        )
    return _CACHE_FRAME[entradas]


@pytest.mark.real
@pytest.mark.skipif(not HAY_OCHO, reason="sin las 8 campanas koopman_hp en data/")
def test_reajuste_y_busqueda_en_modelos():
    """Las campanas viejas quedan ocultas; los 4 Koopman visibles siguen."""
    catalogo = visibles.cargar(RAIZ / "data")
    carpetas = {modelo.carpeta.name for modelo in catalogo.modelos}
    koopman = [modelo for modelo in catalogo.modelos if modelo.familia == "Koopman"]
    claves = {"rl-khp-modal", "rl-khp-modal@x5", "rl-khp-ridge", "rl-khp-ridge@x5"}

    assert not set(BUSQUEDA + REAJUSTE) & carpetas
    assert {modelo.id for modelo in koopman} == claves
    for modelo in koopman:
        assert cobertura.motivo(cobertura.MODELOS, modelo) is None
        assert cobertura.motivo(cobertura.DMD, modelo) == (
            "sin modos DMD: modelo koopman_hp"
        )
        assert cobertura.motivo(cobertura.DIAGNOSTICO, modelo) == (
            cobertura.MOTIVO_SIN_OPERADORES
        )


@pytest.mark.real
@pytest.mark.skipif(not HAY_OCHO, reason="sin las 8 campanas koopman_hp en data/")
@pytest.mark.parametrize("campana", BUSQUEDA + REAJUSTE)
def test_verificacion_sin_faltantes(campana):
    """`verificacion.json` de las 8 sin faltantes ni vacios."""
    doc = json.loads(
        (_zona(campana) / "verificacion.json").read_text(encoding="utf-8")
    )

    assert doc == {"faltan": [], "vacios": []}


@pytest.mark.real
@pytest.mark.skipif(not HAY_REDES, reason="sin redes de reajuste en data/")
@pytest.mark.parametrize("campana", REAJUSTE)
def test_reajuste_guarda_120_redes(campana):
    """Las 4 campanas de reajuste traen las 120 redes (design 9)."""
    redes = _zona(campana) / "redes"

    assert len(list(redes.glob("*.pt"))) == koopman_hp.REDES_ESPERADAS


@pytest.mark.real
@pytest.mark.skipif(not HAY_REDES, reason="sin redes de reajuste en data/")
@pytest.mark.parametrize("campana", REAJUSTE)
def test_redes_de_reajuste_reproducen_su_prediccion(campana, monkeypatch):
    """En los 4 cortes la media de 3 semillas reproduce `hp_predicciones` (1e-2)
    y el `rmse_pond` de test recalculado coincide con el importado (1e-3)."""
    monkeypatch.setenv("SINCA_DATA_DIR", str(RAIZ / "data"))
    zona = _zona(campana)
    params_doc = json.loads((zona / "params.json").read_text(encoding="utf-8"))
    elegida = params_doc.get("elegida") or json.loads(
        (zona / "configs.json").read_text(encoding="utf-8")
    )["elegida"]
    corte_elegido = int(elegida["corte"])
    entradas = tuple(params_doc.get("entradas") or ["meteo", "calendario"])
    redes = zona / "redes"

    ventana = _ventana_test(entradas)
    ini, fin = ventana.tramos["test"]
    hp = pd.read_parquet(zona / "hp_predicciones.parquet")
    media_elegida = None
    for corte in koopman_hp.CORTES:
        cargadas = [
            koopman_hp.cargar_red(
                (redes / koopman_hp.nombre_red("test", semilla, corte)).read_bytes()
            )
            for semilla in range(3)
        ]
        assert all(cargada["meta"]["corte"] == corte for cargada in cargadas)
        assert [cargada["meta"]["semilla"] for cargada in cargadas] == [0, 1, 2]
        h, m = int(cargadas[0]["meta"]["h"]), int(cargadas[0]["meta"]["m"])
        preds = []
        for cargada in cargadas:
            a, b = koopman_hp._matriz_y_b(cargada["dinamica"], ventana)
            preds.append(
                np.asarray(
                    aedmd.predict_range_ae(
                        ventana, cargada["red"], a, b, h, m, ini, fin
                    ),
                    dtype=float,
                )
            )
        media = np.stack(preds, axis=0).mean(axis=0)

        ref = hp[
            (hp["variante"] == "aprendida")
            & (hp["tramo"] == "test")
            & (pd.to_numeric(hp["corte"], errors="coerce") == corte)
        ]
        assert len(ref) == fin - ini + 1
        columnas = [
            columna
            for columna in ref.columns
            if columna
            not in {"variante", "corte", "combo", "semilla", "tramo", "ventana", "timestamp"}
        ]
        dif = hp_analisis.dif_maxima(media, ref[columnas].to_numpy(dtype=float))
        assert np.isfinite(dif)
        assert dif <= 1e-2, (campana, corte, dif)
        if corte == corte_elegido:
            media_elegida = media

    assert media_elegida is not None
    recalculado = koopman_hp._media_rmse_pond(ventana, media_elegida, "test")
    metricas = pd.read_parquet(_carpeta(campana) / "metricas.parquet")
    filas = metricas[
        (metricas["ventana"] == "test")
        & (metricas["tramo"] == "test")
        & (metricas["metrica"] == "rmse_pond")
    ]
    assert len(filas) == 6
    importado = float(filas["valor"].mean())
    assert np.isfinite(recalculado)
    assert abs(recalculado - importado) <= 1e-3


@pytest.mark.real
@pytest.mark.skipif(not HAY_ANTERIORES, reason="sin campanas anteriores en data/")
def test_anteriores_siguen_cargando():
    """Las campanas viejas koopman y AE quedan ocultas; las DMD siguen."""
    catalogo = visibles.cargar(RAIZ / "data")
    carpetas = {modelo.carpeta.name for modelo in catalogo.modelos}
    ids = {modelo.id for modelo in catalogo.modelos}

    assert not set(KOOPMAN + ANTERIORES) & carpetas
    assert not set(KOOPMAN + ANTERIORES) & ids
    assert {"dmda-meteo-sin-pesos", "dmda-meteo-cal-sin-pesos"} <= ids
