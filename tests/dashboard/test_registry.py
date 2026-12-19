"""Tests del registro de páginas (design 4)."""
from __future__ import annotations

import pytest

from sinca.dashboard.registry import all_pages, find, sections


def test_secciones_y_paginas():
    secs = sections()

    assert [section.title for section in secs] == [
        "Datos",
        "Modelos",
        "Calibración",
        "Dinámica",
        "AE",
    ]
    for section in secs:
        for page in section.pages:
            assert page.title
            assert page.rango in ("completo", "eda")
            assert callable(page.render)


def test_datos_tiene_cinco_paginas():
    datos = next(section for section in sections() if section.title == "Datos")
    assert [page.title for page in datos.pages] == [
        "Calidad",
        "Series",
        "Episodios",
        "Relaciones",
        "Meteo",
    ]
    assert [page.id for page in datos.pages][-1] == "meteo"


def test_modelos_y_dmd_estan():
    ids = {page.id for page in all_pages()}
    assert {
        "modelos_resumen",
        "modelos_ventanas",
        "modelos_test",
        "modelos_epoca",
        "modelos_episodios",
        "modelos_diagnostico",
        "dmd_resumen",
        "dmd_espectro",
        "dmd_estabilidad",
        "dmd_familias",
        "dmd_energia",
        "dmd_linealidad",
    } <= ids
    modelos = next(section for section in sections() if section.title == "Modelos")
    assert [page.title for page in modelos.pages] == [
        "Resumen",
        "Ventanas",
        "Test",
        "Época y nivel",
        "Episodios",
        "Diagnóstico",
    ]
    dmd = next(section for section in sections() if section.title == "Dinámica")
    assert [page.title for page in dmd.pages] == [
        "Resumen",
        "Espectro",
        "Estabilidad",
        "Familias",
        "Energía y método",
        "Linealidad",
    ]


def test_calibracion_tiene_cuatro_paginas():
    ids = {page.id for page in all_pages()}
    assert {
        "calibracion_resumen",
        "calibracion_coeficientes",
        "calibracion_bloques",
        "calibracion_series",
    } <= ids
    calibracion = next(
        section for section in sections() if section.title == "Calibración"
    )
    assert [page.title for page in calibracion.pages] == [
        "Resumen",
        "Coeficientes",
        "Bloques",
        "Series",
    ]


def test_ae_tiene_tres_paginas():
    ids = {page.id for page in all_pages()}
    assert {"ae_reconstruccion", "ae_entrenamiento", "ae_configs"} <= ids
    ae = next(section for section in sections() if section.title == "AE")
    assert [page.title for page in ae.pages] == [
        "Reconstrucción",
        "Entrenamiento",
        "Configs",
    ]


def test_ids_unicos():
    ids = [page.id for page in all_pages()]
    assert len(ids) == len(set(ids))


def test_pagina_desconocida():
    with pytest.raises(KeyError):
        find("no_existe")
