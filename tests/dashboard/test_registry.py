"""Tests del registro de páginas (design 4)."""
from __future__ import annotations

import pytest

from sinca.dashboard.registry import all_pages, find, sections


def test_secciones_y_paginas():
    secs = sections()

    assert [section.title for section in secs] == ["Datos", "Modelos", "Fase 4"]
    for section in secs:
        for page in section.pages:
            assert page.title
            assert page.rango in ("completo", "eda")
            assert callable(page.render)


def test_modelos_y_fase4_estan():
    ids = {page.id for page in all_pages()}
    assert {
        "modelos_resumen",
        "modelos_ventanas",
        "modelos_test",
        "modelos_episodios",
        "modelos_diagnostico",
        "fase4",
    } <= ids
    modelos = next(section for section in sections() if section.title == "Modelos")
    assert [page.title for page in modelos.pages] == [
        "Resumen",
        "Ventanas",
        "Test",
        "Episodios",
        "Diagnóstico",
    ]


def test_ids_unicos():
    ids = [page.id for page in all_pages()]
    assert len(ids) == len(set(ids))


def test_pagina_desconocida():
    with pytest.raises(KeyError):
        find("no_existe")
