"""Registro de páginas del dashboard: una línea por página (design 4).

Cada página es un módulo con `TITLE`, `RANGO` y `render()`. Agregar una etapa
es un módulo nuevo y una línea acá. Las páginas de Datos se registran en sus
tramos; Modelos y Fase 4 quedan como "próximamente".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .pages import proximamente
from .pages.datos import calidad, episodios, relaciones, series


@dataclass(frozen=True)
class Page:
    id: str
    title: str
    rango: str
    render: Callable[[], None]


@dataclass(frozen=True)
class Section:
    title: str
    pages: tuple[Page, ...]


def sections() -> tuple[Section, ...]:
    """Secciones y páginas del menú, en orden."""
    return (
        Section(
            "Datos",
            (
                Page("calidad", calidad.TITLE, calidad.RANGO, calidad.render),
                Page("series", series.TITLE, series.RANGO, series.render),
                Page("episodios", episodios.TITLE, episodios.RANGO, episodios.render),
                Page("relaciones", relaciones.TITLE, relaciones.RANGO, relaciones.render),
            ),
        ),
        Section(
            "Modelos",
            (Page("modelos", "Modelos", proximamente.RANGO, proximamente.render),),
        ),
        Section(
            "Fase 4",
            (Page("fase4", "Fase 4", proximamente.RANGO, proximamente.render),),
        ),
    )


def all_pages() -> tuple[Page, ...]:
    return tuple(page for section in sections() for page in section.pages)


def find(page_id: str) -> Page:
    """Página por id (lo usa el runner del smoke test)."""
    for page in all_pages():
        if page.id == page_id:
            return page
    raise KeyError(f"Página desconocida: {page_id!r}")
