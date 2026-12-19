"""Registro de páginas del dashboard: una línea por página (design 4).

Cada página es un módulo con `TITLE`, `RANGO` y `render()`. Agregar una etapa
es un módulo nuevo y una línea acá. Las páginas de Datos se registran en sus
tramos; las de DMD en el 010.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .pages.datos import calidad, episodios, meteo, relaciones, series
from .pages.ae import configs as ae_configs
from .pages.ae import entrenamiento as ae_entrenamiento
from .pages.ae import reconstruccion as ae_reconstruccion
from .pages.calibracion import bloques as calibracion_bloques
from .pages.calibracion import coeficientes as calibracion_coeficientes
from .pages.calibracion import resumen as calibracion_resumen
from .pages.calibracion import series as calibracion_series
from .pages.dmd import energia, espectro, estabilidad, familias, linealidad
from .pages.dmd import resumen as dmd_resumen
from .pages.modelos import diagnostico, episodios as modelos_episodios
from .pages.modelos import epoca, resumen, test, ventanas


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
                Page("meteo", meteo.TITLE, meteo.RANGO, meteo.render),
            ),
        ),
        Section(
            "Modelos",
            (
                Page("modelos_resumen", resumen.TITLE, resumen.RANGO, resumen.render),
                Page("modelos_ventanas", ventanas.TITLE, ventanas.RANGO, ventanas.render),
                Page("modelos_test", test.TITLE, test.RANGO, test.render),
                Page("modelos_epoca", epoca.TITLE, epoca.RANGO, epoca.render),
                Page(
                    "modelos_episodios",
                    modelos_episodios.TITLE,
                    modelos_episodios.RANGO,
                    modelos_episodios.render,
                ),
                Page(
                    "modelos_diagnostico",
                    diagnostico.TITLE,
                    diagnostico.RANGO,
                    diagnostico.render,
                ),
            ),
        ),
        Section(
            "Calibración",
            (
                Page(
                    "calibracion_resumen",
                    calibracion_resumen.TITLE,
                    calibracion_resumen.RANGO,
                    calibracion_resumen.render,
                ),
                Page(
                    "calibracion_coeficientes",
                    calibracion_coeficientes.TITLE,
                    calibracion_coeficientes.RANGO,
                    calibracion_coeficientes.render,
                ),
                Page(
                    "calibracion_bloques",
                    calibracion_bloques.TITLE,
                    calibracion_bloques.RANGO,
                    calibracion_bloques.render,
                ),
                Page(
                    "calibracion_series",
                    calibracion_series.TITLE,
                    calibracion_series.RANGO,
                    calibracion_series.render,
                ),
            ),
        ),
        Section(
            "Dinámica",
            (
                Page("dmd_resumen", dmd_resumen.TITLE, dmd_resumen.RANGO, dmd_resumen.render),
                Page("dmd_espectro", espectro.TITLE, espectro.RANGO, espectro.render),
                Page(
                    "dmd_estabilidad",
                    estabilidad.TITLE,
                    estabilidad.RANGO,
                    estabilidad.render,
                ),
                Page("dmd_familias", familias.TITLE, familias.RANGO, familias.render),
                Page("dmd_energia", energia.TITLE, energia.RANGO, energia.render),
                Page(
                    "dmd_linealidad",
                    linealidad.TITLE,
                    linealidad.RANGO,
                    linealidad.render,
                ),
            ),
        ),
        Section(
            "AE",
            (
                Page(
                    "ae_reconstruccion",
                    ae_reconstruccion.TITLE,
                    ae_reconstruccion.RANGO,
                    ae_reconstruccion.render,
                ),
                Page(
                    "ae_entrenamiento",
                    ae_entrenamiento.TITLE,
                    ae_entrenamiento.RANGO,
                    ae_entrenamiento.render,
                ),
                Page(
                    "ae_configs",
                    ae_configs.TITLE,
                    ae_configs.RANGO,
                    ae_configs.render,
                ),
            ),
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
