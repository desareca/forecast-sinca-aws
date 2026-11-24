"""Cálculos puros del dashboard (sin streamlit), con tests (design 4).

Cada módulo corresponde a una página: `quality`, `series`, `episodes`
(`relations`). Las páginas solo grafican lo que estas funciones devuelven.
"""
from __future__ import annotations

# Umbrales decisores por contaminante (ug/m3): target sobre el umbral = peso
# `w > 1` en la métrica de la Fase 4.
THRESHOLDS: dict[str, float] = {"pm10": 150.0, "pm25": 50.0}

# Separador de la etiqueta de serie (mismo formato que `features/build.py`).
SERIE_SEP = "|"
