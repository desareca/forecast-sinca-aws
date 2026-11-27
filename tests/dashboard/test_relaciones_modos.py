"""Relaciones en los modos Semanal y Mensual: la página renderiza en cada uno."""
from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

RUNNER = Path(__file__).with_name("_page_runner.py")


@pytest.mark.parametrize("modo", ["Semanal", "Mensual"])
def test_relaciones_en_modo_renderiza(modo, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "relaciones")

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()
    at.radio(key="relaciones_modo").set_value(modo)
    at.run()

    assert not at.exception, f"Relaciones {modo} falló: {at.exception}"
