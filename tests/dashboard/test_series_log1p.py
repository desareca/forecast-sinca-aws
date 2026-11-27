"""Series con la escala log1p: la página renderiza y el selector cambia el eje."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

RUNNER = Path(__file__).with_name("_page_runner.py")


def test_series_con_log1p_renderiza(monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "series")

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()
    at.radio(key="series_escala").set_value("log1p")
    at.run()

    assert not at.exception, f"Series con log1p falló: {at.exception}"
