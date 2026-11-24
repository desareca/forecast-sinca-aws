"""Smoke test: todas las páginas del registro renderizan sin error (design 5)."""
from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from sinca.dashboard.registry import all_pages

RUNNER = Path(__file__).with_name("_page_runner.py")
PAGES = all_pages()


@pytest.mark.parametrize("page", PAGES, ids=[page.id for page in PAGES])
def test_cada_pagina_renderiza(page, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", page.id)

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()

    assert not at.exception, f"{page.title} falló: {at.exception}"


def test_pagina_rota_falla(tmp_path):
    rota = tmp_path / "rota.py"
    rota.write_text("raise RuntimeError('rota a proposito')", encoding="utf-8")

    at = AppTest.from_file(str(rota), default_timeout=30)
    at.run()

    assert at.exception
