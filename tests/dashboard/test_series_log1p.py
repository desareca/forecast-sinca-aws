"""Series con la escala log1p: la página renderiza y el selector cambia el eje."""
from __future__ import annotations

import numpy as np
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


def test_tramos_mensuales_parten_en_gec_y_resto():
    from sinca.dashboard.pages.datos.series import _tramos

    grupos = np.array(["resto"] * 3 + ["GEC"] * 6 + ["resto"] * 3)
    validos = np.ones(12, dtype=bool)

    out = _tramos(validos, grupos)

    assert out == [
        ("resto", [0, 1, 2]),
        ("GEC", [3, 4, 5, 6, 7, 8]),
        ("resto", [9, 10, 11]),
    ]


def test_tramos_mensuales_cortan_en_meses_sin_dato():
    from sinca.dashboard.pages.datos.series import _tramos

    grupos = np.array(["GEC"] * 12)
    validos = np.array([True, True, False, True] + [True] * 8)

    out = _tramos(validos, grupos)

    assert out == [("GEC", [0, 1]), ("GEC", [3, 4, 5, 6, 7, 8, 9, 10, 11])]
