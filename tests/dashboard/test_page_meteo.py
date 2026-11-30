"""Check de MP de la página Meteo con el fixture (design 6)."""
from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from sinca.dashboard.calc import meteo
from sinca.dashboard.data import load_meteo_zona

RUNNER = Path(__file__).with_name("_page_runner.py")


def test_check_mp_activo_no_falla(monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "meteo")
    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()

    at.checkbox(key="meteo_mp").check()
    at.run()

    assert not at.exception, f"Meteo con MP falló: {at.exception}"


def test_pct_con_mp_no_supera_al_solo_meteo_con_fixture():
    zona = load_meteo_zona()
    series = list(zona.meteo.columns)

    solo = meteo.por_ventana(zona.meteo, series).set_index("ventana")["pct"]
    con_mp = (
        meteo.por_ventana(
            zona.meteo, series, mp=(zona.values, zona.observado, 96)
        )
        .set_index("ventana")["pct"]
    )

    assert (con_mp <= solo).all()
