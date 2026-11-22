from datetime import date

import pandas as pd

from sinca.ingest.open_meteo import fetch_boundary_layer_height

TODAY = date(2026, 11, 22)
ARCHIVE = "archive-api.open-meteo.com"
FORECAST = "api.open-meteo.com/v1/forecast"


def _payload(times, values):
    return {"hourly": {"time": times, "boundary_layer_height": values}}


def _urls(session):
    return [call["url"] for call in session.calls]


def test_rango_antiguo_usa_solo_archive(make_session, make_response):
    payload = _payload(["2026-10-01T00:00", "2026-10-02T00:00"], [100.0, 110.0])
    session = make_session([(ARCHIVE, make_response(payload=payload))])

    df = fetch_boundary_layer_height(date(2026, 10, 1), date(2026, 11, 10), session, today=TODAY)

    assert len(df) == 2
    assert all(ARCHIVE in url for url in _urls(session))
    assert session.calls[0]["params"]["end_date"] == "2026-11-10"


def test_rango_reciente_usa_solo_forecast(make_session, make_response):
    payload = _payload(["2026-11-19T00:00", "2026-11-22T00:00"], [120.0, 130.0])
    session = make_session([(FORECAST, make_response(payload=payload))])

    df = fetch_boundary_layer_height(date(2026, 11, 19), date(2026, 11, 22), session, today=TODAY)

    assert len(df) == 2
    assert all(FORECAST in url for url in _urls(session))


def test_rango_que_cruza_el_corte_sin_horas_repetidas(make_session, make_response):
    archive = _payload(
        ["2026-11-16T00:00", "2026-11-16T01:00", "2026-11-17T23:00", "2026-11-17T23:00"],
        [100.0, 110.0, 120.0, 120.0],
    )
    forecast = _payload(
        ["2026-11-17T23:00", "2026-11-18T00:00", "2026-11-22T23:00"],
        [999.0, 130.0, 140.0],
    )
    session = make_session(
        [(ARCHIVE, make_response(payload=archive)), (FORECAST, make_response(payload=forecast))]
    )

    df = fetch_boundary_layer_height(date(2026, 11, 16), date(2026, 11, 22), session, today=TODAY)

    urls = _urls(session)
    assert any(ARCHIVE in url for url in urls) and any(FORECAST in url for url in urls)
    assert df["timestamp"].is_unique
    assert df["timestamp"].is_monotonic_increasing
    assert len(df) == 5
    assert df["timestamp"].iloc[0] == pd.Timestamp("2026-11-16 00:00", tz="America/Santiago")
    assert df["timestamp"].iloc[-1] == pd.Timestamp("2026-11-22 23:00", tz="America/Santiago")
    # La hora repetida por el forecast fuera de su rango no entra.
    assert (df["boundary_layer_height"] == 999.0).sum() == 0
