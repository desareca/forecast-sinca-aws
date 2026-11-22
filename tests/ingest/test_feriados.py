from sinca.ingest.feriados import fetch_holidays, years_in_range

HOLIDAYS_2026 = [
    {"date": "2026-01-01", "localName": "Ano Nuevo", "name": "New Year", "global": True, "counties": None},
    {"date": "2026-06-29", "localName": "San Pedro y San Pablo", "global": False, "counties": ["CL-AR"]},
    {"date": "2026-08-15", "localName": "Otra region", "global": False, "counties": ["CL-VS"]},
    {"date": "2026-09-18", "localName": "Independencia Nacional", "global": True, "counties": []},
]


def test_filtra_nacionales_y_araucania(make_session, make_response):
    session = make_session([("PublicHolidays/2026/CL", make_response(payload=HOLIDAYS_2026))])

    df = fetch_holidays([2026], session)

    assert list(df.columns) == ["fecha", "nombre", "tipo"]
    assert len(df) == 3
    assert df["tipo"].tolist() == ["nacional", "regional", "nacional"]
    assert "San Pedro y San Pablo" in df["nombre"].tolist()
    assert "Otra region" not in df["nombre"].tolist()


def test_anios_del_rango():
    from datetime import date

    assert list(years_in_range(date(2020, 12, 31), date(2021, 1, 2))) == [2020, 2021]
