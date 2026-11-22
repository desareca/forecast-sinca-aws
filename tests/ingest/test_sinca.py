import logging
from datetime import date

import pandas as pd
import pytest

from sinca.ingest.sinca import discover_parameters, parse_csv, scrape_station

CSV_CAL = """FECHA;HORA;validados;preliminares;no validados;
240901;0100;12,5;NA;NA;
240901;0200;NA;13,5;NA;
240901;0300;NA;NA;14,0;
240901;0400;NA;NA;NA;
240901;0100;99,9;NA;NA;
"""

CSV_MET = """FECHA;HORA;valor;
240901;0100;7,2;
240901;0200;NA;
"""

CSV_PM25 = """FECHA;HORA;validados;preliminares;no validados;
240901;0100;10,0;NA;NA;
240901;0200;11,0;NA;NA;
240901;0300;12,0;NA;NA;
"""

CSV_PM10 = """FECHA;HORA;validados;preliminares;no validados;
240901;0100;20,0;NA;NA;
240901;0200;21,0;NA;NA;
240901;0300;22,0;NA;NA;
"""


def _link(macropath, macro, frm="200101", to="261122"):
    # Formato real de SINCA: `macropath` primero y `macro` completo (p. ej.
    # `PM25.horario.horario`).
    return (
        '<a href="//sinca.mma.gob.cl/cgi-bin/APUB-MMA/apub.htmlindico2.cgi?page=pageFrame'
        f"&amp;header=Padre Las Casas II&amp;macropath={macropath}"
        f'&amp;macro={macro}&amp;from={frm}&amp;to={to}&amp;">x</a>'
    )


def _station_html(*links):
    return "<html><body>" + "".join(links) + "</body></html>"


def test_parse_csv_decimal_coma_y_estados():
    df = parse_csv(CSV_CAL, "cal")

    assert list(df.columns) == ["timestamp", "valor", "estado"]
    assert len(df) == 4
    assert df["valor"].iloc[0] == pytest.approx(12.5)
    assert df["estado"].tolist() == ["validado", "preliminar", "no_validado", "sin_dato"]
    assert pd.isna(df["valor"].iloc[3])
    assert df["timestamp"].iloc[0] == pd.Timestamp("2024-09-01 01:00", tz="America/Santiago")


def test_parse_csv_encabezado_y_duplicados():
    df = parse_csv(CSV_CAL, "cal")

    assert df["timestamp"].notna().all()
    assert df["timestamp"].is_unique
    # La segunda lectura de la hora 01:00 no pisa la primera.
    assert df["valor"].iloc[0] == pytest.approx(12.5)


def test_parse_csv_meteorologia():
    df = parse_csv(CSV_MET, "met")

    assert df["valor"].iloc[0] == pytest.approx(7.2)
    assert pd.isna(df["valor"].iloc[1])
    assert df["estado"].tolist() == ["validado", "validado"]


def test_discover_parameters_filtra_y_deduplica(make_session, make_response):
    html = _station_html(
        _link("./RIX/902/Cal/PM25", "PM25.horario.horario"),
        _link("./RIX/902/Met/TEMP", "TEMP.horario.horario"),
        _link("./RIX/902/Cal/PM25", "PM25.diario.diario"),
        _link("./RIX/902/Cal/XXXX", "XXXX.horario.horario"),
        _link("./RIX/902/Cal/PM25", "PM25.horario.horario"),
    )
    session = make_session([("estacion/index/id/263", make_response(text=html))])

    found = discover_parameters("263", session)

    assert [p["variable"] for p in found] == ["pm25", "temp"]
    assert [p["kind"] for p in found] == ["cal", "met"]
    assert found[0]["macropath"] == "./RIX/902/Cal/PM25"
    assert found[0]["macro"] == "PM25.horario.horario"
    assert found[0]["from"] == date(2020, 1, 1)
    assert found[0]["to"] == date(2026, 11, 22)


def test_scrape_station_dos_variables_y_un_parametro_caido(make_session, make_response, caplog):
    html = _station_html(
        _link("./RIX/902/Cal/PM25", "PM25.horario.horario"),
        _link("./RIX/902/Cal/PM10", "PM10.horario.horario"),
        _link("./RIX/902/Met/TEMP", "TEMP.horario.horario"),
    )
    session = make_session(
        [
            ("estacion/index/id/263", make_response(text=html)),
            ("Cal/PM25/PM25.horario.horario.ic", make_response(text=CSV_PM25)),
            ("Cal/PM10/PM10.horario.horario.ic", make_response(text=CSV_PM10)),
            ("Met/TEMP/TEMP.horario.horario.ic", RuntimeError("sin datos")),
        ]
    )

    with caplog.at_level(logging.WARNING):
        df = scrape_station("Padre Las Casas II", date(2024, 9, 1), date(2024, 9, 2), session)

    assert list(df.columns) == ["estacion", "timestamp", "pm25", "pm10"]
    assert (df["estacion"] == "Padre Las Casas II").all()
    assert df["pm25"].tolist() == pytest.approx([10.0, 11.0, 12.0])
    assert df["pm10"].tolist() == pytest.approx([20.0, 21.0, 22.0])
    assert "temp" not in df.columns
    assert "Fallo" in caplog.text
