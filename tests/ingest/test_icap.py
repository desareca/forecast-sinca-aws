import pandas as pd
import pytest

from sinca.ingest.icap import (
    add_icap,
    icap_array,
    icap_from_concentration,
    icap_zona,
    moving_average_24h,
)


@pytest.mark.parametrize(
    ("concentration", "pollutant", "expected"),
    [
        (150.0, "pm10", 100.0),
        (330.0, "pm10", 500.0),
        (50.0, "pm25", 100.0),
        (170.0, "pm25", 500.0),
    ],
)
def test_anclas(concentration, pollutant, expected):
    assert icap_from_concentration(concentration, pollutant) == pytest.approx(expected)


def test_clamp_cero_y_500():
    assert icap_from_concentration(-10.0, "pm10") == 0.0
    assert icap_from_concentration(1000.0, "pm10") == 500.0
    assert icap_from_concentration(1000.0, "pm25") == 500.0
    assert icap_from_concentration(float("nan"), "pm25") != icap_from_concentration(float("nan"), "pm25")

    serie = pd.Series([-5.0, 0.0, 150.0, 900.0, float("nan")])
    result = icap_array(serie, "pm10")
    assert result.iloc[0] == 0.0
    assert result.iloc[1] == 0.0
    assert result.iloc[2] == pytest.approx(100.0)
    assert result.iloc[3] == 500.0
    assert pd.isna(result.iloc[4])


def test_regla_de_18_horas():
    con_17 = pd.Series([10.0] * 17 + [float("nan")] * 7)
    assert moving_average_24h(con_17).isna().all()

    con_18 = pd.Series([10.0] * 18 + [float("nan")] * 6)
    result = moving_average_24h(con_18)
    assert result.iloc[:17].isna().all()
    assert result.iloc[17] == pytest.approx(10.0)
    assert result.iloc[23] == pytest.approx(10.0)


def test_add_icap_sobre_promedio_movil():
    df = pd.DataFrame({"pm10": [150.0] * 24, "pm25": [50.0] * 24})

    out = add_icap(df)

    assert out["icap_pm10"].iloc[-1] == pytest.approx(100.0)
    assert out["icap_pm25"].iloc[-1] == pytest.approx(100.0)
    assert out["icap_pm10"].iloc[:17].isna().all()


def test_icap_zona_es_maximo_entre_estaciones_y_contaminantes():
    ts = pd.to_datetime(["2026-11-22 00:00", "2026-11-22 01:00"], utc=True)
    estacion_a = pd.DataFrame(
        {"timestamp": ts, "icap_pm10": [80.0, 60.0], "icap_pm25": [60.0, 40.0]}
    )
    estacion_b = pd.DataFrame(
        {"timestamp": ts, "icap_pm10": [40.0, 45.0], "icap_pm25": [130.0, 70.0]}
    )

    zona = icap_zona({"a": estacion_a, "b": estacion_b})

    assert list(zona.columns) == ["timestamp", "icap_zona"]
    assert zona["icap_zona"].tolist() == [130.0, 70.0]


def test_icap_zona_sin_datos():
    zona = icap_zona({"a": pd.DataFrame(columns=["timestamp"])})

    assert list(zona.columns) == ["timestamp", "icap_zona"]
    assert zona.empty
