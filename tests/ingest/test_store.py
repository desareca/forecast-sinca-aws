"""Tests del Store local (design 3-5, 8)."""
from __future__ import annotations

import pandas as pd
import pytest

from sinca.ingest.store import (
    Store,
    feriados_key,
    last_validated_date,
    last_validated_dates,
    open_meteo_key,
    sinca_key,
    write_feriados,
    write_open_meteo,
    write_sinca,
)

TZ = "America/Santiago"


def _sinca(days: int = 1, start: str = "2024-11-01", station: str = "Nielol", value: float = 10.0):
    ts = pd.date_range(start, periods=days * 24, freq="h", tz=TZ)
    return pd.DataFrame(
        {
            "estacion": station,
            "timestamp": ts,
            "pm25": value,
            "pm10": value * 2,
        }
    )


def _hour(hour: str, **values) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "estacion": ["Nielol"],
            "timestamp": [pd.Timestamp(hour, tz=TZ)],
            "pm25": [values.get("pm25", 10.0)],
            "pm10": [values.get("pm10", 20.0)],
        }
    )


def test_layout_de_particiones(tmp_path):
    store = Store(str(tmp_path))

    write_sinca(store, "raw", _sinca(start="2024-09-01"))
    write_open_meteo(
        store,
        "raw",
        pd.DataFrame(
            {
                "timestamp": pd.date_range("2024-09-01", periods=2, freq="h", tz=TZ),
                "boundary_layer_height": [100.0, 200.0],
            }
        ),
    )
    write_feriados(
        store,
        "raw",
        pd.DataFrame(
            {
                "fecha": pd.to_datetime(["2024-09-18"]).date,
                "nombre": ["Independencia"],
                "tipo": ["nacional"],
            }
        ),
    )

    assert sinca_key("raw", "Nielol", 2024, 9) == (
        "raw/sinca/estacion=nielol/year=2024/month=09/data.parquet"
    )
    assert (tmp_path / "raw/sinca/estacion=nielol/year=2024/month=09/data.parquet").is_file()
    assert (tmp_path / "raw/open_meteo/year=2024/month=09/data.parquet").is_file()
    assert (tmp_path / "raw/feriados/year=2024/data.parquet").is_file()
    assert open_meteo_key("validated", 2024, 9).startswith("validated/open_meteo/year=2024")
    assert feriados_key("validated", 2024) == "validated/feriados/year=2024/data.parquet"


def test_idempotencia(tmp_path):
    store = Store(str(tmp_path))
    df = _sinca(days=2)

    write_sinca(store, "raw", df)
    first = store.read_parquet(sinca_key("raw", "Nielol", 2024, 11))
    write_sinca(store, "raw", df)
    second = store.read_parquet(sinca_key("raw", "Nielol", 2024, 11))

    assert len(first) == len(second) == 48
    pd.testing.assert_frame_equal(first, second)


def test_corrida_de_3_dias_no_pisa_el_mes(tmp_path):
    store = Store(str(tmp_path))
    write_sinca(store, "validated", _sinca(days=30))

    corrected = _sinca(days=3, start="2024-11-01", value=99.0)
    write_sinca(store, "validated", corrected)

    merged = store.read_parquet(sinca_key("validated", "Nielol", 2024, 11))
    assert len(merged) == 30 * 24
    assert (merged["pm25"].iloc[: 3 * 24] == 99.0).all()
    assert (merged["pm25"].iloc[3 * 24 :] == 10.0).all()


def test_nan_nuevo_no_borra_el_valor_existente(tmp_path):
    store = Store(str(tmp_path))
    write_sinca(store, "validated", _hour("2024-09-01 05:00", pm25=10.0, pm10=20.0))

    write_sinca(store, "validated", _hour("2024-09-01 05:00", pm25=11.0, pm10=float("nan")))

    merged = store.read_parquet(sinca_key("validated", "Nielol", 2024, 9))
    assert len(merged) == 1
    assert merged["pm25"].iloc[0] == pytest.approx(11.0)
    assert merged["pm10"].iloc[0] == pytest.approx(20.0)


def test_clave_de_cuarentena_incluye_motivo(tmp_path):
    store = Store(str(tmp_path))
    ts = pd.Timestamp("2024-09-01 05:00", tz=TZ)
    quarantine = pd.DataFrame(
        {
            "estacion": ["Nielol", "Nielol"],
            "timestamp": [ts, ts],
            "pm25": [5000.0, 5000.0],
            "motivo": ["pm25:fuera_de_rango", "rhum:fuera_de_rango"],
        }
    )

    write_sinca(store, "quarantine", quarantine)
    write_sinca(store, "quarantine", quarantine)

    merged = store.read_parquet(sinca_key("quarantine", "Nielol", 2024, 9))
    assert len(merged) == 2
    assert set(merged["motivo"]) == {"pm25:fuera_de_rango", "rhum:fuera_de_rango"}


def test_reason_json_se_regenera_tras_dos_corridas(tmp_path):
    store = Store(str(tmp_path))
    ts = lambda hour: pd.Timestamp(f"2024-09-01 {hour}", tz=TZ)
    first = pd.DataFrame(
        {
            "estacion": ["Nielol", "Nielol"],
            "timestamp": [ts("01:00"), ts("02:00")],
            "pm25": [5000.0, 5000.0],
            "motivo": ["pm25:fuera_de_rango", "pm25:fuera_de_rango"],
        }
    )
    second = pd.DataFrame(
        {
            "estacion": ["Nielol"],
            "timestamp": [ts("03:00")],
            "rhum": [150.0],
            "motivo": ["rhum:fuera_de_rango"],
        }
    )

    write_sinca(store, "quarantine", first)
    write_sinca(store, "quarantine", second)

    reason = store.read_json(
        sinca_key("quarantine", "Nielol", 2024, 9).replace("data.parquet", "reason.json")
    )
    assert reason == {
        "layer": "quarantine",
        "filas": 3,
        "motivos": {"pm25:fuera_de_rango": 2, "rhum:fuera_de_rango": 1},
    }


def test_particion_inexistente_devuelve_vacio(tmp_path):
    store = Store(str(tmp_path))

    df = store.read_parquet(sinca_key("validated", "Nielol", 2020, 1))

    assert df.empty
    assert store.get("validated/no/existe.parquet") is None
    assert store.list("validated/") == []


# --- last_validated_date (design 9) ---------------------------------------
def _month(
    station: str,
    start: str,
    hours: int = 24,
    pm25: float = 10.0,
    pm10: float = 20.0,
) -> pd.DataFrame:
    ts = pd.date_range(start, periods=hours, freq="h", tz=TZ)
    return pd.DataFrame(
        {"estacion": station, "timestamp": ts, "pm25": pm25, "pm10": pm10}
    )


def test_ultima_fecha_sin_datos_es_none(tmp_path):
    assert last_validated_date(Store(str(tmp_path))) is None


def test_ultima_fecha_toma_la_estacion_mas_atrasada(tmp_path):
    store = Store(str(tmp_path))
    write_sinca(store, "validated", _month("Padre Las Casas II", "2024-09-10"))
    write_sinca(store, "validated", _month("Nielol", "2024-09-20"))
    write_sinca(store, "validated", _month("Las Encinas", "2024-09-15"))

    assert last_validated_date(store).isoformat() == "2024-09-10"


def test_ultima_fecha_ignora_filas_sin_targets(tmp_path):
    store = Store(str(tmp_path))
    df = _month("Nielol", "2024-09-01", hours=48)
    df.loc[df.index[-5:], ["pm25", "pm10"]] = float("nan")

    write_sinca(store, "validated", df)

    assert last_validated_date(store).isoformat() == "2024-09-02"


def test_ultima_fecha_salta_particion_sin_targets(tmp_path):
    store = Store(str(tmp_path))
    write_sinca(store, "validated", _month("Nielol", "2024-09-25"))
    write_sinca(
        store,
        "validated",
        _month("Nielol", "2024-10-01", hours=48, pm25=float("nan"), pm10=float("nan")),
    )

    assert last_validated_date(store).isoformat() == "2024-09-25"


def test_ultimas_fechas_por_estacion(tmp_path):
    store = Store(str(tmp_path))
    write_sinca(store, "validated", _month("Padre Las Casas II", "2024-09-10"))
    write_sinca(store, "validated", _month("Nielol", "2024-09-20"))

    dates = last_validated_dates(store)

    assert set(dates) == {"Padre Las Casas II", "Nielol"}
    assert dates["Padre Las Casas II"].isoformat() == "2024-09-10"
    assert dates["Nielol"].isoformat() == "2024-09-20"


def test_estacion_sin_datos_no_aparece(tmp_path):
    store = Store(str(tmp_path))
    write_sinca(store, "validated", _month("Nielol", "2024-09-20"))

    assert set(last_validated_dates(store)) == {"Nielol"}
