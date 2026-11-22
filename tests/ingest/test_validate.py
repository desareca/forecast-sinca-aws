"""Tests de la validacion por fila (design 6)."""
from __future__ import annotations

import pandas as pd
import pytest

from sinca.ingest.validate import (
    completeness_alerts,
    evaluate_gates,
    freshness_alerts,
    quarantine_cap,
    validate_feriados,
    validate_open_meteo,
    validate_sinca,
)

TZ = "America/Santiago"


def _ts(*values: str) -> pd.Series:
    return pd.Series(pd.to_datetime(list(values))).dt.tz_localize(TZ)


def _sinca(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["timestamp"] = df["timestamp"].dt.tz_localize(TZ) if df["timestamp"].dt.tz is None else df["timestamp"]
    return df


def _row(hour: str, **values) -> dict:
    return {"estacion": "Nielol", "timestamp": pd.Timestamp(hour), **values}


def test_target_fuera_de_rango_va_a_cuarentena_y_no_a_validated():
    df = _sinca(
        [
            _row("2024-09-01 01:00", pm25=10.0, pm10=20.0),
            _row("2024-09-01 02:00", pm25=5000.0, pm10=20.0),
        ]
    )

    result = validate_sinca(df)

    assert len(result.validated) == 1
    assert result.validated["timestamp"].iloc[0] == pd.Timestamp("2024-09-01 01:00", tz=TZ)
    assert "pm25:fuera_de_rango" in set(result.quarantine["motivo"])
    quarantine_row = result.quarantine[result.quarantine["motivo"] == "pm25:fuera_de_rango"].iloc[0]
    assert quarantine_row["pm25"] == pytest.approx(5000.0)
    assert result.motivos["pm25:fuera_de_rango"] == 1


def test_covariable_fuera_de_rango_queda_nan_y_se_copia():
    df = _sinca(
        [
            _row("2024-09-01 01:00", pm25=10.0, pm10=20.0, rhum=50.0),
            _row("2024-09-01 02:00", pm25=11.0, pm10=21.0, rhum=150.0),
        ]
    )

    result = validate_sinca(df)

    assert len(result.validated) == 2
    assert pd.isna(result.validated["rhum"].iloc[1])
    assert result.validated["pm25"].iloc[1] == pytest.approx(11.0)
    assert result.quarantine["motivo"].tolist() == ["rhum:fuera_de_rango"]
    assert result.quarantine["rhum"].iloc[0] == pytest.approx(150.0)


def test_hora_no_alineada_sale_de_validated():
    df = _sinca(
        [
            _row("2024-09-01 01:00", pm25=10.0),
            _row("2024-09-01 02:30", pm25=11.0),
        ]
    )

    result = validate_sinca(df)

    assert len(result.validated) == 1
    assert result.quarantine["motivo"].tolist() == ["timestamp:hora_no_alineada"]


def test_lote_limpio_no_genera_cuarentena():
    df = _sinca(
        [
            _row("2024-09-01 01:00", pm25=10.0, pm10=20.0),
            _row("2024-09-01 02:00", pm25=11.0, pm10=21.0),
        ]
    )

    result = validate_sinca(df)

    assert len(result.quarantine) == 0
    assert result.motivos == {}
    assert len(result.validated) == 2


def test_una_copia_por_motivo():
    df = _sinca([_row("2024-09-01 01:00", pm25=5000.0, rhum=150.0)])

    result = validate_sinca(df)

    assert len(result.validated) == 0
    assert set(result.quarantine["motivo"]) == {"pm25:fuera_de_rango", "rhum:fuera_de_rango"}


def test_open_meteo_altura_negativa_queda_nan_y_se_copia():
    df = pd.DataFrame(
        {
            "timestamp": _ts("2024-09-01 01:00", "2024-09-01 02:00"),
            "boundary_layer_height": [500.0, -1.0],
        }
    )

    result = validate_open_meteo(df)

    assert len(result.validated) == 2
    assert pd.isna(result.validated["boundary_layer_height"].iloc[1])
    assert result.motivos == {"boundary_layer_height:fuera_de_rango": 1}


def test_open_meteo_hora_no_alineada_sale_de_validated():
    df = pd.DataFrame(
        {
            "timestamp": _ts("2024-09-01 01:00", "2024-09-01 02:15"),
            "boundary_layer_height": [500.0, 600.0],
        }
    )

    result = validate_open_meteo(df)

    assert len(result.validated) == 1
    assert result.quarantine["motivo"].tolist() == ["timestamp:hora_no_alineada"]


def test_feriados_tipo_invalido_no_se_persiste():
    df = pd.DataFrame(
        {
            "fecha": pd.to_datetime(["2024-09-18", "2024-09-19"]).date,
            "nombre": ["Independencia", "Otro"],
            "tipo": ["nacional", "local"],
        }
    )

    result = validate_feriados(df)

    assert len(result.validated) == 1
    assert result.validated["tipo"].tolist() == ["nacional"]
    assert result.motivos == {"tipo:valor_invalido": 1}


def test_feriados_validos_pasan_intactos():
    df = pd.DataFrame(
        {
            "fecha": pd.to_datetime(["2024-09-18", "2024-06-20"]).date,
            "nombre": ["Independencia", "Pueblos Originarios"],
            "tipo": ["nacional", "regional"],
        }
    )

    result = validate_feriados(df)

    assert len(result.validated) == 2
    assert len(result.quarantine) == 0
    assert result.motivos == {}


# --- Compuertas (design 7) ---------------------------------------------------
def _run(
    rows: int = 100,
    nulls: int = 0,
    station: str = "Nielol",
    start: str = "2024-09-01",
) -> pd.DataFrame:
    ts = pd.date_range(start, periods=rows, freq="h", tz=TZ)
    df = pd.DataFrame(
        {
            "estacion": station,
            "timestamp": ts,
            "pm25": [10.0] * rows,
            "pm10": [20.0] * rows,
        }
    )
    if nulls:
        df.loc[df.index[:nulls], "pm10"] = float("nan")
    return df


def test_completitud_alerta_y_persiste():
    raw = _run(nulls=10)

    result = validate_sinca(raw)
    gates = evaluate_gates(raw, result.validated, result.quarantine, mode="backfill")

    assert len(result.validated) == 100  # se persiste igual
    assert gates.alerts and not gates.ok
    assert "pm10" in gates.alerts[0]


def test_completitud_bajo_el_umbral_no_alerta():
    raw = _run(nulls=3)

    assert completeness_alerts(raw) == []


def test_oportunidad_solo_en_incremental():
    raw = _run(rows=24)
    now = pd.Timestamp("2024-09-04 00:00", tz=TZ).to_pydatetime()
    result = validate_sinca(raw)

    incremental = evaluate_gates(raw, result.validated, result.quarantine, mode="incremental", now=now)
    backfill = evaluate_gates(raw, result.validated, result.quarantine, mode="backfill", now=now)

    assert any("oportunidad" in alert for alert in incremental.alerts)
    assert not incremental.ok
    assert backfill.alerts == []


def test_oportunidad_dentro_de_48h_no_alerta():
    raw = _run(rows=24)
    now = pd.Timestamp("2024-09-02 00:00", tz=TZ).to_pydatetime()

    assert freshness_alerts(raw, now=now) == []


def test_tope_de_cuarentena_bloquea_la_estacion():
    raw = _run()
    raw.loc[raw.index[:30], "pm25"] = 5000.0

    result = validate_sinca(raw)
    gates = evaluate_gates(raw, result.validated, result.quarantine, mode="backfill")

    assert len(result.validated) == 70
    assert gates.blocked == {"Nielol"}
    assert not gates.ok


def test_tope_bajo_no_bloquea():
    raw = _run()
    raw.loc[raw.index[:10], "pm25"] = 5000.0

    result = validate_sinca(raw)

    assert quarantine_cap(raw, result.quarantine) == set()


def test_tope_respeta_MAX_QUARANTINE_RATE(monkeypatch):
    raw = _run()
    raw.loc[raw.index[:10], "pm25"] = 5000.0
    result = validate_sinca(raw)
    monkeypatch.setenv("MAX_QUARANTINE_RATE", "0.05")

    assert quarantine_cap(raw, result.quarantine) == {"Nielol"}
