"""Tests de `dashboard/calc/series.py` (design 6)."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc import to_long
from sinca.dashboard.calc.series import (
    daily_by_station,
    daily_mean,
    distribution_outliers,
    distribution_stats,
    gec_flags,
    gec_windows,
    monthly_profile,
    outliers,
    profile,
)

TZ = "America/Santiago"


def _long(index: pd.DatetimeIndex, values) -> pd.DataFrame:
    wide = pd.DataFrame(
        {"estacion": "Nielol", "timestamp": index, "pm25": values, "pm10": values}
    )
    return to_long(wide)


def test_promedio_diario_exige_18_horas():
    dia_completo = pd.date_range("2025-01-01 00:00", periods=24, freq="h", tz=TZ)
    dia_corto = pd.date_range("2025-01-02 00:00", periods=17, freq="h", tz=TZ)
    index = dia_completo.append(dia_corto)

    daily = daily_mean(_long(index, 12.0), "Nielol|pm25")

    assert [fecha.date() for fecha in daily["fecha"]] == [date(2025, 1, 1)]
    assert daily["horas"].iloc[0] == 24
    assert daily["valor"].iloc[0] == 12.0


def test_perfil_horario_conocido():
    index = pd.date_range("2025-01-10 00:00", periods=48, freq="h", tz=TZ)
    valores = [float(stamp.hour) for stamp in index]

    out = profile(_long(index, valores), "Nielol|pm25", "hora").set_index("eje")

    assert len(out) == 24
    assert set(out["grupo"]) == {"resto"}
    assert out.loc[0, "valor"] == 0.0
    assert out.loc[13, "valor"] == 13.0
    assert out.loc[13, "q1"] == 13.0 and out.loc[13, "q3"] == 13.0
    assert out["horas"].max() == 2


def test_gec_vs_resto_separado_por_la_bandera():
    enero = pd.date_range("2025-01-15 00:00", periods=24, freq="h", tz=TZ)
    mayo = pd.date_range("2025-05-15 00:00", periods=24, freq="h", tz=TZ)
    index = enero.append(mayo)

    out = profile(_long(index, [10.0] * 24 + [30.0] * 24), "Nielol|pm25", "hora")
    por_grupo = out.groupby("grupo")["valor"].first()

    assert por_grupo["resto"] == 10.0
    assert por_grupo["GEC"] == 30.0
    assert set(out["grupo"]) == {"GEC", "resto"}


def test_bordes_de_la_ventana_gec():
    index = pd.DatetimeIndex(
        ["2025-03-31 12:00", "2025-04-01 00:00", "2025-09-15 23:00", "2025-09-16 00:00"],
        tz=TZ,
    )

    assert list(gec_flags(index)) == ["resto", "GEC", "GEC", "resto"]


def test_gec_windows_cruza_el_cambio_de_hora():
    windows = gec_windows(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"))

    assert windows == [(pd.Timestamp("2025-04-01"), pd.Timestamp("2025-09-16"))]


def test_distribucion_diaria_por_estacion():
    index = pd.date_range("2025-01-01 00:00", periods=24, freq="h", tz=TZ)
    uno = pd.DataFrame({"estacion": "Nielol", "timestamp": index, "pm25": 10.0, "pm10": 20.0})
    otro = pd.DataFrame(
        {"estacion": "Las Encinas", "timestamp": index, "pm25": 30.0, "pm10": 40.0}
    )

    out = daily_by_station(to_long(pd.concat([uno, otro], ignore_index=True)), "pm25")

    assert sorted(out["estacion"]) == ["Las Encinas", "Nielol"]
    assert out.set_index("estacion").loc["Las Encinas", "valor"] == 30.0
    assert set(out["grupo"]) == {"resto"}


def test_outliers_marca_los_dias_fuera_del_iqr():
    index = pd.date_range("2025-01-01 00:00", periods=24 * 10, freq="h", tz=TZ)
    valores = [10.0] * len(index)
    valores[24 * 3 : 24 * 4] = [90.0] * 24
    diaria = daily_mean(_long(index, valores), "Nielol|pm25")

    out = outliers(diaria)

    assert [fecha.date() for fecha in out["fecha"]] == [date(2025, 1, 4)]
    assert out["valor"].iloc[0] == 90.0


def test_outliers_sin_dispersion_no_marca_nada():
    index = pd.date_range("2025-01-01 00:00", periods=24 * 5, freq="h", tz=TZ)

    out = outliers(daily_mean(_long(index, 10.0), "Nielol|pm25"))

    assert out.empty

def test_cuartiles_por_estacion_y_ventana():
    dist = pd.DataFrame(
        {
            "estacion": ["Nielol"] * 5 + ["Nielol"] * 5,
            "grupo": ["resto"] * 5 + ["GEC"] * 5,
            "fecha": pd.date_range("2025-01-01", periods=10, freq="D"),
            "valor": [1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 10.0, 10.0, 10.0, 10.0],
        }
    )

    out = distribution_stats(dist).set_index(["estacion", "grupo"])

    assert out.loc[("Nielol", "resto"), "mediana"] == 3.0
    assert out.loc[("Nielol", "resto"), "q1"] == 2.0
    assert out.loc[("Nielol", "resto"), "q3"] == 4.0
    assert out.loc[("Nielol", "GEC"), "q1"] == 10.0


def test_outliers_de_distribucion_por_grupo():
    fechas = pd.date_range("2025-01-01", periods=9, freq="D")
    dist = pd.DataFrame(
        {
            "estacion": "Nielol",
            "grupo": "resto",
            "fecha": fechas,
            "valor": [10.0, 11.0, 12.0, 10.0, 11.0, 12.0, 10.0, 11.0, 80.0],
        }
    )

    out = distribution_outliers(dist)

    assert list(out["valor"]) == [80.0]
    assert out["fecha"].iloc[0] == fechas[-1]

def test_perfil_mensual_pone_cada_mes_en_un_solo_tramo():
    # Septiembre tiene días 1-15 (GEC) y 16-30 (resto): el mes queda como GEC.
    index = pd.date_range("2025-09-01 00:00", "2025-09-30 23:00", freq="h", tz=TZ)
    valores = np.where(index.day <= 15, 10.0, 100.0)
    enero = pd.date_range("2025-01-01 00:00", periods=24, freq="h", tz=TZ)
    wide = pd.concat(
        [
            pd.DataFrame({"estacion": "Nielol", "timestamp": index, "pm25": valores}),
            pd.DataFrame({"estacion": "Nielol", "timestamp": enero, "pm25": 5.0}),
        ],
        ignore_index=True,
    )

    out = monthly_profile(to_long(wide, ["pm25"]), "Nielol|pm25").set_index("mes")

    assert len(out) == 12
    assert out.loc[9, "grupo"] == "GEC"
    # Tolerancia: el cambio de hora (7-sep) deja el mes con 743 h, no 744.
    assert out.loc[9, "valor"] == pytest.approx(55.0, abs=0.5)
    assert out.loc[10, "grupo"] == "resto"
    assert np.isnan(out.loc[10, "valor"])
    assert out.loc[1, "valor"] == 5.0
