"""Tests de `dashboard/calc/windows.py` (design 5)."""
from __future__ import annotations

import pandas as pd
import pytest

from sinca.dashboard.calc import windows
from sinca.train import aggregate, compare, config

SERIE = config.ALL_SERIES[0]


def _long(filas) -> pd.DataFrame:
    rows = [
        {
            "campana": campana,
            "base": "todas",
            "serie": serie,
            "ventana": ventana,
            "tramo": tramo,
            "metrica": metrica,
            "valor": valor,
            "n": 24,
        }
        for campana, serie, ventana, tramo, metrica, valor in filas
    ]
    tabla = pd.DataFrame(rows, columns=list(compare.COLUMNS))
    return tabla.astype({"valor": float, "n": int})


def test_serie_por_ventana_solo_las_ventanas_presentes():
    filas = [
        ("a", SERIE, "2023-01", "valid", "rmse", 5.0),
        ("a", SERIE, "2023-02", "valid", "rmse", 7.0),
        ("b", SERIE, "2023-02", "valid", "rmse", 9.0),
        ("a", SERIE, "2023-03", "test", "rmse", 99.0),
        ("a", aggregate.CAMPANA_SERIES, "2023-01", "valid", "rmse", 1.0),
    ]

    wide = windows.serie_por_ventana(_long(filas), "rmse", SERIE)

    assert list(wide.index) == ["2023-01", "2023-02"]
    assert list(wide.columns) == ["a", "b"]
    assert wide.loc["2023-01", "a"] == pytest.approx(5.0)
    assert wide.loc["2023-02", "b"] == pytest.approx(9.0)
    assert pd.isna(wide.loc["2023-01", "b"])
    assert len(wide) == 2


def test_promedio_por_ventana():
    filas = [
        ("a", aggregate.CAMPANA_SERIES, ventana, "valid", "rmse", valor)
        for ventana, valor in (("2023-01", 2.0), ("2023-02", 4.0))
    ]

    wide = windows.serie_por_ventana(_long(filas), "rmse")

    assert wide.loc["2023-01", "a"] == pytest.approx(2.0)
    assert wide.loc["2023-02", "a"] == pytest.approx(4.0)


def test_gec_spans_marca_abril_a_septiembre():
    spans = windows.gec_spans(["2023-03", "2023-04", "2023-05", "2023-10", "2024-08"])

    assert spans == [("2023-04", "2023-05"), ("2024-08", "2024-08")]


def test_gec_spans_con_las_36_ventanas():
    assert windows.gec_spans() == [
        ("2023-04", "2023-09"),
        ("2024-04", "2024-09"),
        ("2025-04", "2025-09"),
    ]


def test_gec_spans_acepta_un_index():
    assert windows.gec_spans(pd.Index(["2023-04", "2023-10"])) == [
        ("2023-04", "2023-04")
    ]


def test_mayor_error_ordena_de_mayor_a_menor():
    filas = [
        ("a", SERIE, ventana, "valid", "rmse", valor)
        for ventana, valor in (("2023-01", 5.0), ("2023-02", 9.0), ("2023-03", 7.0))
    ]

    out = windows.mayor_error(_long(filas), "rmse", SERIE, top=2)

    assert list(out["ventana"]) == ["2023-02", "2023-03"]
    assert list(out["valor"]) == [9.0, 7.0]


def test_mayor_error_en_sesgo_usa_valor_absoluto():
    filas = [
        ("a", SERIE, ventana, "valid", "sesgo", valor)
        for ventana, valor in (("2023-01", -10.0), ("2023-02", 3.0), ("2023-03", 12.0))
    ]

    out = windows.mayor_error(_long(filas), "sesgo", SERIE, top=3)

    assert list(out["ventana"]) == ["2023-03", "2023-01", "2023-02"]
    assert list(out["valor"]) == [12.0, -10.0, 3.0]


def test_mayor_error_por_campana():
    filas = [
        ("a", SERIE, ventana, "valid", "rmse", valor)
        for ventana, valor in (("2023-01", 1.0), ("2023-02", 8.0))
    ]
    filas += [
        ("b", SERIE, ventana, "valid", "rmse", valor)
        for ventana, valor in (("2023-01", 4.0), ("2023-02", 2.0))
    ]

    out = windows.mayor_error(_long(filas), "rmse", SERIE, top=1)

    assert list(out["campana"]) == ["a", "b"]
    assert list(out["ventana"]) == ["2023-02", "2023-01"]
