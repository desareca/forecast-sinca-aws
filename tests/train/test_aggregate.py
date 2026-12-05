"""Tests de `sinca.train.aggregate` con metricas y predicciones sinteticas."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.train import aggregate
from sinca.train.config import ALL_SERIES

TZ = "America/Santiago"
CAMPANA = "test-20260101-0000"


def _doc(rows: list[tuple[str, str, float, int]], metrica: str = "rmse") -> dict:
    return {
        "campana": CAMPANA,
        "serie": "x",
        "metricas": [
            {"ventana": ventana, "tramo": tramo, "metrica": metrica, "valor": valor, "n": n}
            for ventana, tramo, valor, n in rows
        ],
    }


def _find(rows, serie, ventana, tramo, metrica):
    matches = [
        row
        for row in rows
        if row["serie"] == serie
        and row["ventana"] == ventana
        and row["tramo"] == tramo
        and row["metrica"] == metrica
    ]
    return matches[0] if matches else None


def _predictions(
    y_true: float,
    y_pred: float,
    timestamps,
    ventana: str = "test",
    tramo: str = "test",
) -> dict:
    """Una prediccion identica para las 6 series, con su contaminante."""
    result = {}
    for serie in ALL_SERIES:
        frame = pd.DataFrame(
            {
                "ventana": ventana,
                "tramo": tramo,
                "timestamp": timestamps,
                "y_true": y_true,
                "y_pred": y_pred,
            }
        )
        pollutant = "pm25" if serie.startswith("pm25") else "pm10"
        result[serie] = (frame, pollutant)
    return result


def _combine(*sets) -> dict:
    """Une predicciones de varios tramos por serie."""
    result = {}
    for serie in ALL_SERIES:
        frames = [item[serie][0] for item in sets if serie in item]
        result[serie] = (pd.concat(frames, ignore_index=True), sets[0][serie][1])
    return result


# --- Resumenes por serie -----------------------------------------------------
def test_series_rows_calcula_media_y_sd():
    doc = _doc(
        [
            ("2023-01", "train", 1.0, 5),
            ("2023-02", "train", 2.0, 5),
            ("2023-03", "train", 3.0, 5),
            ("2023-01", "valid", 4.0, 2),
            ("2023-02", "valid", 6.0, 2),
            ("test", "test", 9.0, 1),
        ]
    )

    rows = aggregate.series_rows(CAMPANA, "pm25-plc2", doc)

    media = _find(rows, "pm25-plc2", "media", "train", "rmse")
    sd = _find(rows, "pm25-plc2", "sd", "train", "rmse")
    assert media["valor"] == 2.0 and media["n"] == 3
    assert sd["valor"] == 1.0 and sd["n"] == 3

    media_valid = _find(rows, "pm25-plc2", "media", "valid", "rmse")
    assert media_valid["valor"] == 5.0
    assert _find(rows, "pm25-plc2", "sd", "valid", "rmse")["n"] == 2

    test = _find(rows, "pm25-plc2", "test", "test", "rmse")
    assert test["valor"] == 9.0
    assert _find(rows, "pm25-plc2", "media", "test", "rmse") is None


def test_campana_promedia_las_6_series():
    runs = {}
    for index, serie in enumerate(ALL_SERIES):
        runs[serie] = aggregate.RunData(
            metricas=_doc(
                [
                    ("2023-01", "valid", 10.0 + index, 1),
                    ("2023-02", "valid", 20.0 + index, 1),
                    ("test", "test", 30.0 + index, 1),
                ],
                metrica="rmse_pond",
            )
        )

    result = aggregate.build(CAMPANA, runs)
    rows = result.tabla.to_dict("records")

    assert result.incompleta is None
    window = _find(rows, aggregate.CAMPANA_SERIES, "2023-01", "valid", "rmse_pond")
    assert window["valor"] == pytest.approx(12.5)
    media = _find(rows, aggregate.CAMPANA_SERIES, "media", "valid", "rmse_pond")
    assert media["valor"] == pytest.approx(17.5) and media["n"] == 2
    test = _find(rows, aggregate.CAMPANA_SERIES, "media", "test", "rmse_pond")
    assert test["valor"] == pytest.approx(32.5) and test["n"] == 6


def test_corrida_faltante_omite_campana_e_icap():
    runs = {}
    for index, serie in enumerate(ALL_SERIES[:-1]):
        runs[serie] = aggregate.RunData(
            metricas=_doc([("2023-01", "valid", 10.0 + index, 1)])
        )

    result = aggregate.build(CAMPANA, runs)
    rows = result.tabla.to_dict("records")

    assert ALL_SERIES[-1] in result.incompleta
    assert not [row for row in rows if row["serie"] == aggregate.CAMPANA_SERIES]
    assert not [row for row in rows if row["serie"] == aggregate.ICAP_SERIES]
    assert _find(rows, ALL_SERIES[0], "2023-01", "valid", "rmse") is not None
    assert result.sin_icap is None


def test_media_de_picos_ignora_ventanas_sin_picos():
    """Solo 10 de las 36 ventanas tienen picos: la media es de esas 10."""
    from sinca.train.partition import windows

    names = windows()
    rows_in = [(name, "valid", 10.0, 4) for name in names[:10]]
    rows_none = [(name, "valid", None, 0) for name in names[10:]]
    doc = _doc(rows_in + rows_none, metrica="rmse_picos")

    rows = aggregate.series_rows(CAMPANA, "pm25-plc2", doc)

    media = _find(rows, "pm25-plc2", "media", "valid", "rmse_picos")
    assert media["valor"] == 10.0 and media["n"] == 10
    sd = _find(rows, "pm25-plc2", "sd", "valid", "rmse_picos")
    assert sd["valor"] == 0.0 and sd["n"] == 10


def test_campana_de_picos_exige_las_6_series_en_la_ventana():
    runs = {}
    for index, serie in enumerate(ALL_SERIES):
        media = None if serie == ALL_SERIES[-1] else 5.0
        runs[serie] = aggregate.RunData(
            metricas=_doc([("2023-01", "valid", media, 0)], metrica="rmse_picos")
        )

    result = aggregate.build(CAMPANA, runs)
    rows = result.tabla.to_dict("records")

    assert result.incompleta is None
    assert _find(rows, aggregate.CAMPANA_SERIES, "2023-01", "valid", "rmse_picos") is None
    assert _find(rows, aggregate.CAMPANA_SERIES, "media", "valid", "rmse_picos") is None


# --- ICAP_zona ---------------------------------------------------------------
def _icap(rows, ventana, tramo, metrica):
    return _find(rows, aggregate.ICAP_SERIES, ventana, tramo, metrica)


def test_icap_rmse_horario_y_agregados_de_valid():
    stamps = pd.to_datetime(["2023-01-10 10:00", "2023-01-10 11:00"]).tz_localize(TZ)
    valid = _predictions(200.0, 200.0, stamps, ventana="2023-01", tramo="valid")
    test = _predictions(
        200.0,
        10.0,
        pd.to_datetime(["2026-02-10 12:00"]).tz_localize(TZ),
    )

    rows = aggregate.icap_rows(CAMPANA, _combine(valid, test))
    rows = [row for row in rows if row["metrica"] == "rmse"]

    window = _icap(rows, "2023-01", "valid", "rmse")
    assert window["valor"] == 0.0 and window["n"] == 2
    media = _icap(rows, "media", "valid", "rmse")
    assert media["valor"] == 0.0 and media["n"] == 1
    # 200 ug/m3 -> ICAP 500; 10 ug/m3 -> ICAP 20: rmse horario de 480.
    test_row = _icap(rows, "test", "test", "rmse")
    assert test_row["valor"] == pytest.approx(480.0)


def test_icap_episodio_acertado():
    stamps = pd.to_datetime(["2026-02-10 23:00"]).tz_localize(TZ)
    rows = aggregate.icap_rows(CAMPANA, _predictions(200.0, 200.0, stamps))

    recall = _icap(rows, "test", "test", "recall")
    precision = _icap(rows, "test", "test", "precision")
    assert recall["valor"] == 1.0 and recall["n"] == 1
    assert precision["valor"] == 1.0 and precision["n"] == 1


def test_icap_falso_positivo():
    stamps = pd.to_datetime(["2026-02-10 23:00"]).tz_localize(TZ)
    rows = aggregate.icap_rows(CAMPANA, _predictions(10.0, 200.0, stamps))

    assert _icap(rows, "test", "test", "recall") is None
    precision = _icap(rows, "test", "test", "precision")
    assert precision["valor"] == 0.0 and precision["n"] == 1


def test_icap_falso_negativo():
    stamps = pd.to_datetime(["2026-02-10 23:00"]).tz_localize(TZ)
    rows = aggregate.icap_rows(CAMPANA, _predictions(200.0, 10.0, stamps))

    recall = _icap(rows, "test", "test", "recall")
    assert recall["valor"] == 0.0 and recall["n"] == 1
    assert _icap(rows, "test", "test", "precision") is None


def test_icap_sin_episodios_no_escribe_filas():
    stamps = pd.to_datetime(["2026-02-10 23:00"]).tz_localize(TZ)
    rows = aggregate.icap_rows(CAMPANA, _predictions(10.0, 10.0, stamps))

    assert not [row for row in rows if row["metrica"] in ("recall", "precision")]


def test_icap_recorta_ref_del_test():
    stamps = pd.to_datetime(["2026-08-10 23:00"]).tz_localize(TZ)
    rows = aggregate.icap_rows(CAMPANA, _predictions(200.0, 200.0, stamps))

    rmse = _icap(rows, "test", "ref", "rmse")
    assert rmse["valor"] == 0.0 and rmse["n"] == 1
    ref_recall = _icap(rows, "test", "ref", "recall")
    assert ref_recall["valor"] == 1.0


def test_icap_exige_las_6_series_completas():
    stamps = pd.to_datetime(["2026-02-10 23:00"]).tz_localize(TZ)
    per_serie = _predictions(200.0, 200.0, stamps)
    per_serie.pop(ALL_SERIES[0])

    assert aggregate.icap_rows(CAMPANA, per_serie) == []
    assert aggregate.zone_frame(per_serie).empty


def test_icap_hora_de_la_fila_cubre_el_dia():
    """Solo la fila de las 23:00 cuenta como dia; 22:00 es solo una hora."""
    stamps = pd.to_datetime(["2026-02-10 22:00", "2026-02-10 23:00"]).tz_localize(TZ)
    rows = aggregate.icap_rows(CAMPANA, _predictions(200.0, 200.0, stamps))

    assert _icap(rows, "test", "test", "recall")["n"] == 1
    assert _icap(rows, "test", "test", "precision")["n"] == 1
    assert _icap(rows, "test", "test", "rmse")["n"] == 2


def test_icap_matriz_de_confusion_de_10_dias():
    """3 tp, 1 fn, 2 fp y 4 tn: accuracy 0.7, recall 0.75, precision 0.6, f1 0.667."""
    dias = pd.date_range("2026-02-10 23:00", periods=10, freq="D").tz_localize(TZ)
    real = [200.0] * 4 + [10.0] * 6
    pred = [200.0] * 3 + [10.0, 200.0, 200.0] + [10.0] * 4
    per_serie = {}
    for serie in ALL_SERIES:
        frame = pd.DataFrame(
            {
                "ventana": "test",
                "tramo": "test",
                "timestamp": dias,
                "y_true": real,
                "y_pred": pred,
            }
        )
        pollutant = "pm25" if serie.startswith("pm25") else "pm10"
        per_serie[serie] = (frame, pollutant)

    rows = aggregate.icap_rows(CAMPANA, per_serie)

    assert _icap(rows, "test", "test", "tp")["valor"] == 3
    assert _icap(rows, "test", "test", "fn")["valor"] == 1
    assert _icap(rows, "test", "test", "fp")["valor"] == 2
    assert _icap(rows, "test", "test", "tn")["valor"] == 4
    for metrica in ("tp", "fp", "fn", "tn", "accuracy"):
        assert _icap(rows, "test", "test", metrica)["n"] == 10
    rec = _icap(rows, "test", "test", "recall")
    assert rec["valor"] == pytest.approx(0.75) and rec["n"] == 4
    pre = _icap(rows, "test", "test", "precision")
    assert pre["valor"] == pytest.approx(0.6) and pre["n"] == 5
    f1 = _icap(rows, "test", "test", "f1")
    assert f1["valor"] == pytest.approx(2 * 3 / (2 * 3 + 2 + 1), abs=1e-3)
    assert f1["n"] == 9
    assert _icap(rows, "test", "test", "accuracy")["valor"] == pytest.approx(0.7)


def test_episode_counts_conoce_la_matriz_y_la_hora_de_corte():
    """3 tp, 1 fn, 2 fp, 4 tn; solo la fila de las 23:00 locales es dia."""
    dias = pd.date_range("2026-02-10 23:00", periods=10, freq="D").tz_localize(TZ)
    real = [200.0] * 4 + [10.0] * 6
    pred = [200.0] * 3 + [10.0, 200.0, 200.0] + [10.0] * 4
    block = pd.DataFrame({"timestamp": dias, "y_true": real, "y_pred": pred})

    assert aggregate.episode_counts(block) == (3, 2, 1, 4)

    # Una fila a las 22:00 no cuenta como dia; la de las 23:00 si.
    horas = pd.to_datetime(["2026-02-10 22:00", "2026-02-10 23:00"]).tz_localize(TZ)
    solo_horas = pd.DataFrame(
        {"timestamp": horas, "y_true": [200.0, 200.0], "y_pred": [200.0, 10.0]}
    )
    assert aggregate.episode_counts(solo_horas) == (0, 0, 1, 0)


def test_episode_counts_sin_dias_es_cero():
    assert aggregate.episode_counts(pd.DataFrame()) == (0, 0, 0, 0)
    vacio = pd.DataFrame(
        {"timestamp": pd.to_datetime([]).tz_localize(TZ), "y_true": [], "y_pred": []}
    )
    assert aggregate.episode_counts(vacio) == (0, 0, 0, 0)


def test_episode_rows_usa_episode_counts_y_no_cambia_su_salida():
    dias = pd.date_range("2026-02-10 23:00", periods=3, freq="D").tz_localize(TZ)
    block = pd.DataFrame(
        {"timestamp": dias, "y_true": [200.0, 200.0, 10.0], "y_pred": [200.0, 10.0, 10.0]}
    )

    rows = aggregate.episode_rows(CAMPANA, block, "test", "test")
    por_metrica = {row["metrica"]: row for row in rows}

    assert (por_metrica["tp"]["valor"], por_metrica["fn"]["valor"]) == (1, 1)
    assert (por_metrica["fp"]["valor"], por_metrica["tn"]["valor"]) == (0, 1)
    assert all(row["n"] == 3 for row in rows if row["metrica"] in ("tp", "fp", "fn", "tn"))


def test_icap_f1_sin_denominador_no_se_escribe():
    stamps = pd.to_datetime(["2026-02-10 23:00"]).tz_localize(TZ)
    rows = aggregate.icap_rows(CAMPANA, _predictions(10.0, 10.0, stamps))

    assert _icap(rows, "test", "test", "f1") is None
    assert _icap(rows, "test", "test", "tp")["n"] == 1
    assert _icap(rows, "test", "test", "accuracy")["valor"] == 1.0
    assert _icap(rows, "test", "test", "tn")["valor"] == 1
