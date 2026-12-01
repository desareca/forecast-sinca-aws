"""Tests de `dashboard/calc/meteo.py` (design 4)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sinca.dashboard.calc.meteo import (
    completo_mask,
    con_imputacion,
    huecos_meteo,
    mp_mask,
    por_serie_ventana,
    por_ventana,
    resumen_huecos,
)
from sinca.features.imputacion import imputar_meteo
from sinca.train import dmd, partition, zona_frame

TZ = "America/Santiago"

INDEX = pd.date_range(
    pd.Timestamp("2022-12-01 00:00", tz=TZ),
    pd.Timestamp("2023-02-01 00:00", tz=TZ),
    freq="h",
)


def _con_huecos(index: pd.DatetimeIndex, holes=()) -> pd.Series:
    serie = pd.Series(1.0, index=index, dtype=float)
    for start, periods in holes:
        pos = index.get_loc(pd.Timestamp(start, tz=TZ))
        serie.iloc[pos : pos + periods] = np.nan
    return serie


def _zona(
    index: pd.DatetimeIndex,
    meteo: dict[str, pd.Series],
    values: dict[str, pd.Series] | None = None,
) -> zona_frame.ZonaFrame:
    if values is None:
        values = {"pm25": pd.Series(1.0, index=index)}
    targets = {name: pd.Series(1.0, index=index) for name in values}
    return zona_frame.build(values, targets, meteo=meteo)


def _horas(start: str, periods: int) -> list[pd.Timestamp]:
    index = pd.date_range(pd.Timestamp(start, tz=TZ), periods=periods, freq="h")
    return index.tolist()


def _meteo_sinca(
    start: str,
    end: str,
    estacion: str = "Nielol",
    missing=(),
    columnas=("temp",),
) -> pd.DataFrame:
    index = pd.date_range(pd.Timestamp(start, tz=TZ), pd.Timestamp(end, tz=TZ), freq="h")
    df = pd.DataFrame({"estacion": estacion, "timestamp": index})
    for columna in columnas:
        df[columna] = 10.0
    return df[~df["timestamp"].isin(list(missing))].reset_index(drop=True)


def test_huecos_de_4_horas_no_aparecen_y_de_5_si():
    missing = _horas("2025-01-10 10:00", 4) + _horas("2025-01-20 08:00", 5)
    df = _meteo_sinca("2025-01-01 00:00", "2025-01-31 23:00", missing=missing)
    span = (df["timestamp"].min(), df["timestamp"].max())

    huecos = huecos_meteo(df, span)

    assert len(huecos) == 1
    hueco = huecos.iloc[0]
    assert hueco["serie"] == "Nielol|temp"
    assert hueco["inicio"] == pd.Timestamp("2025-01-20 08:00", tz=TZ)
    assert hueco["fin"] == pd.Timestamp("2025-01-20 12:00", tz=TZ)
    assert hueco["horas"] == 5


def test_resumen_series_sin_huecos_en_cero():
    df = _meteo_sinca(
        "2025-01-01 00:00",
        "2025-01-31 23:00",
        columnas=("temp", "rhum"),
    )
    df.loc[df["timestamp"].isin(_horas("2025-01-20 08:00", 5)), "temp"] = float("nan")
    span = (df["timestamp"].min(), df["timestamp"].max())
    huecos = huecos_meteo(df, span)

    resumen = resumen_huecos(huecos, ["Nielol|temp", "Nielol|rhum"])

    con_hueco = resumen.set_index("serie").loc["Nielol|temp"]
    sin_hueco = resumen.set_index("serie").loc["Nielol|rhum"]
    assert con_hueco["n_huecos"] == 1
    assert con_hueco["horas_en_huecos"] == 5
    assert con_hueco["hueco_max_horas"] == 5
    assert sin_hueco["n_huecos"] == 0
    assert sin_hueco["horas_en_huecos"] == 0
    assert sin_hueco["hueco_max_horas"] == 0


def test_serie_sin_datos_no_rompe():
    df = _meteo_sinca(
        "2025-01-01 00:00", "2025-01-31 23:00", estacion="Las Encinas", columnas=("temp",)
    )
    df["temp"] = float("nan")
    span = (df["timestamp"].min(), df["timestamp"].max())

    huecos = huecos_meteo(df, span)
    resumen = resumen_huecos(huecos, ["Las Encinas|temp"])

    assert huecos.empty
    assert resumen.iloc[0]["n_huecos"] == 0


def _incompletas(mask: pd.Series) -> int:
    medido = mask.loc[pd.Timestamp("2022-12-02 00:00", tz=TZ) :]
    return int((~medido).sum())


def test_hueco_de_4_horas_no_deja_horas_incompletas():
    frame = _zona(INDEX, {"Nielol|temp": _con_huecos(INDEX, [("2023-01-10 10:00", 4)])})

    mask = completo_mask(frame.meteo, ["Nielol|temp"])

    assert _incompletas(mask) == 0


def test_hueco_de_5_horas_deja_28_horas_incompletas():
    frame = _zona(INDEX, {"Nielol|temp": _con_huecos(INDEX, [("2023-01-10 10:00", 5)])})

    mask = completo_mask(frame.meteo, ["Nielol|temp"])

    assert _incompletas(mask) == 28


def test_conjunto_es_y_y_quitar_una_serie_no_baja_el_pct():
    frame = _zona(
        INDEX,
        {
            "A|temp": _con_huecos(INDEX, [("2023-01-10 10:00", 5)]),
            "B|temp": _con_huecos(INDEX, [("2023-01-20 10:00", 5)]),
        },
    )
    mask_a = completo_mask(frame.meteo, ["A|temp"])
    mask_b = completo_mask(frame.meteo, ["B|temp"])
    mask_conjunto = completo_mask(frame.meteo, ["A|temp", "B|temp"])

    assert (mask_conjunto == (mask_a & mask_b)).all()
    solo_a = por_ventana(frame.meteo, ["A|temp"]).set_index("ventana").loc["2023-01", "pct"]
    ambas = (
        por_ventana(frame.meteo, ["A|temp", "B|temp"])
        .set_index("ventana")
        .loc["2023-01", "pct"]
    )
    assert ambas <= solo_a


def test_denominador_cuenta_las_horas_fuera_de_la_grilla():
    index = pd.date_range(
        pd.Timestamp("2023-01-05 00:00", tz=TZ),
        pd.Timestamp("2023-01-10 00:00", tz=TZ),
        freq="h",
    )
    frame = _zona(index, {"A|temp": pd.Series(1.0, index=index)})

    tabla = por_ventana(frame.meteo, ["A|temp"]).set_index("ventana")

    enero = tabla.loc["2023-01"]
    assert enero["horas"] == 744
    assert enero["completas"] < enero["horas"]
    assert enero["pct"] == enero["completas"] / 744
    febrero = tabla.loc["2023-02"]
    assert febrero["horas"] == 672
    assert febrero["completas"] == 0
    assert febrero["pct"] == 0.0


def test_37_ventanas_en_eval_y_en_train():
    frame = _zona(INDEX, {"A|temp": _con_huecos(INDEX)})
    esperadas = [*partition.windows(), partition.TEST_WINDOW]

    for tramo in ("eval", "train"):
        tabla = por_ventana(frame.meteo, ["A|temp"], tramo=tramo)
        assert len(tabla) == 37
        assert list(tabla["ventana"]) == esperadas

    matriz = por_serie_ventana(frame.meteo, ["A|temp"], tramo="eval")
    assert matriz.shape == (1, 37)


# --- MP (regla estricta de D28) ----------------------------------------------
def test_hueco_de_mp_de_5_horas_con_h48_deja_5_mas_47():
    values = {"pm25": _con_huecos(INDEX, [("2023-01-10 10:00", 5)])}
    frame = _zona(INDEX, {}, values=values)

    mask = mp_mask(frame.values, frame.observado, 48)
    medido = mask.loc[pd.Timestamp("2022-12-05 00:00", tz=TZ) :]

    assert int((~medido).sum()) == 5 + 47


def test_hueco_de_mp_de_4_horas_interpolado_no_es_usable():
    values = {"pm25": _con_huecos(INDEX, [("2023-01-10 10:00", 4)])}
    frame = _zona(INDEX, {}, values=values)

    mask = mp_mask(frame.values, frame.observado, 48)
    medido = mask.loc[pd.Timestamp("2022-12-05 00:00", tz=TZ) :]

    assert int((~medido).sum()) == 4


def test_una_serie_de_mp_no_observada_basta_para_descartar_la_hora():
    values = {
        "pm25": pd.Series(1.0, index=INDEX),
        "pm10": pd.Series(1.0, index=INDEX),
    }
    frame = _zona(INDEX, {}, values=values)
    observado = frame.observado.copy()
    momento = pd.Timestamp("2023-01-10 10:00", tz=TZ)
    observado.loc[momento, "pm25"] = False

    mask = mp_mask(frame.values, observado, 48)

    assert not mask.loc[momento]
    assert mask.loc[momento + pd.Timedelta(hours=48)]


def test_mp_mask_igual_a_state_mask_del_dmd():
    values = {
        "pm25": _con_huecos(INDEX, [("2023-01-10 10:00", 5)]),
        "pm10": _con_huecos(INDEX, [("2023-01-20 10:00", 4)]),
    }
    frame = _zona(INDEX, {}, values=values)
    h = 48

    observado = frame.observado.to_numpy(dtype=bool)
    estados = dmd.delay_states(frame.values.to_numpy(dtype=float), h)
    esperado = dmd.state_mask(estados, observado[h - 1 :])
    obtenido = mp_mask(frame.values, frame.observado, h).to_numpy()

    assert (obtenido[h - 1 :] == esperado).all()


def test_con_mp_el_pct_nunca_supera_al_de_solo_meteo():
    frame = _zona(
        INDEX,
        {"A|temp": _con_huecos(INDEX)},
        values={"pm25": _con_huecos(INDEX, [("2023-01-10 10:00", 5)])},
    )
    solo_meteo = por_ventana(frame.meteo, ["A|temp"]).set_index("ventana")["pct"]
    con_mp = por_ventana(
        frame.meteo, ["A|temp"], mp=(frame.values, frame.observado, 48)
    ).set_index("ventana")["pct"]

    assert (con_mp <= solo_meteo).all()
    assert con_mp.sum() < solo_meteo.sum()


def test_sin_mp_el_resultado_no_cambia():
    frame = _zona(INDEX, {"A|temp": _con_huecos(INDEX, [("2023-01-10 10:00", 5)])})

    assert por_ventana(frame.meteo, ["A|temp"]).equals(
        por_ventana(frame.meteo, ["A|temp"], mp=None)
    )


# --- Con imputación (design 14) ----------------------------------------------
def test_con_imputacion_columnas_y_sin_hueco_igual():
    series = {f"E{i}|temp": pd.Series(1.0, index=INDEX) for i in range(9)}
    frame = _zona(INDEX, series)
    imp = imputar_meteo(pd.DataFrame(series))

    relleno = con_imputacion(frame, imp)

    assert list(relleno.meteo.columns) == list(frame.meteo.columns)
    assert por_ventana(relleno.meteo, list(series)).equals(
        por_ventana(frame.meteo, list(series))
    )


def test_con_imputacion_con_hueco_de_10_horas_sube_o_igual_y_nunca_baja():
    serie = _con_huecos(INDEX, [("2023-01-10 10:00", 10)])
    frame = _zona(INDEX, {"Nielol|temp": serie})
    imp = imputar_meteo(pd.DataFrame({"Nielol|temp": serie}))
    assert int(imp.imputado.to_numpy().sum()) == 10

    relleno = con_imputacion(frame, imp)
    antes = por_ventana(frame.meteo, ["Nielol|temp"]).set_index("ventana")["pct"]
    despues = por_ventana(relleno.meteo, ["Nielol|temp"]).set_index("ventana")["pct"]

    assert (despues >= antes).all()
    assert despues.loc["2023-01"] > antes.loc["2023-01"]


def test_con_imputacion_sin_imputacion_devuelve_el_mismo_frame():
    frame = _zona(INDEX, {"A|temp": pd.Series(1.0, index=INDEX)})
    imp = imputar_meteo(pd.DataFrame())

    assert con_imputacion(frame, imp) is frame
