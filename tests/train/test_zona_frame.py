"""Tests del frame multiserie (`sinca.train.zona_frame`, design 2 y 3)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sinca.train import partition, zona_frame

TZ = "America/Santiago"


def _index(hours: int = 10, start: str = "2025-05-10 00:00") -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start, tz=TZ), periods=hours, freq="h")


def _series(valores: list[float], index: pd.DatetimeIndex | None = None) -> pd.Series:
    index = _index() if index is None else index
    return pd.Series(np.asarray(valores, dtype=float), index=index)


def test_hueco_corto_interpolado_con_mascara_y_target_intacto():
    valores = [1.0, 2.0, 3.0, np.nan, np.nan, np.nan, 7.0, 8.0, 9.0, 10.0]
    target = [0.5, 0.5, 0.5, np.nan, np.nan, np.nan, 0.7, 0.7, 0.7, 0.7]
    frame = zona_frame.build({"pm25-plc2": _series(valores)}, {"pm25-plc2": _series(target)})

    values = frame.values["pm25-plc2"]
    assert values.iloc[3:6].tolist() == [4.0, 5.0, 6.0]
    assert frame.observado["pm25-plc2"].iloc[3:6].tolist() == [False, False, False]
    assert frame.observado["pm25-plc2"].iloc[[0, 2, 6]].all()
    # El target no se toca.
    assert frame.targets["pm25-plc2"].iloc[3:6].isna().all()
    assert frame.targets["pm25-plc2"].iloc[6] == 0.7


def test_hueco_largo_sin_interpolar():
    valores = [1.0, 2.0, np.nan, np.nan, np.nan, np.nan, np.nan, 8.0, 9.0, 10.0]
    frame = zona_frame.build({"pm25-plc2": _series(valores)}, {"pm25-plc2": _series([0.0] * 10)})

    assert frame.values["pm25-plc2"].iloc[2:7].isna().all()
    assert frame.observado["pm25-plc2"].iloc[2:7].sum() == 0


def test_hueco_en_el_borde_sin_interpolar():
    valores = [np.nan, np.nan, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, np.nan, np.nan]
    frame = zona_frame.build({"pm25-plc2": _series(valores)}, {"pm25-plc2": _series([0.0] * 10)})

    assert frame.values["pm25-plc2"].iloc[:2].isna().all()
    assert frame.values["pm25-plc2"].iloc[-2:].isna().all()


def test_hueco_de_cuatro_horas_se_interpola():
    valores = [0.0, 1.0, np.nan, np.nan, np.nan, np.nan, 6.0, 7.0, 8.0, 9.0]
    frame = zona_frame.build({"pm25-plc2": _series(valores)}, {"pm25-plc2": _series([0.0] * 10)})

    assert frame.values["pm25-plc2"].iloc[2:6].tolist() == [2.0, 3.0, 4.0, 5.0]


def test_grilla_comun_union_de_series():
    index = _index()
    frame = zona_frame.build(
        {
            "pm25-plc2": _series([1.0] * 5 + [np.nan] * 5),
            "pm10-plc2": pd.Series([2.0] * 10, index=index),
        },
        {
            "pm25-plc2": _series([1.0] * 5 + [np.nan] * 5),
            "pm10-plc2": pd.Series([2.0] * 10, index=index),
        },
    )

    assert len(frame.index) == 10
    assert frame.slugs == ("pm25-plc2", "pm10-plc2")
    # El borde de `pm25-plc2` queda en NaN y no se interpola.
    assert frame.values["pm25-plc2"].iloc[5:].isna().all()


def test_valor_real_donde_falta_el_target(sinca, open_meteo, feriados):
    """Un hueco futuro anula el target 24 h antes, pero el valor es real."""
    frame = zona_frame.from_validated(
        sinca, open_meteo, feriados, slugs=("pm25-nie",)
    )

    assert frame.targets["pm25-nie"].iloc[80] != frame.targets["pm25-nie"].iloc[80]  # NaN
    assert frame.observado["pm25-nie"].iloc[80]
    assert not np.isnan(frame.values["pm25-nie"].iloc[80])


# --- Z-score por ventana ------------------------------------------------------
def _long_frame(dias: int = 800) -> zona_frame.ZonaFrame:
    """Frame horario desde 2021-01-01 que cubre el train de 2023-01."""
    index = pd.date_range(pd.Timestamp("2021-01-01", tz=TZ), periods=dias * 24, freq="h")
    horas = np.arange(len(index), dtype=float)
    valores = 10.0 + 4.0 * np.sin(2 * np.pi * horas / 24.0)
    serie = pd.Series(valores, index=index)
    return zona_frame.build({"pm25-plc2": serie}, {"pm25-plc2": serie})


def test_valid_no_cambia_la_media_ni_la_desviacion():
    base = _long_frame()
    otro = zona_frame.ZonaFrame(
        values=base.values.copy(),
        observado=base.observado.copy(),
        targets=base.targets.copy(),
    )
    ini, fin = partition.window_ranges("2023-01")["valid"]
    mask = (otro.index >= ini) & (otro.index <= fin)
    otro.values.loc[mask, "pm25-plc2"] = 999.0

    media_a, desv_a = zona_frame.window_stats(base, "2023-01")
    media_b, desv_b = zona_frame.window_stats(otro, "2023-01")

    assert np.isclose(media_a["pm25-plc2"], media_b["pm25-plc2"])
    assert np.isclose(desv_a["pm25-plc2"], desv_b["pm25-plc2"])
    assert np.isclose(media_a["pm25-plc2"], 10.0, atol=0.1)


def test_solo_cuentan_los_observados_del_train():
    base = _long_frame()
    otro = zona_frame.ZonaFrame(
        values=base.values.copy(),
        observado=base.observado.copy(),
        targets=base.targets.copy(),
    )
    ini, fin = partition.window_ranges("2023-01")["train"]
    mask = (otro.index >= ini) & (otro.index <= fin)
    # Interpolados y huecos no mueven la media; solo los observados.
    otro.values.loc[mask, "pm25-plc2"] = 50.0
    otro.observado.loc[mask, "pm25-plc2"] = False

    media_a, _ = zona_frame.window_stats(base, "2023-01")
    media_b, _ = zona_frame.window_stats(otro, "2023-01")
    assert not np.isclose(media_a["pm25-plc2"], media_b["pm25-plc2"])


def test_las_37_ventanas_salen_de_la_particion():
    stats = zona_frame.window_stats_all(_long_frame())

    assert len(stats) == 37
    assert list(stats) == [*partition.windows(), partition.TEST_WINDOW]


def test_desviacion_cero_usa_uno():
    valores = [5.0] * 30
    index = _index(30)
    frame = zona_frame.build({"s": _series(valores, index)}, {"s": _series(valores, index)})
    ini, fin = frame.index[0], frame.index[-2]

    media, desv = zona_frame.stats(frame, ini, fin)
    assert desv["s"] == 1.0
    normalizado = zona_frame.standardize(frame.values, media, desv)
    assert normalizado["s"].iloc[0] == 0.0


# --- Entradas del DMDc (design 1, 2 y 3) -------------------------------------
def _entradas_frame(horas: int = 10) -> zona_frame.ZonaFrame:
    index = _index(horas)
    valores = [1.0 + i for i in range(horas)]
    frame = zona_frame.build(
        {"s": _series(valores, index)},
        {"s": _series([0.0] * horas, index)},
        meteo={"Nielol|temp": _series(valores, index)},
        feriado_dates=set(),
        calendario=True,
    )
    return frame


def test_meteo_hueco_de_3_horas_se_interpola_y_de_5_no():
    valores = [1.0, 2.0, np.nan, np.nan, np.nan, 6.0, 7.0, 8.0, 9.0, 10.0]
    frame = zona_frame.build(
        {"s": _series([1.0] * 10)},
        {"s": _series([0.0] * 10)},
        meteo={"Nielol|temp": _series(valores)},
    )
    assert frame.meteo["Nielol|temp"].iloc[2:5].tolist() == [3.0, 4.0, 5.0]
    assert frame.meteo_observado["Nielol|temp"].iloc[2:5].sum() == 0

    largo = [1.0, 2.0, np.nan, np.nan, np.nan, np.nan, np.nan, 8.0, 9.0, 10.0]
    frame = zona_frame.build(
        {"s": _series([1.0] * 10)},
        {"s": _series([0.0] * 10)},
        meteo={"Nielol|temp": _series(largo)},
    )
    assert frame.meteo["Nielol|temp"].iloc[2:7].isna().all()


def _long_frame_entradas(dias: int = 800) -> zona_frame.ZonaFrame:
    """Frame de 800 dias con meteo y calendario (cubre el train de 2023-01)."""
    index = pd.date_range(pd.Timestamp("2021-01-01", tz=TZ), periods=dias * 24, freq="h")
    horas = np.arange(len(index), dtype=float)
    serie = pd.Series(10.0 + 4.0 * np.sin(2 * np.pi * horas / 24.0), index=index)
    meteo = pd.Series(5.0 + 2.0 * np.cos(2 * np.pi * horas / 24.0), index=index)
    return zona_frame.build(
        {"pm25-plc2": serie},
        {"pm25-plc2": serie},
        meteo={"Nielol|temp": meteo},
        calendario=True,
    )


def test_valid_no_cambia_media_ni_desviacion_de_meteo_ni_control():
    base = _long_frame_entradas()
    otro = zona_frame.ZonaFrame(
        values=base.values.copy(),
        observado=base.observado.copy(),
        targets=base.targets.copy(),
        meteo=base.meteo.copy(),
        meteo_observado=base.meteo_observado.copy(),
        calendario=base.calendario.copy(),
    )
    ini, fin = partition.window_ranges("2023-01")["valid"]
    mask = (base.index >= ini) & (base.index <= fin)
    otro.meteo.loc[mask] = 999.0
    c_mask = (base.calendario.index >= ini) & (base.calendario.index <= fin)
    otro.calendario.loc[c_mask] = 999.0

    a = zona_frame.ventana_data(base, "2023-01")
    b = zona_frame.ventana_data(otro, "2023-01")

    assert np.allclose(a.meteo_media, b.meteo_media)
    assert np.allclose(a.meteo_desv, b.meteo_desv)
    assert np.allclose(a.c_media, b.c_media)
    assert np.allclose(a.c_desv, b.c_desv)


def test_control_cubre_la_ultima_hora_con_target_mas_23():
    frame = _long_frame_entradas()
    ventana = zona_frame.ventana_data(frame, "2023-01")
    ultima = int(np.argwhere(np.isfinite(ventana.target))[-1, 0])

    assert ventana.c.shape == (len(frame.index) + zona_frame.CONTROL_EXTRA_HOURS, 6)
    assert np.isfinite(ventana.c[ultima + zona_frame.CONTROL_EXTRA_HOURS]).all()


def test_ventana_sin_entradas_es_la_de_009():
    frame = _long_frame_entradas()
    sin = zona_frame.ZonaFrame(
        values=frame.values, observado=frame.observado, targets=frame.targets
    )
    ventana = zona_frame.ventana_data(sin, "2023-01")

    media, desv = zona_frame.window_stats(sin, "2023-01")
    assert np.allclose(ventana.z, zona_frame.standardize(sin.values, media, desv).to_numpy())
    assert ventana.meteo is None and ventana.c is None
    assert ventana.z.shape[0] == len(frame.index)
    assert set(ventana.tramos) == {"train", "valid"}


def test_from_validated_con_entradas_arma_meteo_y_control(sinca, open_meteo, feriados):
    frame = zona_frame.from_validated(
        sinca,
        open_meteo,
        feriados,
        slugs=("pm25-nie", "pm10-nie", "pm25-enc", "pm10-enc"),
        entradas=("meteo", "calendario"),
    )

    assert "Nielol|temp" in frame.meteo.columns
    assert "Las Encinas|temp" in frame.meteo.columns
    # Las Encinas no publica `glob`: la regla B la excluye.
    assert "Las Encinas|glob" not in frame.meteo.columns
    assert frame.calendario.shape[0] == len(frame.index) + zona_frame.CONTROL_EXTRA_HOURS
