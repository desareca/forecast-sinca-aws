"""Tests del frame multiserie (`sinca.train.zona_frame`, design 2 y 3)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.train import config, data, entradas, partition, zona_frame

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


# --- Meteo fija, ancho e imputacion causal (Tramo 3b, D42) -------------------
def _sinca_tres(sinca: pd.DataFrame) -> pd.DataFrame:
    """Fixture con una tercera estacion (Padre Las Casas II)."""
    tercera = sinca[sinca["estacion"] == "Las Encinas"].copy()
    tercera["estacion"] = "Padre Las Casas II"
    return pd.concat([sinca, tercera], ignore_index=True)


def test_meteo_fijas_en_orden_y_ancho_sin_interpolar(sinca, open_meteo, feriados):
    frame = zona_frame.from_validated(
        _sinca_tres(sinca), open_meteo, feriados, entradas=("meteo",)
    )

    assert list(frame.meteo.columns) == [f"{e}|{v}" for e, v in entradas.SERIES_METEO]
    assert list(frame.meteo_ancho.columns) == [
        f"{estacion}|{variable}"
        for estacion in ("Padre Las Casas II", "Nielol", "Las Encinas")
        for variable in ("pres", "temp", "wspd")
    ]
    # El hueco de 3 h de Nielol se interpola en `meteo` y queda en NaN en el ancho.
    assert frame.meteo["Nielol|temp"].iloc[100:103].notna().all()
    assert frame.meteo_ancho["Nielol|temp"].iloc[100:103].isna().all()


def test_regla_b_mantiene_las_series_de_antes(sinca, open_meteo, feriados):
    slugs = ("pm25-nie", "pm10-nie", "pm25-enc", "pm10-enc")
    frames = {
        slug: data.series_frame(sinca, open_meteo, feriados, *config.SERIES[slug])
        for slug in slugs
    }
    esperadas = [f"{e}|{v}" for e, v in entradas.series_meteo(frames)]

    frame = zona_frame.from_validated(
        sinca,
        open_meteo,
        feriados,
        slugs=slugs,
        entradas=("meteo",),
        series_meteo="regla_b",
    )

    assert list(frame.meteo.columns) == esperadas


def test_series_meteo_desconocida_falla(sinca, open_meteo, feriados):
    import pytest

    with pytest.raises(ValueError, match="series_meteo"):
        zona_frame.from_validated(
            sinca, open_meteo, feriados, entradas=("meteo",), series_meteo="otra"
        )


def _frame_imputacion(
    start: int,
    largo: int,
    vecina_faltante: tuple[int, int] | None = None,
    cerrar_alterado: bool = False,
) -> tuple[zona_frame.ZonaFrame, np.ndarray, np.ndarray]:
    """Frame de 800 dias con `Nielol|temp = 2*vecina + 1` y un hueco."""
    index = pd.date_range(
        pd.Timestamp("2021-01-01", tz=TZ), periods=800 * 24, freq="h"
    )
    horas = np.arange(len(index), dtype=float)
    ciclo = 10.0 + 3.0 * np.sin(2 * np.pi * horas / 24.0)
    serie = 2.0 * ciclo + 1.0
    vecina = ciclo.copy()
    serie[start : start + largo] = np.nan
    if cerrar_alterado:
        serie[start + largo] = 999.0
    if vecina_faltante is not None:
        ini, n = vecina_faltante
        vecina[ini : ini + n] = np.nan
    mp = pd.Series(20.0 + 5.0 * np.sin(2 * np.pi * horas / 24.0), index=index)
    frame = zona_frame.build(
        {"pm25-plc2": mp},
        {"pm25-plc2": mp},
        meteo={"Nielol|temp": pd.Series(serie, index=index)},
        meteo_ancho={
            "Nielol|temp": pd.Series(serie, index=index),
            "Las Encinas|temp": pd.Series(vecina, index=index),
        },
    )
    return frame, serie, vecina


def _meteo_raw(ventana: zona_frame.Ventana, columna: int = 0) -> np.ndarray:
    return (
        ventana.meteo[:, columna] * ventana.meteo_desv[columna]
        + ventana.meteo_media[columna]
    )


def test_ventana_hueco_de_10_horas_recupera_la_regresion():
    frame, _, vecina = _frame_imputacion(5000, 10)
    ventana = zona_frame.ventana_data(frame, "2023-01")

    assert np.allclose(
        _meteo_raw(ventana)[5000:5010], 2.0 * vecina[5000:5010] + 1.0, atol=1e-9
    )


def test_ventana_hueco_de_3_horas_con_vecina_usa_la_vecina():
    frame, _, vecina = _frame_imputacion(5000, 3)
    ventana = zona_frame.ventana_data(frame, "2023-01")

    assert np.allclose(
        _meteo_raw(ventana)[5000:5003], 2.0 * vecina[5000:5003] + 1.0, atol=1e-9
    )


def test_ventana_hueco_de_3_horas_sin_vecina_usa_el_ultimo_observado():
    frame, serie, _ = _frame_imputacion(5000, 3, vecina_faltante=(5000, 3))
    otro, _, _ = _frame_imputacion(
        5000, 3, vecina_faltante=(5000, 3), cerrar_alterado=True
    )

    ventana = zona_frame.ventana_data(frame, "2023-01")
    ventana_otro = zona_frame.ventana_data(otro, "2023-01")

    assert np.allclose(_meteo_raw(ventana)[5000:5003], serie[4999])
    assert np.allclose(_meteo_raw(ventana_otro)[5000:5003], serie[4999])


def test_ventana_hueco_de_5_horas_sin_vecina_tiene_4_con_ffill():
    frame, serie, _ = _frame_imputacion(5000, 5, vecina_faltante=(5000, 5))
    ventana = zona_frame.ventana_data(frame, "2023-01")
    valores = _meteo_raw(ventana)[5000:5005]

    assert np.allclose(valores[:4], serie[4999])
    assert np.isnan(valores[4])


def test_ventana_hueco_de_10_horas_con_vecina_solo_en_las_2_primeras():
    frame, _, vecina = _frame_imputacion(5000, 10, vecina_faltante=(5002, 8))
    ventana = zona_frame.ventana_data(frame, "2023-01")
    valores = _meteo_raw(ventana)[5000:5010]
    hora_2 = 2.0 * vecina[5001] + 1.0

    assert np.allclose(valores[:2], 2.0 * vecina[5000:5002] + 1.0, atol=1e-9)
    assert np.allclose(valores[2:6], hora_2)
    assert np.isnan(valores[6:]).all()


def test_ventana_hueco_inicial_sin_vecina_queda_nan():
    frame, _, _ = _frame_imputacion(0, 3, vecina_faltante=(0, 3))
    ventana = zona_frame.ventana_data(frame, "2023-01")

    assert np.isnan(_meteo_raw(ventana)[:3]).all()


def test_ventana_truncar_la_meteo_da_lo_mismo_hasta_t():
    frame, _, _ = _frame_imputacion(5000, 10, vecina_faltante=(5002, 8))
    t = int(frame.index.get_loc(pd.Timestamp("2023-01-20", tz=TZ)))
    truncado = zona_frame.ZonaFrame(
        values=frame.values.iloc[: t + 1],
        observado=frame.observado.iloc[: t + 1],
        targets=frame.targets.iloc[: t + 1],
        meteo=frame.meteo.iloc[: t + 1],
        meteo_observado=frame.meteo_observado.iloc[: t + 1],
        meteo_ancho=frame.meteo_ancho.iloc[: t + 1],
    )

    a = zona_frame.ventana_data(frame, "2023-01")
    b = zona_frame.ventana_data(truncado, "2023-01")

    assert np.allclose(a.meteo[: t + 1], b.meteo, equal_nan=True)


def test_ventana_valid_no_cambia_la_meteo_ni_su_normalizacion():
    frame, _, _ = _frame_imputacion(5000, 10, vecina_faltante=(5002, 8))
    ini, fin = partition.window_ranges("2023-01")["valid"]
    otro = zona_frame.ZonaFrame(
        values=frame.values.copy(),
        observado=frame.observado.copy(),
        targets=frame.targets.copy(),
        meteo=frame.meteo.copy(),
        meteo_observado=frame.meteo_observado.copy(),
        meteo_ancho=frame.meteo_ancho.copy(),
    )
    mask = (otro.index >= ini) & (otro.index <= fin)
    otro.meteo.loc[mask] = 999.0
    otro.meteo_ancho.loc[mask] = 999.0

    a = zona_frame.ventana_data(frame, "2023-01")
    b = zona_frame.ventana_data(otro, "2023-01")

    assert np.allclose(a.meteo_media, b.meteo_media)
    assert np.allclose(a.meteo_desv, b.meteo_desv)
    # El ajuste y lo imputado en el train no dependen de `valid`.
    assert np.allclose(a.meteo[:5000], b.meteo[:5000], equal_nan=True)
    assert np.allclose(a.meteo[5000:5010], b.meteo[5000:5010], equal_nan=True)


def test_ventana_cache_una_imputacion_por_ventana(monkeypatch):
    frame, _, _ = _frame_imputacion(5000, 10)
    llamados: list[int] = []
    original = zona_frame.imputar_meteo

    def espia(*args, **kwargs):
        llamados.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(zona_frame, "imputar_meteo", espia)
    a = zona_frame.ventana_data(frame, "2023-01")
    b = zona_frame.ventana_data(frame, "2023-01")

    assert llamados == [1]
    assert np.allclose(a.meteo, b.meteo, equal_nan=True)


def test_ventana_con_meteo_dada_no_imputa(monkeypatch):
    frame, _, _ = _frame_imputacion(5000, 10)
    previa = zona_frame.ventana_data(frame, "2023-01")
    meteo = pd.DataFrame(
        previa.meteo, index=previa.index, columns=list(frame.meteo.columns)
    )

    def espia(*args, **kwargs):
        raise AssertionError("no debe imputar con la meteo dada")

    monkeypatch.setattr(zona_frame, "imputar_meteo", espia)
    dada = zona_frame.ventana_data(frame, "2023-01", meteo=meteo)

    assert np.allclose(dada.meteo, previa.meteo, equal_nan=True)

    # Como en el dashboard: el frame se lee sin `meteo` y la matriz viene del job.
    sin_meteo = zona_frame.ZonaFrame(
        values=frame.values, observado=frame.observado, targets=frame.targets
    )
    otra = zona_frame.ventana_data(sin_meteo, "2023-01", meteo=meteo)
    assert np.allclose(otra.meteo, previa.meteo, equal_nan=True)


# --- Ventana en z-log (D51) ---------------------------------------------------
def _ventana_log(dias: int = 800):
    return zona_frame.ventana_data(_long_frame(dias), "2023-01", transformacion="log1p")


def test_z_log_coincide_con_el_calculo_a_mano():
    frame = _long_frame()
    ventana = _ventana_log()

    train_ini, train_fin = partition.window_ranges("2023-01")["train"]
    mask = (frame.index >= train_ini) & (frame.index <= train_fin)
    log = np.log1p(frame.values.loc[mask, "pm25-plc2"])
    media = log.mean()
    desv = log.std(ddof=0)

    assert np.isclose(ventana.media[0], media)
    assert np.isclose(ventana.desv[0], desv)
    esperado = (np.log1p(frame.values["pm25-plc2"]) - media) / desv
    assert np.allclose(ventana.z[:, 0], esperado.to_numpy(), equal_nan=True)


def test_log_interpola_en_ug_m3_antes_del_log():
    index = pd.date_range(
        pd.Timestamp("2021-01-01", tz=TZ), periods=800 * 24, freq="h"
    )
    horas = np.arange(len(index), dtype=float)
    valores = 10.0 + 4.0 * np.sin(2 * np.pi * horas / 24.0)
    original = valores.copy()
    valores[5000:5003] = np.nan
    serie = pd.Series(valores, index=index)
    frame = zona_frame.build({"pm25-plc2": serie}, {"pm25-plc2": serie})
    ventana = zona_frame.ventana_data(frame, "2023-01", transformacion="log1p")

    # El hueco se interpola en ug/m3 y recien despues va a log.
    interp = frame.values["pm25-plc2"].iloc[5001]
    manual = (original[4999] + original[5003]) / 2.0
    assert np.isclose(interp, manual)
    esperado = (np.log1p(manual) - ventana.media[0]) / ventana.desv[0]
    assert np.isclose(ventana.z[5001, 0], esperado)
    # Interpolar en log daria otro valor.
    en_log = np.expm1((np.log1p(original[4999]) + np.log1p(original[5003])) / 2.0)
    assert not np.isclose(interp, en_log, atol=1e-6)


def test_tope_es_log1p_del_doble_maximo_observado_del_train():
    frame = _long_frame()
    ventana = _ventana_log()

    train_ini, train_fin = partition.window_ranges("2023-01")["train"]
    mask = (frame.index >= train_ini) & (frame.index <= train_fin)
    maximo = frame.values.loc[mask, "pm25-plc2"].where(
        frame.observado.loc[mask, "pm25-plc2"]
    ).max()

    assert np.isclose(ventana.tope[0], np.log1p(2.0 * maximo))


def test_ventana_sin_transformacion_es_la_de_antes():
    frame = _long_frame()
    ventana = zona_frame.ventana_data(frame, "2023-01")

    media, desv = zona_frame.window_stats(frame, "2023-01")
    esperado = zona_frame.standardize(frame.values, media, desv).to_numpy()

    assert ventana.transformacion == "ninguna"
    assert ventana.tope is None
    assert np.allclose(ventana.z, esperado, equal_nan=True)
    assert np.array_equal(ventana.raw, frame.values.to_numpy())
    assert np.array_equal(ventana.target, frame.targets.to_numpy())


def test_log_no_usa_valid_para_media_desv_ni_tope():
    base = _long_frame()
    otro = zona_frame.ZonaFrame(
        values=base.values.copy(),
        observado=base.observado.copy(),
        targets=base.targets.copy(),
    )
    ini, fin = partition.window_ranges("2023-01")["valid"]
    mask = (otro.index >= ini) & (otro.index <= fin)
    otro.values.loc[mask, "pm25-plc2"] = 999.0

    a = zona_frame.ventana_data(base, "2023-01", transformacion="log1p")
    b = zona_frame.ventana_data(otro, "2023-01", transformacion="log1p")

    assert np.allclose(a.media, b.media)
    assert np.allclose(a.desv, b.desv)
    assert np.allclose(a.tope, b.tope)


def test_transformacion_desconocida_falla():
    with pytest.raises(ValueError, match="transformacion"):
        zona_frame.ventana_data(_long_frame(), "2023-01", transformacion="log10")
