"""Tests de `features/imputacion.py` (design 10-12 y 15)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sinca.features.imputacion import imputar_meteo

TZ = "America/Santiago"


def _index(periods: int, start: str = "2025-05-01 00:00") -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start, tz=TZ), periods=periods, freq="h")


def _ciclo(index: pd.DatetimeIndex, nivel: float = 10.0, amplitud: float = 3.0):
    horas = index.hour.to_numpy()
    return nivel + amplitud * np.sin(2.0 * np.pi * horas / 24.0)


def _con_hueco(values, start: int, largo: int):
    out = np.array(values, dtype=float, copy=True)
    out[start : start + largo] = np.nan
    return out


def _pres(index: pd.DatetimeIndex):
    """Dos series de pres: la primera es la vecina menos 3 hPa."""
    vecina = 1000.0 + _ciclo(index, nivel=0.0, amplitud=2.0)
    return vecina - 3.0, vecina


# --- 4.1: huecos, bordes, columnas ajenas y marca ----------------------------
def test_hueco_de_4_horas_no_se_toca_y_de_5_si():
    index = _index(2000)
    ciclo = _ciclo(index)

    corto = _con_hueco(ciclo, 1000, 4)
    imp_corto = imputar_meteo(
        pd.DataFrame(
            {"Nielol|temp": corto, "Las Encinas|temp": ciclo}, index=index
        )
    )
    assert imp_corto.valores["Nielol|temp"].iloc[1000:1004].isna().all()
    assert not imp_corto.imputado["Nielol|temp"].iloc[1000:1004].any()

    largo = _con_hueco(ciclo, 1200, 5)
    imp_largo = imputar_meteo(
        pd.DataFrame(
            {"Nielol|temp": largo, "Las Encinas|temp": ciclo}, index=index
        )
    )
    relleno = imp_largo.valores["Nielol|temp"].iloc[1200:1205]
    assert relleno.notna().all()
    assert (imp_largo.metodo["Nielol|temp"].iloc[1200:1205] == "vecina").all()


def test_hueco_de_borde_no_se_imputa():
    index = _index(1000)
    ciclo = _ciclo(index)
    borde = ciclo.copy()
    borde[-10:] = np.nan

    imp = imputar_meteo(
        pd.DataFrame(
            {"Nielol|temp": borde, "Las Encinas|temp": ciclo}, index=index
        )
    )

    assert imp.valores["Nielol|temp"].iloc[-10:].isna().all()


def test_columnas_ajenas_intactas():
    index = _index(1000)
    ciclo = _ciclo(index)
    ancho = pd.DataFrame(
        {
            "Nielol|temp": _con_hueco(ciclo, 500, 10),
            "Las Encinas|temp": ciclo,
            "Nielol|rain": _con_hueco(np.zeros(len(index)), 400, 10),
            "Nielol|glob": _con_hueco(np.full(len(index), 50.0), 450, 8),
            "Nielol|pm25": _con_hueco(np.full(len(index), 10.0), 600, 12),
        },
        index=index,
    )

    imp = imputar_meteo(ancho)

    for columna in ("Nielol|rain", "Nielol|glob", "Nielol|pm25"):
        pd.testing.assert_series_equal(imp.valores[columna], ancho[columna])
        assert not imp.imputado[columna].any()
        assert (imp.metodo[columna] == "").all()


def test_imputado_coincide_con_nan_rellenados():
    index = _index(1000)
    ciclo = _ciclo(index)
    ancho = pd.DataFrame(
        {"Nielol|temp": _con_hueco(ciclo, 500, 10), "Las Encinas|temp": ciclo},
        index=index,
    )

    imp = imputar_meteo(ancho)

    relleno = imp.valores.notna() & ancho.isna()
    pd.testing.assert_frame_equal(imp.imputado, relleno)


# --- 4.2: vecina -------------------------------------------------------------
def test_pres_vecina_menos_3_exacto():
    index = _index(2000)
    serie, vecina = _pres(index)
    serie = _con_hueco(serie, 900, 10)

    imp = imputar_meteo(
        pd.DataFrame(
            {"Nielol|pres": serie, "Las Encinas|pres": vecina}, index=index
        )
    )

    got = imp.valores["Nielol|pres"].iloc[900:910].to_numpy()
    assert np.allclose(got, vecina[900:910] - 3.0, atol=1e-9)
    assert (imp.metodo["Nielol|pres"].iloc[900:910] == "vecina").all()


def test_temp_regresion_2x_mas_1_exacto():
    index = _index(2000)
    vecina = _ciclo(index)
    serie = _con_hueco(2.0 * vecina + 1.0, 900, 12)

    imp = imputar_meteo(
        pd.DataFrame(
            {"Nielol|temp": serie, "Las Encinas|temp": vecina}, index=index
        )
    )

    got = imp.valores["Nielol|temp"].iloc[900:912].to_numpy()
    assert np.allclose(got, 2.0 * vecina[900:912] + 1.0, atol=1e-9)


def test_vecina_hasta_720_horas_y_no_721():
    index = _index(3000)
    serie, vecina = _pres(index)
    serie = _con_hueco(serie, 500, 720)
    serie = _con_hueco(serie, 1600, 721)

    imp = imputar_meteo(
        pd.DataFrame(
            {"Nielol|pres": serie, "Las Encinas|pres": vecina}, index=index
        )
    )
    col = imp.valores["Nielol|pres"]

    assert col.iloc[500:1220].notna().all()
    assert col.iloc[1600:2321].isna().all()


def test_vecina_ausente_deja_la_hora_sin_imputar():
    index = _index(2000)
    serie, vecina = _pres(index)
    serie = _con_hueco(serie, 900, 10)
    vecina = _con_hueco(vecina, 904, 1)

    imp = imputar_meteo(
        pd.DataFrame(
            {"Nielol|pres": serie, "Las Encinas|pres": vecina}, index=index
        )
    )

    got = imp.valores["Nielol|pres"].iloc[900:910]
    assert got.isna().sum() == 1
    assert np.isnan(got.iloc[4])
    assert got.drop(got.index[4]).notna().all()


def test_fit_limita_los_ajustes():
    index = _index(3000)
    x = _ciclo(index)
    temp_a = 2.0 * x + 1.0
    pres_a, pres_b = _pres(index)
    ancho = pd.DataFrame(
        {
            "Nielol|temp": temp_a,
            "Las Encinas|temp": x,
            "Nielol|pres": pres_a,
            "Las Encinas|pres": pres_b,
        },
        index=index,
    )
    fit = (index[500], index[1200])

    otro = ancho.copy()
    fuera = (index < fit[0]) | (index > fit[1])
    otro.loc[fuera, "Nielol|temp"] = -x[fuera] * 5.0
    otro.loc[fuera, "Las Encinas|temp"] = x[fuera] * 7.0
    otro.loc[fuera, "Nielol|pres"] = pres_b[fuera] * 0.5
    otro.loc[fuera, "Las Encinas|pres"] = pres_a[fuera] * 1.5

    imp = imputar_meteo(ancho, fit=fit)
    imp_otro = imputar_meteo(otro, fit=fit)

    pd.testing.assert_frame_equal(imp.ajustes, imp_otro.ajustes)


# --- 4.3: perfil -------------------------------------------------------------
def test_perfil_ciclo_con_corrimiento_recuperado():
    index = _index(2000)
    ciclo = _ciclo(index)
    verdad = ciclo.copy()
    verdad[1300:] += 5.0
    serie = _con_hueco(verdad, 1348, 24)

    imp = imputar_meteo(pd.DataFrame({"Nielol|temp": serie}, index=index))

    got = imp.valores["Nielol|temp"].iloc[1348:1372].to_numpy()
    assert np.allclose(got, verdad[1348:1372], atol=1e-6)
    assert (imp.metodo["Nielol|temp"].iloc[1348:1372] == "perfil").all()


def test_perfil_48_horas_si_y_49_no():
    index = _index(2500)
    ciclo = _ciclo(index)
    serie = _con_hueco(ciclo, 1500, 48)
    serie = _con_hueco(serie, 1800, 49)

    imp = imputar_meteo(pd.DataFrame({"Nielol|temp": serie}, index=index))
    col = imp.valores["Nielol|temp"]

    assert col.iloc[1500:1548].notna().all()
    assert col.iloc[1800:1849].isna().all()


def test_perfil_no_cambia_al_alterar_datos_posteriores():
    index = _index(2500)
    ciclo = _ciclo(index)
    serie = _con_hueco(ciclo, 1500, 24)
    alterado = serie.copy()
    alterado[1525:] = alterado[1525:] * 3.0

    imp = imputar_meteo(pd.DataFrame({"Nielol|temp": serie}, index=index))
    imp_alterado = imputar_meteo(pd.DataFrame({"Nielol|temp": alterado}, index=index))

    pd.testing.assert_series_equal(
        imp.valores["Nielol|temp"].iloc[1500:1524],
        imp_alterado.valores["Nielol|temp"].iloc[1500:1524],
    )


def test_wspd_con_r_bajo_usa_perfil_y_con_r_alto_la_vecina():
    index = _index(2000)
    ciclo = _ciclo(index, nivel=4.0, amplitud=2.0)
    rng = np.random.default_rng(0)
    ruido = 4.0 + rng.normal(0.0, 2.0, len(index))

    bajo = _con_hueco(ciclo, 1200, 12)
    imp_bajo = imputar_meteo(
        pd.DataFrame({"Nielol|wspd": bajo, "Las Encinas|wspd": ruido}, index=index)
    )
    assert (imp_bajo.metodo["Nielol|wspd"].iloc[1200:1212] == "perfil").all()
    assert np.allclose(
        imp_bajo.valores["Nielol|wspd"].iloc[1200:1212].to_numpy(),
        ciclo[1200:1212],
        atol=1e-6,
    )

    alto = _con_hueco(2.0 * ciclo + 1.0, 1200, 12)
    imp_alto = imputar_meteo(
        pd.DataFrame({"Nielol|wspd": alto, "Las Encinas|wspd": ciclo}, index=index)
    )
    assert (imp_alto.metodo["Nielol|wspd"].iloc[1200:1212] == "vecina").all()
    assert np.allclose(
        imp_alto.valores["Nielol|wspd"].iloc[1200:1212].to_numpy(),
        2.0 * ciclo[1200:1212] + 1.0,
        atol=1e-6,
    )


# --- 4.4: punto de rocio -----------------------------------------------------
def _rhum_desde_td(temp: np.ndarray, td: float) -> np.ndarray:
    return 100.0 * np.exp(17.62 * td / (243.12 + td) - 17.62 * temp / (243.12 + temp))


def test_rocio_td_constante_recupera_rhum():
    index = _index(1000)
    temp = np.full(len(index), 15.0)
    rhum = _rhum_desde_td(temp, 5.0)
    rhum = _con_hueco(rhum, 500, 10)

    imp = imputar_meteo(
        pd.DataFrame({"Nielol|temp": temp, "Nielol|rhum": rhum}, index=index)
    )

    got = imp.valores["Nielol|rhum"].iloc[500:510].to_numpy()
    assert np.allclose(got, _rhum_desde_td(temp, 5.0)[0], atol=1e-6)
    assert (imp.metodo["Nielol|rhum"].iloc[500:510] == "rocio").all()


def test_rocio_hora_sin_temp_queda_nan():
    index = _index(1000)
    temp = np.full(len(index), 15.0)
    temp[505] = np.nan
    rhum = _con_hueco(_rhum_desde_td(np.full(len(index), 15.0), 5.0), 500, 10)

    imp = imputar_meteo(
        pd.DataFrame({"Nielol|temp": temp, "Nielol|rhum": rhum}, index=index)
    )

    got = imp.valores["Nielol|rhum"].iloc[500:510]
    assert np.isnan(got.iloc[5])
    assert got.drop(got.index[5]).notna().all()


def test_rocio_borde_sin_temp_no_imputa():
    index = _index(1000)
    temp = np.full(len(index), 15.0)
    temp[499] = np.nan
    rhum = _con_hueco(_rhum_desde_td(np.full(len(index), 15.0), 5.0), 500, 10)

    imp = imputar_meteo(
        pd.DataFrame({"Nielol|temp": temp, "Nielol|rhum": rhum}, index=index)
    )

    assert imp.valores["Nielol|rhum"].iloc[500:510].isna().all()


def test_rocio_acotado_a_0_100():
    index = _index(1000)
    temp = np.full(len(index), 20.0)
    temp[500:510] = 5.0
    rhum = _con_hueco(np.full(len(index), 95.0), 500, 10)

    imp = imputar_meteo(
        pd.DataFrame({"Nielol|temp": temp, "Nielol|rhum": rhum}, index=index)
    )

    got = imp.valores["Nielol|rhum"].iloc[500:510].to_numpy()
    assert (got >= 0.0).all() and (got <= 100.0).all()
    assert np.allclose(got, 100.0)


# --- 4.5: metodos forzados y cascada ----------------------------------------
def test_wspd_vecina_forzada_ignora_r_min():
    index = _index(2000)
    ciclo = _ciclo(index, nivel=4.0, amplitud=2.0)
    rng = np.random.default_rng(0)
    ruido = 4.0 + rng.normal(0.0, 2.0, len(index))
    serie = _con_hueco(ciclo, 1200, 12)

    imp = imputar_meteo(
        pd.DataFrame({"Nielol|wspd": serie, "Las Encinas|wspd": ruido}, index=index),
        metodos={"wspd": "vecina"},
    )

    assert (imp.metodo["Nielol|wspd"].iloc[1200:1212] == "vecina").all()


def test_temp_perfil_forzado_no_usa_vecina():
    index = _index(2000)
    vecina = _ciclo(index)
    serie = _con_hueco(2.0 * vecina + 1.0, 1200, 12)
    ancho = pd.DataFrame(
        {"Nielol|temp": serie, "Las Encinas|temp": vecina}, index=index
    )

    normal = imputar_meteo(ancho)
    forzado = imputar_meteo(ancho, metodos={"temp": "perfil"})

    assert (normal.metodo["Nielol|temp"].iloc[1200:1212] == "vecina").all()
    assert (forzado.metodo["Nielol|temp"].iloc[1200:1212] == "perfil").all()
    assert forzado.valores["Nielol|temp"].iloc[1200:1212].notna().all()


def test_sin_metodos_aplica_cascada_en_temp():
    index = _index(2000)
    vecina = _ciclo(index)
    serie = _con_hueco(2.0 * vecina + 1.0, 1200, 12)
    vecina = _con_hueco(vecina, 1203, 6)
    ancho = pd.DataFrame(
        {"Nielol|temp": serie, "Las Encinas|temp": vecina}, index=index
    )

    imp = imputar_meteo(ancho)
    metodos = set(imp.metodo["Nielol|temp"].iloc[1200:1212])

    assert metodos == {"vecina", "perfil"}


# --- Modo causal (D42) --------------------------------------------------------
def _causal(ancho: pd.DataFrame, **kwargs):
    return imputar_meteo(ancho, metodos={"temp": "vecina"}, causal=True, **kwargs)


def _ancho_temp(index: pd.DatetimeIndex, serie, vecina) -> pd.DataFrame:
    return pd.DataFrame(
        {"Nielol|temp": serie, "Las Encinas|temp": vecina}, index=index
    )


def test_causal_imputa_hueco_de_2_horas_y_el_abierto_del_final():
    index = _index(2000)
    vecina = _ciclo(index)
    serie = 2.0 * vecina + 1.0
    serie[500:502] = np.nan
    serie[-10:] = np.nan

    imp = _causal(_ancho_temp(index, serie, vecina))
    col = imp.valores["Nielol|temp"]

    assert col.iloc[500:502].notna().all()
    assert col.iloc[-10:].notna().all()
    assert np.allclose(col.iloc[500:502].to_numpy(), (2.0 * vecina + 1.0)[500:502])
    assert np.allclose(col.iloc[-10:].to_numpy(), (2.0 * vecina + 1.0)[-10:])


def test_causal_imputa_hueco_inicial():
    index = _index(2000)
    vecina = _ciclo(index)
    serie = 2.0 * vecina + 1.0
    serie[:20] = np.nan

    imp = _causal(_ancho_temp(index, serie, vecina))
    col = imp.valores["Nielol|temp"]

    assert col.iloc[:20].notna().all()
    assert (imp.metodo["Nielol|temp"].iloc[:20] == "vecina").all()


def test_causal_corta_en_720_horas_desde_el_inicio_del_hueco():
    index = _index(3000)
    vecina = _ciclo(index)
    serie = 2.0 * vecina + 1.0
    serie[300:1100] = np.nan

    imp = _causal(_ancho_temp(index, serie, vecina))
    col = imp.valores["Nielol|temp"]

    assert col.iloc[300:1020].notna().all()
    assert col.iloc[1020:1100].isna().all()


def test_causal_recupera_la_recta_con_la_vecina():
    index = _index(2000)
    vecina = _ciclo(index)
    serie = _con_hueco(2.0 * vecina + 1.0, 900, 10)

    imp = _causal(_ancho_temp(index, serie, vecina))

    assert np.allclose(
        imp.valores["Nielol|temp"].iloc[900:910].to_numpy(),
        2.0 * vecina[900:910] + 1.0,
        atol=1e-9,
    )


def test_causal_sin_vecina_en_esas_horas_queda_nan():
    index = _index(2000)
    vecina = _ciclo(index)
    serie = 2.0 * vecina + 1.0
    serie[500:510] = np.nan
    vecina = vecina.copy()
    vecina[504:506] = np.nan

    imp = _causal(_ancho_temp(index, serie, vecina))
    col = imp.valores["Nielol|temp"].iloc[500:510]

    assert col.isna().sum() == 2
    assert col.iloc[4:6].isna().all()
    assert col.drop(col.index[4:6]).notna().all()


def test_causal_truncar_en_t_da_lo_mismo_hasta_t():
    index = _index(2000)
    vecina = _ciclo(index)
    serie = 2.0 * vecina + 1.0
    serie[500:520] = np.nan
    serie[900:910] = np.nan
    ancho = _ancho_temp(index, serie, vecina)
    fit = (index[100], index[1500])
    t = 905

    largo = _causal(ancho, fit=fit)
    corto = _causal(ancho.iloc[: t + 1], fit=fit)

    pd.testing.assert_series_equal(
        largo.valores["Nielol|temp"].iloc[: t + 1],
        corto.valores["Nielol|temp"],
    )
    pd.testing.assert_series_equal(
        largo.imputado["Nielol|temp"].iloc[: t + 1],
        corto.imputado["Nielol|temp"],
    )


def test_causal_no_toca_mp_rain_glob_ni_observados():
    index = _index(2000)
    vecina = _ciclo(index)
    serie = _con_hueco(2.0 * vecina + 1.0, 500, 10)
    ancho = pd.DataFrame(
        {
            "Nielol|temp": serie,
            "Las Encinas|temp": vecina,
            "Nielol|pm25": _con_hueco(np.full(len(index), 12.0), 600, 10),
            "Nielol|rain": _con_hueco(np.zeros(len(index)), 650, 10),
            "Nielol|glob": _con_hueco(np.full(len(index), 50.0), 700, 10),
        },
        index=index,
    )

    imp = _causal(ancho)

    for columna in ("Nielol|pm25", "Nielol|rain", "Nielol|glob"):
        pd.testing.assert_series_equal(imp.valores[columna], ancho[columna])
    observados = ancho["Nielol|temp"].notna()
    pd.testing.assert_series_equal(
        imp.valores["Nielol|temp"][observados], ancho["Nielol|temp"][observados]
    )
