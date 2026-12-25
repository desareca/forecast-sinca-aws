"""Tests de `dashboard/models.py`: tabla, predicciones y diagnóstico (design 3)."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from sinca.dashboard import models
from sinca.train import compare, config


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _baseline(datos_sinteticos):
    return tuple(datos_sinteticos["training"]["baseline"])


def test_zona_carga_modos_temporada_configs_y_condicion(
    datos_sinteticos, precalc_dmd
):
    campana = datos_sinteticos["training"]["dmd"]

    modos = models.load_modos(campana)
    temporada = models.load_temporada(campana)
    configs = models.load_configs(campana)
    condicion = models.load_condicion(campana)

    assert set(modos["ventana"]) == {"2023-01", "2023-02", "2023-03", "test"}
    assert modos["replica"].max() == 6
    assert len(temporada) == len(modos[modos["replica"] == 0])
    assert configs["elegida"] == {"h": 2, "r": 7, "control": "ridge-1e-4"}
    assert sorted(condicion) == ["2023-01", "2023-02", "2023-03", "test"]
    assert all(valor == pytest.approx(1.0) for valor in condicion.values())


def test_tabla_todas_trae_las_tres_campanas(datos_sinteticos):
    campanas = _baseline(datos_sinteticos)

    result = models.load_table(campanas, compare.TODAS)

    assert result.error is None
    assert result.base == compare.TODAS
    assert set(result.tabla["campana"]) == set(campanas)
    assert list(result.tabla.columns) == list(compare.COLUMNS)
    assert set(result.tabla["serie"]) >= {
        *config.ALL_SERIES,
        "_campana",
        "icap_zona",
    }


def test_una_campana_en_comunes_equivale_a_todas(datos_sinteticos):
    campana = _baseline(datos_sinteticos)[0]

    todas = models.load_table([campana], compare.TODAS).tabla
    comunes = models.load_table([campana], compare.COMUNES).tabla

    pd.testing.assert_frame_equal(
        todas.drop(columns="base").sort_values(list(compare.COLUMNS[2:6])).reset_index(drop=True),
        comunes.drop(columns="base").sort_values(list(compare.COLUMNS[2:6])).reset_index(drop=True),
        check_dtype=False,
    )


def test_comunes_con_tres_campanas_usa_compare(datos_sinteticos):
    campanas = _baseline(datos_sinteticos)

    result = models.load_table(campanas, compare.COMUNES)

    assert result.error is None
    assert result.base == compare.COMUNES
    assert result.comunes > 0
    assert set(result.tabla["campana"]) == set(campanas)
    assert set(result.tabla["base"]) == {compare.COMUNES}


def test_error_de_compare_sale_como_objeto(datos_sinteticos):
    campanas = (_baseline(datos_sinteticos)[0], datos_sinteticos["training"]["sin_resumen"])

    result = models.load_table(campanas, compare.COMUNES)

    assert result.error
    assert result.tabla.empty


def test_predicciones_todas_y_comunes(datos_sinteticos):
    campanas = _baseline(datos_sinteticos)

    todas = models.load_predictions(campanas, compare.TODAS)
    comunes = models.load_predictions(campanas, compare.COMUNES)

    assert todas.error is None and comunes.error is None
    assert set(todas.por_campana) == set(campanas)
    assert set(comunes.por_campana) == set(campanas)
    expected = len(compare.common_keys(
        [compare.load_campaign(models._training_dir(), name) for name in campanas]
    ))
    for frame in comunes.por_campana.values():
        assert len(frame) == expected
        assert list(frame.columns) == list(compare.KEYS + compare.VALUE_COLUMNS)


def test_predicciones_con_campana_rota_devuelve_error(datos_sinteticos):
    result = models.load_predictions(
        [datos_sinteticos["training"]["sin_resumen"]], compare.TODAS
    )

    assert result.error
    assert result.por_campana == {}


def test_diagnostico_solo_lightgbm(datos_sinteticos):
    campanas = _baseline(datos_sinteticos)

    diagnosticos = models.load_diagnostics(campanas)

    assert set(diagnosticos) == {campanas[1], campanas[2]}
    for runs in diagnosticos.values():
        assert set(runs) == set(config.ALL_SERIES)
        assert set(runs["pm25-plc2"]) >= {"importancia", "configs", "elegida"}


# --- Salida alterna `@bc` (design 3) -----------------------------------------
def _alterna(datos_sinteticos) -> tuple[str, str]:
    base = datos_sinteticos["training"]["dmd_log"]
    return base, f"{base}@bc"


def test_alterna_sola_en_todas_calcula_sus_metricas(datos_sinteticos):
    base, nombre = _alterna(datos_sinteticos)

    alterna = models.load_table([nombre], compare.TODAS)
    original = models.load_table([base], compare.TODAS)

    assert alterna.error is None
    assert set(alterna.tabla["campana"]) == {nombre}
    assert list(alterna.tabla.columns) == list(compare.COLUMNS)
    claves = ["serie", "ventana", "tramo", "metrica"]
    comun = alterna.tabla.merge(original.tabla, on=claves, suffixes=("_bc", "_base"))
    assert len(comun) == len(alterna.tabla)
    assert (comun["valor_bc"].isna() == comun["valor_base"].isna()).all()
    diferencia = (comun["valor_bc"] - comun["valor_base"]).abs().dropna()
    assert (diferencia < 1e-9).all()
    assert (comun["n_bc"] == comun["n_base"]).all()


def test_alterna_con_su_base_en_comunes(datos_sinteticos):
    base, nombre = _alterna(datos_sinteticos)

    result = models.load_table([base, nombre], compare.COMUNES)

    assert result.error is None
    assert result.comunes > 0
    assert set(result.tabla["campana"]) == {base, nombre}


def test_predicciones_de_la_alterna(datos_sinteticos):
    base, nombre = _alterna(datos_sinteticos)

    alterna = models.load_predictions([nombre], compare.TODAS)
    original = models.load_predictions([base], compare.TODAS)

    assert alterna.error is None
    assert set(alterna.por_campana) == {nombre}
    pd.testing.assert_frame_equal(
        alterna.por_campana[nombre], original.por_campana[base], check_dtype=False
    )


def test_cache_key_suma_el_mtime_de_la_alterna(datos_sinteticos):
    base, nombre = _alterna(datos_sinteticos)
    path = models._folder(nombre) / config.ALL_SERIES[0] / compare.ALTERNA_FILE

    antes = models.cache_key([nombre])
    estado = path.stat()
    os.utime(path, ns=(estado.st_atime_ns, estado.st_mtime_ns + 1_000_000))
    despues = models.cache_key([nombre])

    assert antes != despues


def test_cache_key_suma_el_mtime_de_v241(tmp_path, monkeypatch):
    import json

    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    folder = tmp_path / "training" / "cal-khp-lc-20261218-0235"
    run = folder / config.ALL_SERIES[0]
    run.mkdir(parents=True)
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "campana": folder.name,
                "modelo": "koopman_hp",
                "params": {},
                "series": [config.ALL_SERIES[0]],
            }
        ),
        encoding="utf-8",
    )
    path = run / compare.ALTERNAS["v241"]
    pd.DataFrame({"y_pred": []}).to_parquet(path, index=False)
    nombre = f"{folder.name}@v241"

    antes = models.cache_key([nombre])
    assert "predictions_v241.parquet" in antes
    estado = path.stat()
    os.utime(path, ns=(estado.st_atime_ns, estado.st_mtime_ns + 1_000_000))
    despues = models.cache_key([nombre])

    assert antes != despues


# --- Seis sufijos de calibración ---------------------------------------------
@pytest.mark.parametrize("sufijo", ("", "x5", "v0", "v241", "x5v0", "x5v241"))
def test_seis_sufijos_en_cache_y_loads(datos_sinteticos, sufijo):
    from pathlib import Path

    folder = (
        Path(datos_sinteticos["root"])
        / "training"
        / datos_sinteticos["training"]["sel_lgbm"]
    )
    nombre = f"{folder.name}@{sufijo}" if sufijo else folder.name
    run = folder / config.ALL_SERIES[0]

    key = models.cache_key([nombre])
    if sufijo:
        filename = compare.ALTERNAS[sufijo]
        assert filename in key
        path = run / filename
        antes = models.cache_key([nombre])
        estado = path.stat()
        os.utime(path, ns=(estado.st_atime_ns, estado.st_mtime_ns + 1_000_000))
        assert models.cache_key([nombre]) != antes

    tabla = models.load_table([nombre], compare.TODAS)
    predicciones = models.load_predictions([nombre], compare.COMUNES)
    gec = models.load_gec([nombre])
    diagnosticos = models.load_diagnostics([nombre])

    assert tabla.error is None and set(tabla.tabla["campana"]) == {nombre}
    assert predicciones.error is None and set(predicciones.por_campana) == {nombre}
    assert gec.error is None and not gec.tabla.empty
    assert set(diagnosticos) == {nombre}
    assert set(diagnosticos[nombre]) == set(config.ALL_SERIES)


# --- GEC / fuera de GEC (design 4) -------------------------------------------
def test_load_gec_igual_a_gec_build(datos_sinteticos):
    from sinca.train import gec

    campanas = tuple(sorted(_baseline(datos_sinteticos)))
    esperado = gec.build(campanas, models._training_dir(), models.NOMBRE)

    result = models.load_gec(campanas)

    assert result.error is None
    assert result.comunes == esperado.comunes
    assert list(result.tabla.columns) == list(gec.COLUMNS)
    pd.testing.assert_frame_equal(
        result.tabla.reset_index(drop=True),
        esperado.tabla.reset_index(drop=True),
        check_dtype=False,
    )


def test_load_gec_una_campana_usa_todas_sus_horas(datos_sinteticos):
    campana = _baseline(datos_sinteticos)[0]
    cargada = compare.load_campaign(models._training_dir(), campana)

    result = models.load_gec([campana])

    assert result.error is None
    assert result.campanas == (campana,)
    assert result.comunes == len(cargada.predictions)


# --- Precálculo de redes `rl-*` (change diagnostico-redes, tarea 3.4) ---------
def test_comando_precalc_redes_en_rl():
    assert models.comando_precalc("rl-khp-modal-20261219-2354@x5").endswith(
        "scripts/precalc_redes.py rl-khp-modal-20261219-2354@x5"
    )
    assert "scripts/precalc_dmd.py" in models.comando_precalc("dmd-20260101-0000")


def test_loads_de_redes_leen_carpeta_con_x5(tmp_path, monkeypatch):
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    clave = "rl-khp-modal-20261219-2354@x5"
    base = tmp_path / "precalc" / "rl-khp-modal-20261219-2354"
    folder = tmp_path / "precalc" / clave
    base.mkdir(parents=True)
    folder.mkdir(parents=True)
    pd.DataFrame({"salida": ["base"], "pct": [100.0]}).to_parquet(
        base / "atribucion.parquet", index=False
    )
    pd.DataFrame({"salida": ["x5"], "pct": [100.0]}).to_parquet(
        folder / "atribucion.parquet", index=False
    )
    (folder / "atribucion.json").write_text(
        json.dumps({"metodo": "gradientes integrados", "pasos": 32}),
        encoding="utf-8",
    )
    pd.DataFrame({"ventana": ["test"]}).to_parquet(
        folder / "ventanas.parquet", index=False
    )
    pd.DataFrame({"ventana": ["test"], "i": [1], "j": [2]}).to_parquet(
        folder / "pares.parquet", index=False
    )
    pd.DataFrame({"banda": ["diario"], "modo": [1]}).to_parquet(
        folder / "energia.parquet", index=False
    )
    pd.DataFrame({"ventana": ["test"], "banda": ["diario"], "pct": [100.0]}).to_parquet(
        folder / "reparto.parquet", index=False
    )
    (folder / "condicion.json").write_text(
        json.dumps({"test": 1.5}), encoding="utf-8"
    )
    np.savez(folder / "formas.npz", test=np.ones((6, 1), dtype=np.complex64))

    assert list(models.load_atribucion(clave)["salida"]) == ["x5"]
    assert models.load_atribucion_meta(clave)["pasos"] == 32
    assert list(models.load_ventanas(clave)["ventana"]) == ["test"]
    assert list(models.load_pares(clave)["i"]) == [1]
    assert list(models.load_energia(clave)["banda"]) == ["diario"]
    assert list(models.load_reparto(clave)["pct"]) == [100.0]
    assert models.load_condicion(clave) == {"test": 1.5}
    assert models.load_forma(clave, "test").shape == (6, 1)
