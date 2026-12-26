"""Pestañas LightGBM/DMD/Redes de Diagnóstico (tramo 6 y diagnostico-redes)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard import models
from sinca.dashboard.calc import (
    atribucion,
    campaigns,
    cobertura,
    dmd_shap,
    precalc,
    visibles,
)
from sinca.train import config

RUNNER = Path(__file__).with_name("_page_runner.py")
AVISO = "Sin campañas visibles"
RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"
KHP = "rl-khp-modal-20260101-0005"
KHP_ID = "rl-khp-modal"
GRUPOS_REDES = tuple(
    [(serie, 0, 5, dmd_shap.TIPO_MP) for serie in config.ALL_SERIES]
    + [
        ("Nielol|pres", 0, 23, dmd_shap.TIPO_METEO),
        ("hora", 0, 0, dmd_shap.TIPO_CALENDARIO),
    ]
)
IDS_REDES = (
    "rl-ae-mlp",
    "rl-ae-mlp-cal",
    "rl-ae-conv",
    "rl-khp-modal",
    "rl-khp-modal@x5",
    "rl-khp-ridge",
    "rl-khp-ridge@x5",
)
CLAVES_REDES = tuple(
    visibles.clave(modelo, visibles.SIN_CALIBRAR)
    for modelo in visibles.cargar(DATA).modelos
    if modelo.id in IDS_REDES
)


def _escribir_atribucion(root: Path, clave: str, factor: float) -> None:
    """Atribución sintética de una clave: `valor` = `factor`, `pct` suma 100."""
    filas: list[dict] = []
    total = len(GRUPOS_REDES)
    for salida in config.ALL_SERIES:
        for serie, ini, fin, tipo in GRUPOS_REDES:
            filas.append(
                {
                    "salida": salida,
                    "entrada": serie,
                    "tipo": tipo,
                    "ini": ini,
                    "fin": fin,
                    "retardo": (
                        serie if tipo == dmd_shap.TIPO_CALENDARIO else f"{ini}-{fin} h"
                    ),
                    "valor": factor,
                    "pct": 100.0 / total,
                }
            )
    tabla = pd.DataFrame(filas, columns=list(dmd_shap.APORTES_COLUMNS))
    carpeta = precalc.carpeta(root, clave)
    carpeta.mkdir(parents=True, exist_ok=True)
    tabla.to_parquet(carpeta / atribucion.ATRIBUCION_FILE, index=False)
    meta = {
        "metodo": atribucion.METODO,
        "pasos": atribucion.PASOS,
        "base": atribucion.BASE_TEXTO,
        "horas": 6482,
        "semillas": list(atribucion.SEMILLAS),
        "error_completitud_medio": 0.1,
        "error_completitud_max": 0.2,
        "recon_max": 0.0002,
    }
    (carpeta / atribucion.META_FILE).write_text(
        json.dumps(meta), encoding="utf-8"
    )


def _redes_sinteticas(datos_sinteticos, tmp_path, *, precalc_si=True) -> Path:
    """Copia del `data/` sintético con redes y precálculo del Koopman HP."""
    root = tmp_path / "data"
    shutil.copytree(datos_sinteticos["root"], root)
    zona = root / "training" / KHP / "zona"
    (zona / "redes").mkdir(parents=True, exist_ok=True)
    (zona / "redes" / "test_x1_sigmoide_s0_c30.pt").write_bytes(b"pt")
    if precalc_si:
        _escribir_atribucion(root, KHP, 1.0)
        _escribir_atribucion(root, f"{KHP}@x5", 2.0)
    return root


def _tabla_redes(at: AppTest) -> pd.DataFrame:
    tablas = [
        frame.value
        for frame in at.dataframe
        if list(frame.value.columns) == list(dmd_shap.APORTES_COLUMNS)
    ]
    assert len(tablas) == 1
    return tablas[0]


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture(autouse=True)
def _precalc(precalc_dmd):
    """Diagnóstico → DMD lee `shap.npz` del precálculo (design 8)."""
    return precalc_dmd


def _run() -> AppTest:
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()
    return at


def test_pestanas_lightgbm_y_dmd(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")

    at = _run()

    assert not at.exception
    assert [tab.label for tab in at.tabs] == ["LightGBM", "DMD", "Redes"]
    assert at.selectbox(key="diagnostico_serie").value is not None
    assert not at.multiselect
    assert not any(
        (item.key or "").startswith("modelos_cal_")
        for item in at.sidebar.selectbox
    )
    assert not any(item.key == "modelos_horas" for item in at.radio)
    assert "diagnostico_campana" in {item.key for item in at.selectbox}
    grupo = at.selectbox(key="diagnostico_grupo")
    assert grupo.options[0] == campaigns.TODOS
    assert {"AE", "DMD", "DMDc", "Referencias"} <= set(grupo.options)


def test_lightgbm_sigue_igual_con_el_fixture(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")

    at = _run()

    subheaders = [item.value for item in at.subheader]
    assert "Importancia de variables" in subheaders
    assert at.selectbox(key="diagnostico_serie").options


def test_dmd_muestra_los_graficos(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")

    at = _run()
    at.selectbox(key="diagnostico_campana").set_value("dmd").run()

    assert not at.exception
    assert len(at.get("plotly_chart")) == 2
    propias = [
        frame.value
        for frame in at.dataframe
        if "µg/m³ propia" in frame.value.columns
    ]
    assert len(propias) == 1
    assert len(propias[0]) == 6


def test_propias_etiquetas_calzan_con_sus_valores(datos_sinteticos, monkeypatch):
    from sinca.dashboard.pages.modelos import diagnostico

    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")
    at = _run()
    at.selectbox(key="diagnostico_campana").set_value("dmd").run()

    assert not at.exception
    frame = next(
        f.value for f in at.dataframe if "µg/m³ propia" in f.value.columns
    )
    campana = datos_sinteticos["training"]["dmd"]
    esperado = dmd_shap.propia_vs_otras(
        dmd_shap.aportes(models.load_shap(campana))
    )
    por_salida = frame.set_index("Salida")
    for fila in esperado.itertuples(index=False):
        etiqueta = diagnostico.SERIE_LABEL[fila.salida]
        assert por_salida.loc[etiqueta, "µg/m³ propia"] == pytest.approx(
            round(fila.propia, 1)
        )
        assert por_salida.loc[etiqueta, "µg/m³ otras"] == pytest.approx(
            round(fila.otras, 1)
        )
        assert por_salida.loc[etiqueta, "% propia"] == pytest.approx(
            round(fila.pct_propia, 1)
        )
        assert por_salida.loc[etiqueta, "% otras"] == pytest.approx(
            round(fila.pct_otras, 1)
        )


def test_dmd_con_h_96_muestra_los_cinco_retardos(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")
    at = _run()

    at.selectbox(key="diagnostico_campana").set_value("dmd-base96").run()

    assert not at.exception
    captions = [item.value for item in at.caption]
    assert any("72-95 h" in caption for caption in captions)


def test_dmd_con_calendario_muestra_el_reparto(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")
    at = _run()

    at.selectbox(key="diagnostico_campana").set_value("dmd-cal").run()

    assert not at.exception
    captions = [item.value for item in at.caption]
    assert any("Reparto" in caption and "calendario" in caption for caption in captions)
    assert any("`c` = 0" in caption for caption in captions)
    assert any("Solo MP" in caption for caption in captions)


def test_dmd_con_meteo_muestra_el_reparto_y_solo_mp(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")
    at = _run()

    at.selectbox(key="diagnostico_campana").set_value("dmd-meteo-cal").run()

    assert not at.exception
    assert len(at.get("plotly_chart")) == 2
    captions = [item.value for item in at.caption]
    assert any("meteo" in caption and "calendario" in caption for caption in captions)
    assert any("Solo MP" in caption for caption in captions)
    propias = [
        frame.value for frame in at.dataframe if "µg/m³ propia" in frame.value.columns
    ]
    assert len(propias) == 1
    assert len(propias[0]) == 6


def test_etiquetas_de_meteo_legibles():
    from sinca.dashboard.pages.modelos import diagnostico

    assert diagnostico._label("Nielol|pres") == "Ñielol · presión"
    assert diagnostico._label("Nielol|temp") == "Ñielol · temperatura"
    assert diagnostico._label("Las Encinas|wspd") == "Las Encinas · viento"
    assert diagnostico._label("pm25-plc2") == "Padre Las Casas II MP2.5"


def test_sin_precalculo_muestra_error(zona_campaign, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")

    at = _run()

    assert not at.exception
    assert any("Falta el precálculo" in item.value for item in at.error)


def test_sin_campanas_dmd_avisa(monkeypatch, tmp_path):
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")

    at = _run()

    assert not at.exception
    assert any(AVISO in item.value for item in at.info)


def test_grupo_dmd_abre_en_su_campana_y_ae_dice_no_es_dmd(
    datos_sinteticos, monkeypatch
):
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")

    at = _run()
    at.selectbox(key="diagnostico_grupo").set_value("DMDc").run()
    assert not at.exception
    opcion = at.selectbox(key="diagnostico_campana").value
    assert opcion in {"dmd-base96", "dmd-cal", "dmd-meteo-cal", "dmda-meteo-log"}

    at.selectbox(key="diagnostico_grupo").set_value("AE").run()
    assert not at.exception
    assert at.selectbox(key="diagnostico_campana").value in {
        "aedmd-meteo-mlp-b1",
        "aedmd-meteo-mlp-cal",
        "aedmd-meteo-conv-b0-log",
    }
    assert any("no es DMD" in item.value for item in at.info)


def test_redes_muestra_tabla_vistas_y_metodo(
    datos_sinteticos, tmp_path, monkeypatch
):
    root = _redes_sinteticas(datos_sinteticos, tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(root))
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")

    at = _run()
    at.selectbox(key="diagnostico_campana").set_value(KHP_ID).run()

    assert not at.exception
    assert any("no es DMD" in item.value for item in at.info)
    assert len(at.get("plotly_chart")) == 2
    propias = [
        frame.value
        for frame in at.dataframe
        if "µg/m³ propia" in frame.value.columns
    ]
    assert len(propias) == 1 and len(propias[0]) == len(config.ALL_SERIES)
    tabla = _tabla_redes(at)
    assert len(tabla) == len(config.ALL_SERIES) * len(GRUPOS_REDES)
    assert tabla["valor"].round(3).eq(1.0).all()
    captions = [item.value for item in at.caption]
    assert any("Gradientes integrados" in texto for texto in captions)
    assert any("32 pasos" in texto for texto in captions)
    assert any("3 semillas" in texto for texto in captions)
    assert any("6.482 h" in texto for texto in captions)
    assert any("`x = 0, c = 0`" in texto for texto in captions)
    assert any("calendario" in texto and "Reparto" in texto for texto in captions)


def test_redes_x5_lee_su_carpeta(datos_sinteticos, tmp_path, monkeypatch):
    root = _redes_sinteticas(datos_sinteticos, tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(root))
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")

    at = _run()
    at.selectbox(key="diagnostico_campana").set_value(f"{KHP_ID}@x5").run()

    assert not at.exception
    tabla = _tabla_redes(at)
    assert tabla["valor"].round(3).eq(2.0).all()


def test_redes_sin_precalculo_muestra_el_comando(
    datos_sinteticos, tmp_path, monkeypatch
):
    root = _redes_sinteticas(datos_sinteticos, tmp_path, precalc_si=False)
    monkeypatch.setenv("SINCA_DATA_DIR", str(root))
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")

    at = _run()
    at.selectbox(key="diagnostico_campana").set_value(KHP_ID).run()

    assert not at.exception
    assert any(
        "precalc_redes.py" in item.value and KHP in item.value
        for item in at.error
    )


def test_redes_no_aplica_a_dmd(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")
    at = _run()

    at.selectbox(key="diagnostico_campana").set_value("dmd").run()

    assert not at.exception
    assert any(
        "aplica a los modelos `rl-khp-*` y `rl-ae-*`" in item.value
        for item in at.info
    )


@pytest.mark.real
@pytest.mark.skipif(
    len(CLAVES_REDES) != len(IDS_REDES)
    or not all((DATA / "precalc" / clave).is_dir() for clave in CLAVES_REDES),
    reason="sin el precálculo de redes real en data/",
)
def test_redes_smoke_real_los_siete(monkeypatch):
    st.cache_data.clear()
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    monkeypatch.setenv("DASH_PAGE", "modelos_diagnostico")

    incluidas, _ = cobertura.seccion(cobertura.DIAGNOSTICO, DATA)
    elegibles = {item.id for item in incluidas}
    assert set(IDS_REDES) <= elegibles

    claves = {
        modelo.id: visibles.clave(modelo, visibles.SIN_CALIBRAR)
        for modelo in visibles.cargar(DATA).modelos
        if modelo.id in IDS_REDES
    }
    at = AppTest.from_file(str(RUNNER), default_timeout=300)
    at.run()
    assert not at.exception
    for item in IDS_REDES:
        at.selectbox(key="diagnostico_campana").set_value(item).run()
        assert not at.exception, f"Redes falló con {item}: {at.exception}"
        assert len(at.get("plotly_chart")) == 2, item
        tabla = _tabla_redes(at)
        assert set(tabla["salida"]) == set(config.ALL_SERIES), item
        cruda = models.load_atribucion(claves[item])
        sumas = cruda.groupby("salida")["pct"].sum()
        assert (sumas - 100.0).abs().max() < 1e-6, item
    st.cache_data.clear()
