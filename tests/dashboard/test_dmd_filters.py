"""Tests de la barra lateral y la página Resumen de DMD (design 8, tramo 2)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard import filters, models
from sinca.dashboard.calc import campaigns
from sinca.dashboard.calc import cobertura
from sinca.dashboard.calc import familias as calc_familias
from sinca.dashboard.calc import visibles
from sinca.dashboard.pages.dmd import espectro

RUNNER = Path(__file__).with_name("_page_runner.py")
AVISO = "Sin campañas de Dinámica"


def _dmd_fixture(datos_sinteticos) -> list[str]:
    """Campañas DMD del fixture en el orden del selector."""
    training = datos_sinteticos["training"]
    return [
        training["dmd"],
        training["dmd_base96"],
        training["dmd_cal"],
        training["dmd_meteo_cal"],
        training["dmd_log"],
    ]


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture(autouse=True)
def _precalc(precalc_dmd):
    """Las páginas DMD leen el precálculo del fixture (design 8)."""
    return precalc_dmd


def _run() -> AppTest:
    at = AppTest.from_file(str(RUNNER), default_timeout=180)
    at.run()
    return at


def _labels(at: AppTest) -> list[str]:
    return [item.label for item in at.selectbox]


def test_fuera_de_esta_seccion_lista_los_motivos(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = _run()

    assert not at.exception
    assert any(item.label.startswith("Fuera de esta sección") for item in at.expander)
    captions = [item.value for item in at.caption]
    assert any(
        "sin modos Koopman HP: modelo koopman_hp" in texto
        for texto in captions
    )
    assert not any("sin modos DMD: modelo ae_dmd" in texto for texto in captions)


def test_campana_log_muestra_el_aviso(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = _run()
    at.selectbox(key="dmd_campana").set_value(
        datos_sinteticos["training"]["dmd_log"]
    ).run()

    assert not at.exception
    assert any(
        "espacio log1p" in item.value and "no se comparan" in item.value
        for item in at.warning
    )
    # Iteración I14: el aviso va en la página, no en la barra lateral.
    assert not any(
        "espacio log1p" in item.value for item in at.sidebar.warning
    )


def _campana_sin_zona(root: Path, nombre: str = "lightgbm-x-20260101-0000") -> Path:
    """Campaña apta para Modelos pero sin `zona/` (no es DMD)."""
    folder = root / "training" / nombre
    folder.mkdir(parents=True)
    pd.DataFrame({"campana": [], "serie": []}).to_parquet(
        folder / "metricas.parquet", index=False
    )
    (folder / "resumen.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "estado": "COMPLETA",
                "corridas": [{"run": "pm25-plc2", "estado": "SUCCEEDED"}],
            }
        ),
        encoding="utf-8",
    )
    (folder / "descartes.json").write_text(
        json.dumps({"campana": None, "runs": {}}), encoding="utf-8"
    )
    return folder


def test_selector_ofrece_campanas_de_dinamica(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = _run()

    assert not at.exception
    selector = at.selectbox(key="dmd_campana")
    root = Path(datos_sinteticos["root"])
    incluidas, _ = cobertura.seccion(cobertura.DINAMICA, root)
    aptas = list(dict.fromkeys(visibles.clave(item) for item in incluidas))
    assert selector.options == [
        filters.opcion_sin_calibracion(root, nombre) for nombre in aptas
    ]
    assert set(_dmd_fixture(datos_sinteticos)) <= set(aptas)
    assert datos_sinteticos["training"]["ae_fija"] in aptas


def test_selector_filtra_por_familia(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = _run()

    grupo = at.selectbox(key="dmd_grupo")
    assert grupo.options[0] == campaigns.TODOS
    assert "DMDc" in grupo.options
    assert all("2026-01-01" not in opcion for opcion in grupo.options)

    grupo.set_value("DMDc").run()

    assert not at.exception
    root = Path(datos_sinteticos["root"])
    training = datos_sinteticos["training"]
    esperadas = [
        nombre
        for nombre in (
            training["dmd_base96"],
            training["dmd_cal"],
            training["dmd_meteo_cal"],
            training["dmd_log"],
        )
    ]
    assert at.selectbox(key="dmd_campana").options == [
        filters.opcion_sin_calibracion(root, nombre) for nombre in esperadas
    ]


def test_banda_y_modo_en_la_barra(monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = _run()

    assert at.selectbox(key="dmd_banda").options == ["diario", "semidiario", "lento"]
    assert at.selectbox(key="dmd_modo").value == 1
    assert "Ventana" not in _labels(at)


def test_espectro_agrega_la_ventana(monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_espectro")

    at = _run()

    assert not at.exception
    ventana = at.selectbox(key="dmd_ventana")
    assert ventana.value == "test"
    assert set(ventana.options) == {"2023-01", "2023-02", "2023-03", "test"}


def test_espectro_con_replicas(monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_espectro")

    at = _run()
    at.selectbox(key="dmd_ventana").set_value("2023-01").run()

    assert not at.exception


def test_espectro_aspecto_fijo():
    """`scaleanchor`: el círculo unitario se ve círculo; el zoom mantiene la forma."""
    ajuste = pd.DataFrame(
        {
            "lambda_re": [-1.4, 0.5],
            "lambda_im": [0.2, -0.9],
            "modulo": [1.41, 1.03],
            "periodo_h": [24.0, 12.0],
            "banda": ["diario", "semidiario"],
            "inestable": [False, False],
        }
    )

    figura = espectro._grafico(ajuste, pd.DataFrame())

    assert figura.layout.yaxis.scaleanchor == "x"
    assert figura.layout.yaxis.scaleratio == 1


def test_familia_y_semilla_solo_con_mas_de_un_valor(monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = _run()

    labels = _labels(at)
    assert "Familia" not in labels
    assert "Semilla" not in labels


def test_familia_multiple_se_ofrece(monkeypatch, datos_sinteticos, tmp_path):
    origen = Path(datos_sinteticos["root"]) / "training" / datos_sinteticos["training"]["dmd"]
    destino = tmp_path / "training" / "dmd-dos-familias"
    shutil.copytree(origen, destino)
    path = destino / "zona" / "modos.parquet"
    frame = pd.read_parquet(path)
    frame.loc[frame.index % 2 == 0, "familia"] = "ae-dmd"
    frame.to_parquet(path, index=False)
    origen_modelos = Path(datos_sinteticos["root"]) / "dashboard-modelos.json"
    (tmp_path / "dashboard-modelos.json").write_bytes(origen_modelos.read_bytes())
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = _run()

    assert not at.exception
    assert at.selectbox(key="dmd_familia").options == ["ae-dmd", "dmd"]


def test_sin_campanas_dmd_muestra_aviso(monkeypatch, tmp_path):
    _campana_sin_zona(tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = _run()

    assert not at.exception
    assert campaigns.listar_dmd(tmp_path).campanas == ()
    assert any(AVISO in item.value for item in at.info)


def test_familias_solo_campana_en_la_barra(monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_familias")

    at = _run()

    assert not at.exception
    claves = {item.key for item in at.selectbox}
    assert "dmd_campana" in claves
    assert {
        "dmd_banda",
        "dmd_modo",
        "dmd_familia",
        "dmd_semilla",
    }.isdisjoint(claves)


def test_familias_filtros_y_vistas(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_familias")

    at = _run()

    assert not at.exception
    assert at.radio(key="familias_umbral").value == 0.9
    assert at.selectbox(key="familias_persistencia").value == 30
    assert at.selectbox(key="familias_persistencia").options == [
        "3",
        "5",
        "10",
        "20",
        "30",
        "37",
    ]
    assert at.slider(key="familias_modulo").value == pytest.approx(0.85)
    assert any("Sin familias tras los filtros" in item.value for item in at.info)
    campana = at.selectbox(key="dmd_campana").value
    preparado = models.load_familias(campana)
    con_umbral = calc_familias.familias(
        preparado.ventanas,
        preparado.pares,
        0.9,
        persistencia_min=1,
    )
    maxima = max(cadena.persistencia for cadena in con_umbral)
    assert any(
        f"persistencia máxima con umbral 0.9 es {maxima}" in item.value
        for item in at.info
    )

    # El fixture trae 4 ventanas: ningún umbral de persistencia (10 a 37) deja
    # familias visibles, así que el aviso se mantiene.
    at.selectbox(key="familias_persistencia").set_value(10).run()

    assert not at.exception
    assert any("Sin familias tras los filtros" in item.value for item in at.info)
    assert any(
        f"persistencia máxima con umbral 0.9 es {maxima}" in item.value
        for item in at.info
    )


def test_resumen_compara_campanas(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = _run()

    assert not at.exception
    selector = at.multiselect(key="dmd_resumen_campanas")
    root = Path(datos_sinteticos["root"])
    incluidas, _ = cobertura.seccion(cobertura.DINAMICA, root)
    aptas = list(dict.fromkeys(visibles.clave(item) for item in incluidas))
    assert selector.value == aptas
    etapa = at.dataframe[0].value
    etiquetas = campaigns.etiquetas_tabla(selector.value)
    assert list(etapa.index) == [etiquetas[nombre] for nombre in selector.value]
    assert not any("sin calibrar" in etiqueta for etiqueta in etiquetas.values())
    assert "|λ| modo 1 diario (test)" in etapa.columns
    assert "Entradas" in etapa.columns
    meteo_cal = etiquetas[datos_sinteticos["training"]["dmd_meteo_cal"]]
    assert etapa.loc[meteo_cal, "Entradas"] == "meteo + calendario"
    ae = etiquetas[datos_sinteticos["training"]["ae_fija"]]
    assert etapa.loc[ae, "Entradas"] == "—"
    assert etapa.loc[ae, "Condición de W (test)"] == "—"
    assert etapa.loc[ae, "|λ| modo 1 diario (test)"] != "—"


def test_resumen_dinamica_altura_por_filas():
    from sinca.dashboard.pages.dmd import resumen as pagina_resumen

    assert pagina_resumen.altura_tabla(3) < pagina_resumen.altura_tabla(10)
    assert (
        pagina_resumen.altura_tabla(10) - pagina_resumen.altura_tabla(3)
        == pagina_resumen.ALTO_FILA * 7
    )


def test_resumen_sin_campanas_elegidas_avisa(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = _run()
    at.multiselect(key="dmd_resumen_campanas").set_value([]).run()

    assert not at.exception
    assert any("al menos una campaña" in item.value for item in at.info)
    assert not at.dataframe


def test_energia_muestra_empuje_del_calendario(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "dmd_energia")

    at = _run()
    at.selectbox(key="dmd_campana").set_value(
        datos_sinteticos["training"]["dmd_cal"]
    ).run()

    assert not at.exception
    assert "Empuje del calendario" in {item.value for item in at.subheader}
    assert not any("Sin calendario" in item.value for item in at.info)


def test_energia_sin_calendario_avisa(monkeypatch, datos_sinteticos):
    monkeypatch.setenv("DASH_PAGE", "dmd_energia")

    at = _run()
    at.selectbox(key="dmd_campana").set_value(
        datos_sinteticos["training"]["dmd"]
    ).run()

    assert not at.exception
    assert any("Sin calendario" in item.value for item in at.info)


@pytest.mark.parametrize("pagina", ["dmd_espectro", "dmd_estabilidad", "dmd_energia"])
@pytest.mark.parametrize("clave", ["dmd_meteo_cal", "dmd_base96"])
def test_paginas_de_modos_con_entradas(datos_sinteticos, monkeypatch, pagina, clave):
    monkeypatch.setenv("DASH_PAGE", pagina)

    at = _run()
    at.selectbox(key="dmd_campana").set_value(
        datos_sinteticos["training"][clave]
    ).run()

    assert not at.exception


def test_familias_forma_con_meteo_y_fixture(datos_sinteticos):
    from sinca.dashboard import models

    campana = datos_sinteticos["training"]["dmd_meteo_cal"]
    preparado = models.load_familias(campana)
    info = campaigns.zona_info(datos_sinteticos["root"] / "training" / campana)
    ventana = preparado.ventanas[-1].nombre

    tabla = calc_familias.forma(
        models.load_forma(campana, ventana),
        0,
        info.h,
        len(info.meteo),
        m=info.retardos_meteo,
    )

    mp = tabla[~tabla["serie"].str.startswith("meteo")]
    meteo = tabla[tabla["serie"].str.startswith("meteo")]
    assert mp.groupby("serie").size().eq(info.h).all()
    assert meteo.groupby("serie").size().eq(info.retardos_meteo).all()
    assert meteo["serie"].nunique() == len(info.meteo) == 5


def test_familias_pagina_con_meteo_sin_error(datos_sinteticos, monkeypatch):
    monkeypatch.setenv("DASH_PAGE", "dmd_familias")

    at = _run()
    at.selectbox(key="dmd_campana").set_value(
        datos_sinteticos["training"]["dmd_meteo_cal"]
    ).run()

    assert not at.exception
    assert not any("tramo 5" in item.value for item in at.info)



