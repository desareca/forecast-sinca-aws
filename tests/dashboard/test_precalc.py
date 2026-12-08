"""Tests del precálculo DMD: `calc/precalc.py` y `scripts/precalc_dmd.py`."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard.calc import (
    campaigns,
    dmd_shap,
    dmd_summary,
    empuje,
    familias,
    modes,
    precalc,
)
from sinca.ingest.store import Store
from sinca.train import partition

ROOT = Path(__file__).resolve().parents[2]
RUNNER = Path(__file__).with_name("_page_runner.py")
PAGINAS_PRECALC = (
    "dmd_resumen",
    "dmd_espectro",
    "dmd_estabilidad",
    "dmd_familias",
    "dmd_energia",
    "modelos_diagnostico",
)


def _cargar_script():
    path = ROOT / "scripts" / "precalc_dmd.py"
    spec = importlib.util.spec_from_file_location("precalc_dmd", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


precalc_dmd = _cargar_script()


@pytest.fixture()
def raiz(datos_sinteticos):
    """`data/` sintético con `precalc/` limpio antes y después."""
    root = datos_sinteticos["root"]
    carpeta = root / precalc.PRECALC_DIR
    if carpeta.exists():
        shutil.rmtree(carpeta)
    yield root
    if carpeta.exists():
        shutil.rmtree(carpeta)


def _arbol(root: Path) -> dict[str, int]:
    return {
        path.relative_to(root).as_posix(): path.stat().st_mtime_ns
        for path in root.rglob("*")
        if path.is_file()
    }


@pytest.fixture()
def copia(tmp_path, datos_sinteticos):
    """Copia de `data/` para romper una fuente sin tocar el fixture de sesión."""
    destino = tmp_path / "data"
    shutil.copytree(datos_sinteticos["root"], destino)
    carpeta = destino / precalc.PRECALC_DIR
    if carpeta.exists():
        shutil.rmtree(carpeta)
    return destino


def _zona(directory: Path, campana: str) -> Path:
    return directory / "training" / campana / "zona"


# --- calc/precalc.py (5.1) ----------------------------------------------------
def test_temporal_escribe_al_final(tmp_path):
    path = tmp_path / "x.json"

    with precalc.temporal(path) as tmp:
        tmp.write_text("hola", encoding="utf-8")
        assert not path.exists()
        assert tmp.exists()

    assert path.read_text(encoding="utf-8") == "hola"
    assert not (tmp_path / ".x.json").exists()


def test_temporal_no_deja_archivo_a_medias(tmp_path):
    path = tmp_path / "x.json"
    path.write_text("viejo", encoding="utf-8")

    with pytest.raises(RuntimeError):
        with precalc.temporal(path) as tmp:
            tmp.write_text("nuevo", encoding="utf-8")
            raise RuntimeError("corte")

    assert path.read_text(encoding="utf-8") == "viejo"
    assert not (tmp_path / ".x.json").exists()


def test_faltantes_y_leer_avisan_el_comando(tmp_path):
    assert precalc.faltantes(tmp_path, "c") == precalc.ARTEFACTOS
    with pytest.raises(precalc.PrecalcFaltante) as exc:
        precalc.leer(tmp_path, "c", precalc.SHAP_FILE)
    assert "precalc_dmd.py c" in str(exc.value)

    path = precalc.ruta(tmp_path, "c", precalc.SHAP_FILE)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x")

    assert precalc.leer(tmp_path, "c", precalc.SHAP_FILE) == path
    assert precalc.SHAP_FILE not in precalc.faltantes(tmp_path, "c")


def test_cambiadas_compara_mtime_y_tamano(tmp_path):
    a = tmp_path / "zona" / "operadores.npz"
    b = tmp_path / "zona" / "params.json"
    a.parent.mkdir()
    a.write_bytes(b"uno")
    b.write_text("{}", encoding="utf-8")
    doc = precalc.fuentes(tmp_path, {"a": a, "b": b})

    assert set(doc) == {"zona/operadores.npz", "zona/params.json"}
    precalc.escribir_fuentes(tmp_path, "c", doc)
    assert precalc.cambiadas(tmp_path, "c") == ()

    a.write_bytes(b"dos mas largo")
    assert precalc.cambiadas(tmp_path, "c") == ("zona/operadores.npz",)

    b.unlink()
    assert set(precalc.cambiadas(tmp_path, "c")) == {
        "zona/operadores.npz",
        "zona/params.json",
    }


def test_cambiadas_sin_fuentes_no_avisa(tmp_path):
    assert precalc.cambiadas(tmp_path, "c") == ()


# --- scripts/precalc_dmd.py (5.2) --------------------------------------------
def test_sin_argumentos_procesa_la_seccion_dmd(raiz, datos_sinteticos):
    nombres = precalc_dmd.campanas(raiz)
    training = datos_sinteticos["training"]

    assert set(nombres) == {
        training["dmd"],
        training["dmd_meteo_cal"],
        training["dmd_cal"],
        training["dmd_base96"],
        training["dmd_log"],
    }
    assert not set(training["baseline"]) & set(nombres)


def test_segunda_corrida_no_recalcula_ni_cambia_el_mtime(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]

    primero = precalc_dmd.procesar(raiz, campana)
    assert precalc.SHAP_FILE in primero["hechos"]
    assert precalc.CONDICION_FILE in primero["hechos"]
    shap_path = precalc.ruta(raiz, campana, precalc.SHAP_FILE)
    mtime = shap_path.stat().st_mtime_ns

    segundo = precalc_dmd.procesar(raiz, campana)

    assert segundo["hechos"] == []
    assert precalc.SHAP_FILE in segundo["omitidos"]
    assert shap_path.stat().st_mtime_ns == mtime


def test_retoma_tras_un_corte(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]
    precalc_dmd.procesar(raiz, campana)
    shap_path = precalc.ruta(raiz, campana, precalc.SHAP_FILE)
    mtime = shap_path.stat().st_mtime_ns
    precalc.ruta(raiz, campana, precalc.CONDICION_FILE).unlink()

    resultado = precalc_dmd.procesar(raiz, campana)

    assert resultado["hechos"] == [precalc.CONDICION_FILE]
    assert precalc.existe(raiz, campana, precalc.CONDICION_FILE)
    assert shap_path.stat().st_mtime_ns == mtime


def test_forzar_recalcula(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]
    precalc_dmd.procesar(raiz, campana)
    shap_path = precalc.ruta(raiz, campana, precalc.SHAP_FILE)
    viejo = 1_000_000_000
    os.utime(shap_path, ns=(viejo, viejo))

    resultado = precalc_dmd.procesar(raiz, campana, forzar=True)

    assert set(resultado["hechos"]) == set(precalc_dmd.plan(raiz, campana)[1])
    assert shap_path.stat().st_mtime_ns != viejo


def test_no_escribe_fuera_de_precalc(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd_meteo_cal"]
    antes = _arbol(raiz)

    precalc_dmd.procesar(raiz, campana)

    despues = _arbol(raiz)
    fuera = {
        clave: valor
        for clave, valor in despues.items()
        if not clave.startswith(f"{precalc.PRECALC_DIR}/")
    }
    assert fuera == antes
    assert precalc.existe(raiz, campana, precalc.SHAP_FILE)


# --- artefactos (5.3) ---------------------------------------------------------
def test_shap_igual_al_calculo_directo(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd_meteo_cal"]

    resultado = precalc_dmd.procesar(raiz, campana)

    assert precalc.SHAP_FILE in resultado["hechos"]
    shap = dmd_shap.leer(precalc.leer(raiz, campana, precalc.SHAP_FILE))
    directo = dmd_shap.cargar(Store(str(raiz)), _zona(raiz, campana), campana)

    assert shap.campana == campana
    assert shap.horas.equals(directo.horas)
    assert shap.salidas == directo.salidas
    assert [(g.serie, g.ini, g.fin, g.tipo) for g in shap.grupos] == [
        (g.serie, g.ini, g.fin, g.tipo) for g in directo.grupos
    ]
    np.testing.assert_allclose(shap.shap, directo.shap, rtol=0, atol=1e-6)
    np.testing.assert_allclose(shap.predicho, directo.predicho, rtol=0, atol=1e-6)
    np.testing.assert_allclose(shap.media, directo.media)
    assert shap.target is not None
    np.testing.assert_allclose(shap.suma(), shap.predicho, rtol=0, atol=1e-6)


def test_empuje_igual_al_calculo_directo(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd_meteo_cal"]

    resultado = precalc_dmd.procesar(raiz, campana)

    assert precalc.EMPUJE_FILE in resultado["hechos"]
    leido = pd.read_parquet(precalc.leer(raiz, campana, precalc.EMPUJE_FILE))
    directo = empuje.calcular(Store(str(raiz)), _zona(raiz, campana))
    pd.testing.assert_frame_equal(leido, directo, check_dtype=False)


def test_log1p_no_escribe_shap(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd_log"]

    resultado = precalc_dmd.procesar(raiz, campana)

    assert precalc.CONDICION_FILE in resultado["hechos"]
    assert not precalc.existe(raiz, campana, precalc.SHAP_FILE)
    assert not precalc.existe(raiz, campana, precalc.EMPUJE_FILE)


def test_calce_roto_no_escribe_el_shap(copia, datos_sinteticos, monkeypatch):
    monkeypatch.setenv("SINCA_DATA_DIR", str(copia))
    campana = datos_sinteticos["training"]["dmd"]
    zona = _zona(copia, campana)
    with np.load(zona / "operadores.npz") as data:
        arrays = {nombre: data[nombre].copy() for nombre in data.files}
    arrays["test_media"] = arrays["test_media"] + 1.0
    np.savez(zona / "operadores.npz", **arrays)

    resultado = precalc_dmd.procesar(copia, campana)

    assert any(precalc.SHAP_FILE in error for error in resultado["errores"])
    assert not precalc.existe(copia, campana, precalc.SHAP_FILE)
    assert precalc.existe(copia, campana, precalc.CONDICION_FILE)


# --- condición (5.4) ----------------------------------------------------------
def test_condicion_igual_al_calculo_directo(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]

    precalc_dmd.procesar(raiz, campana)

    doc = json.loads(
        precalc.leer(raiz, campana, precalc.CONDICION_FILE).read_text(
            encoding="utf-8"
        )
    )
    with np.load(_zona(raiz, campana) / "operadores.npz") as data:
        esperado = {
            nombre[:-2]: modes.condicion(data[nombre])
            for nombre in data.files
            if nombre.endswith("_K")
        }
    assert doc == pytest.approx(esperado)


# --- familias, formas y pares (6.1) ------------------------------------------
def _preparado_directo(raiz: Path, campana: str) -> familias.Preparado:
    """Familias armadas desde `operadores.npz`, como hoy en `models.py`."""
    with np.load(_zona(raiz, campana) / "operadores.npz") as data:
        orden = [*partition.windows(), partition.TEST_WINDOW]
        datos = {
            ventana: (data[f"{ventana}_K"], data[f"{ventana}_U"])
            for ventana in orden
            if f"{ventana}_K" in data.files and f"{ventana}_U" in data.files
        }
    return familias.cargar(datos)


def test_pares_igual_al_calculo_directo(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]

    resultado = precalc_dmd.procesar(raiz, campana)

    assert precalc.PARES_FILE in resultado["hechos"]
    leido = pd.read_parquet(precalc.leer(raiz, campana, precalc.PARES_FILE))
    directo = _preparado_directo(raiz, campana)
    pd.testing.assert_frame_equal(leido, directo.pares, check_dtype=False)


def test_formas_en_complex64_y_norma_1(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd_meteo_cal"]

    precalc_dmd.procesar(raiz, campana)

    directo = _preparado_directo(raiz, campana)
    with np.load(precalc.leer(raiz, campana, precalc.FORMAS_FILE)) as data:
        formas = {nombre: data[nombre] for nombre in data.files}

    assert set(formas) == {ventana.nombre for ventana in directo.ventanas}
    for ventana in directo.ventanas:
        assert formas[ventana.nombre].dtype == np.complex64
        np.testing.assert_allclose(
            np.linalg.norm(formas[ventana.nombre], axis=0), 1.0, rtol=0, atol=1e-5
        )


def test_familias_iguales_armadas_sin_formas(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]

    precalc_dmd.procesar(raiz, campana)

    ventanas = pd.read_parquet(precalc.leer(raiz, campana, precalc.VENTANAS_FILE))
    pares = pd.read_parquet(precalc.leer(raiz, campana, precalc.PARES_FILE))
    armado = familias.armar(ventanas, pares)
    directo = _preparado_directo(raiz, campana)

    assert all(ventana.formas is None for ventana in armado.ventanas)
    leidas = familias.familias(armado.ventanas, armado.pares, 0.9)
    esperadas = familias.familias(directo.ventanas, directo.pares, 0.9)
    assert [cadena.etiqueta for cadena in leidas] == [
        cadena.etiqueta for cadena in esperadas
    ]
    assert [cadena.persistencia for cadena in leidas] == [
        cadena.persistencia for cadena in esperadas
    ]


def test_forma_desde_formas_npz(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]

    precalc_dmd.procesar(raiz, campana)

    directo = _preparado_directo(raiz, campana)
    ultima = directo.ventanas[-1]
    with np.load(precalc.leer(raiz, campana, precalc.FORMAS_FILE)) as data:
        formas = data[ultima.nombre]

    esperada = familias.forma(ultima, 0, 2)
    leida = familias.forma(formas, 0, 2)
    pd.testing.assert_frame_equal(leida, esperada, check_dtype=False, atol=1e-5)


# --- estabilidad, energía y reparto (6.2) ------------------------------------
def _formas_phi(raiz: Path, campana: str) -> dict[str, np.ndarray]:
    with np.load(_zona(raiz, campana) / "operadores.npz") as data:
        orden = [*partition.windows(), partition.TEST_WINDOW]
        return {
            ventana: modes.formas_complejas(
                data[f"{ventana}_K"], data[f"{ventana}_U"]
            )
            for ventana in orden
            if f"{ventana}_K" in data.files and f"{ventana}_U" in data.files
        }


def test_estabilidad_igual_al_calculo_directo(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]

    precalc_dmd.procesar(raiz, campana)

    frame = pd.read_parquet(_zona(raiz, campana) / "modos.parquet")
    leido = pd.read_parquet(precalc.leer(raiz, campana, precalc.ESTABILIDAD_FILE))
    fila = leido[
        (leido["banda"] == modes.DIARIO) & (leido["modo"] == 1)
    ].reset_index(drop=True)
    directo = modes.estabilidad(frame, modes.DIARIO, 1)
    similitud = modes.similitudes(
        frame, _formas_phi(raiz, campana), modes.DIARIO, 1
    )

    pd.testing.assert_frame_equal(
        fila[list(modes.ESTABILIDAD_COLUMNS)], directo, check_dtype=False
    )
    np.testing.assert_allclose(
        fila["similitud"], similitud["similitud"].to_numpy(), rtol=0, atol=1e-12
    )


def test_energia_igual_al_calculo_directo(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]

    precalc_dmd.procesar(raiz, campana)

    frame = pd.read_parquet(_zona(raiz, campana) / "modos.parquet")
    temporada = pd.read_parquet(
        _zona(raiz, campana) / "modos_temporada.parquet"
    )
    leido = pd.read_parquet(precalc.leer(raiz, campana, precalc.ENERGIA_FILE))
    fila = leido[
        (leido["banda"] == modes.DIARIO) & (leido["modo"] == 1)
    ].reset_index(drop=True)
    directo = modes.energia_modo(frame, temporada, modes.DIARIO, 1)

    pd.testing.assert_frame_equal(
        fila[list(modes.ENERGIA_COLUMNS)], directo, check_dtype=False
    )


def test_reparto_igual_al_calculo_directo(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]

    precalc_dmd.procesar(raiz, campana)

    frame = pd.read_parquet(_zona(raiz, campana) / "modos.parquet")
    temporada = pd.read_parquet(
        _zona(raiz, campana) / "modos_temporada.parquet"
    )
    leido = pd.read_parquet(precalc.leer(raiz, campana, precalc.REPARTO_FILE))
    directo = modes.reparto_ventanas(frame, temporada)

    pd.testing.assert_frame_equal(leido, directo, check_dtype=False)


# --- espectro y resumen (6.3) -------------------------------------------------
def test_espectro_igual_a_modos_con_banda(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]

    precalc_dmd.procesar(raiz, campana)

    frame = pd.read_parquet(_zona(raiz, campana) / "modos.parquet")
    leido = pd.read_parquet(precalc.leer(raiz, campana, precalc.ESPECTRO_FILE))

    pd.testing.assert_frame_equal(leido, modes.con_banda(frame), check_dtype=False)


def test_resumen_igual_al_calculo_directo(raiz, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]

    precalc_dmd.procesar(raiz, campana)

    zona = _zona(raiz, campana)
    frame = pd.read_parquet(zona / "modos.parquet")
    temporada = pd.read_parquet(zona / "modos_temporada.parquet")
    with np.load(zona / "operadores.npz") as data:
        condicion = {
            nombre[:-2]: modes.condicion(data[nombre])
            for nombre in data.files
            if nombre.endswith("_K")
        }
    doc = json.loads(
        precalc.leer(raiz, campana, precalc.RESUMEN_FILE).read_text(
            encoding="utf-8"
        )
    )
    esperado = dmd_summary.valores(
        dmd_summary.Cifras(
            modos=frame,
            temporada=temporada,
            configs=json.loads(
                (zona / "configs.json").read_text(encoding="utf-8")
            ),
            condicion=condicion,
            info=campaigns.zona_info(raiz / "training" / campana),
        )
    )

    assert doc == esperado
    assert list(dmd_summary.frame({campana: doc}).columns) == list(
        dmd_summary.FILAS
    )


# --- fuentes (6.4) ------------------------------------------------------------
def test_fuentes_avisa_si_cambia_una_fuente(copia, datos_sinteticos):
    campana = datos_sinteticos["training"]["dmd"]

    precalc_dmd.procesar(copia, campana)

    doc = json.loads(
        precalc.leer(copia, campana, precalc.FUENTES_FILE).read_text(
            encoding="utf-8"
        )
    )
    zona = f"training/{campana}/zona"
    assert f"{zona}/modos.parquet" in doc
    assert any(nombre.startswith("validated/") for nombre in doc)
    assert precalc.cambiadas(copia, campana) == ()

    (copia / "training" / campana / "zona" / "configs.json").write_text(
        '{"otra": true}', encoding="utf-8"
    )

    assert precalc.cambiadas(copia, campana) == (f"{zona}/configs.json",)


# --- las páginas leen el precálculo (design 8) -------------------------------
def _pagina(pagina: str, timeout: int = 180) -> AppTest:
    at = AppTest.from_file(str(RUNNER), default_timeout=timeout)
    at.run()
    return at


def _generar(directory: Path) -> list[str]:
    nombres = precalc_dmd.campanas(directory)
    for nombre in nombres:
        resultado = precalc_dmd.procesar(directory, nombre)
        assert not resultado["errores"], resultado["errores"]
    return nombres


def test_models_lee_la_forma_de_una_ventana(precalc_dmd):
    from sinca.dashboard import models

    campana = precalc_dmd["training"]["dmd"]
    root = Path(precalc_dmd["root"])
    with np.load(precalc.leer(root, campana, precalc.FORMAS_FILE)) as data:
        ventana = data.files[0]
        esperada = data[ventana]

    np.testing.assert_array_equal(models.load_forma(campana, ventana), esperada)


def test_paginas_leen_sin_calcular(precalc_dmd, monkeypatch):
    """Con el precálculo, abrir las páginas no calcula nada (design 8)."""
    from sinca.train import zona_frame

    def fallar(*args, **kwargs):
        raise AssertionError("la página calculó al abrir")

    monkeypatch.setattr(dmd_shap, "cargar", fallar)
    monkeypatch.setattr(empuje, "calcular", fallar)
    monkeypatch.setattr(modes, "condicion", fallar)
    monkeypatch.setattr(familias, "cargar", fallar)
    monkeypatch.setattr(zona_frame, "load", fallar)
    st.cache_data.clear()

    for pagina in PAGINAS_PRECALC:
        monkeypatch.setenv("DASH_PAGE", pagina)
        at = _pagina(pagina)

        assert not at.exception, f"{pagina} falló: {at.exception}"
        assert not any(
            "Falta el precálculo" in item.value for item in at.error
        ), pagina


def test_precalculo_faltante_muestra_el_comando(copia, monkeypatch):
    nombres = _generar(copia)
    for nombre in nombres:
        precalc.ruta(copia, nombre, precalc.ESPECTRO_FILE).unlink()
    monkeypatch.setenv("SINCA_DATA_DIR", str(copia))
    monkeypatch.setenv("DASH_PAGE", "dmd_espectro")

    at = _pagina("dmd_espectro")

    assert not at.exception
    assert any(
        "Falta el precálculo" in item.value and "precalc_dmd.py" in item.value
        for item in at.error
    )


def test_fuente_cambiada_avisa_y_muestra_lo_guardado(copia, datos_sinteticos, monkeypatch):
    nombres = _generar(copia)
    campana = datos_sinteticos["training"]["dmd"]
    assert campana in nombres
    (copia / "training" / campana / "zona" / "configs.json").write_text(
        '{"otra": true}', encoding="utf-8"
    )
    monkeypatch.setenv("SINCA_DATA_DIR", str(copia))
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")
    st.cache_data.clear()

    at = _pagina("dmd_resumen", timeout=300)

    assert not at.exception
    assert any(
        "Cambiaron fuentes" in item.value and "--forzar" in item.value
        for item in at.warning
    )
    assert at.dataframe and not at.dataframe[0].value.empty
