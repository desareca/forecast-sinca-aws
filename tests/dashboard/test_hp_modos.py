"""Tests de Koopman HP en Dinámica: conversión, bandas, filtros y cobertura."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard import filters
from sinca.dashboard.calc import cobertura, hp_modos, modes, visibles

RUNNER = Path(__file__).with_name("_page_runner.py")


def _fila(
    *,
    ventana: str = "2023-01",
    semilla: int = 0,
    combo: str = "x1_lineal",
    corte: int = 0,
    momento: str = "inicio",
    modo: int = 0,
    r: float = 0.95,
    theta: float = 2.0 * np.pi / 24.0,
) -> dict:
    return {
        "ventana": ventana,
        "semilla": semilla,
        "combo": combo,
        "corte": corte,
        "momento": momento,
        "modo": modo,
        "r": float(r),
        "theta": float(theta),
        "cond_P": 1.0,
    }


def test_conversion_a_lambda_periodo_y_vida_media():
    theta = 2.0 * np.pi / 24.0
    frame = pd.DataFrame([_fila(r=0.95, theta=theta)])

    out = hp_modos.preparar(frame)
    fila = out.iloc[0]

    assert fila["lambda_re"] == pytest.approx(0.95 * math.cos(theta))
    assert fila["lambda_im"] == pytest.approx(0.95 * math.sin(theta))
    assert fila["modulo"] == pytest.approx(0.95)
    assert fila["periodo_h"] == pytest.approx(24.0)
    assert fila["vida_media_h"] == pytest.approx(math.log(0.5) / math.log(0.95))
    assert fila["banda"] == modes.DIARIO


def test_lambda_real_theta_cero_es_lento_y_periodo_infinito():
    out = hp_modos.preparar(pd.DataFrame([_fila(r=0.98, theta=0.0)]))

    fila = out.iloc[0]
    assert np.isinf(fila["periodo_h"])
    assert fila["banda"] == modes.LENTO
    assert fila["vida_media_h"] == pytest.approx(math.log(0.5) / math.log(0.98))
    assert fila["lambda_im"] == pytest.approx(0.0)


def test_r_mayor_o_igual_a_uno_deja_vida_media_vacia():
    frame = pd.DataFrame([_fila(r=1.0), _fila(r=1.02, theta=0.5)])

    out = hp_modos.preparar(frame)

    assert out["vida_media_h"].isna().all()
    assert out["inestable"].tolist() == [False, True]


def test_solo_theta_no_negativo_y_modo_por_r_descendente():
    diario = 2.0 * np.pi / 24.0
    frame = pd.DataFrame(
        [
            _fila(modo=0, r=0.90, theta=diario),
            _fila(modo=1, r=0.99, theta=-diario),  # conjugado: se descarta
            _fila(modo=2, r=0.95, theta=diario),
            _fila(modo=3, r=0.91, theta=2.0 * np.pi / 12.0),
            _fila(modo=4, r=0.97, theta=0.0),
        ]
    )

    out = hp_modos.preparar(frame)

    assert (out["theta"] >= 0).all()
    assert len(out) == 4
    diario = out[out["banda"] == modes.DIARIO].sort_values("modo")
    assert diario["modo"].tolist() == [1, 2]
    assert diario["r"].tolist() == pytest.approx([0.95, 0.90])
    semi = out[out["banda"] == modes.SEMIDIARIO]
    assert semi["modo"].tolist() == [1]


def test_preparar_asigna_modo_por_ventana_y_contexto():
    frame = pd.DataFrame(
        [
            _fila(ventana="2023-01", semilla=0, r=0.90, theta=2 * np.pi / 24),
            _fila(ventana="2023-01", semilla=1, r=0.99, theta=2 * np.pi / 24),
            _fila(ventana="2023-02", semilla=0, r=0.92, theta=2 * np.pi / 24),
        ]
    )

    out = hp_modos.preparar(frame)

    s0 = out[(out["ventana"] == "2023-01") & (out["semilla"] == 0)]
    assert s0["modo"].tolist() == [1]
    s1 = out[(out["ventana"] == "2023-01") & (out["semilla"] == 1)]
    assert s1["modo"].tolist() == [1]


def test_filtros_corte_y_momento_en_la_seleccion():
    frame = pd.DataFrame(
        [
            _fila(corte=0, momento="inicio", r=0.95),
            _fila(corte=15, momento="15", r=0.91),
        ]
    )
    preparado = hp_modos.preparar(frame)
    seleccion = filters.DmdSeleccion(
        "campana", modes.DIARIO, 1, corte=15, momento="15"
    )

    out = seleccion.filtrar(preparado)

    assert len(out) == 1
    assert int(out.iloc[0]["corte"]) == 15
    assert out.iloc[0]["momento"] == "15"


def test_estabilidad_hp_por_ventana():
    frame = pd.DataFrame(
        [
            _fila(ventana="2023-01", corte=0, momento="inicio", r=0.95),
            _fila(ventana="2023-01", corte=0, momento="inicio", r=0.90),
            _fila(ventana="2023-02", corte=0, momento="inicio", r=0.97),
        ]
    )
    preparado = hp_modos.preparar(frame)

    tabla = hp_modos.estabilidad(preparado, modes.DIARIO, 1)

    assert tabla["ventana"].tolist() == ["2023-01", "2023-02"]
    assert tabla["modulo"].tolist() == pytest.approx([0.95, 0.97])
    assert tabla["periodo"].tolist() == pytest.approx([24.0, 24.0])
    assert tabla["vida_media"].tolist() == pytest.approx(
        [math.log(0.5) / math.log(0.95), math.log(0.5) / math.log(0.97)]
    )


def _campana_hp(tmp_path: Path) -> Path:
    nombre = "khp-sint-20260101-0000"
    folder = tmp_path / "training" / nombre
    zona = folder / "zona"
    zona.mkdir(parents=True)
    (folder / "metricas.parquet").write_bytes(
        pd.DataFrame({"campana": [], "serie": []}).to_parquet(path=None, index=False)
    )
    (folder / "resumen.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "estado": "COMPLETA",
                "corridas": [{"run": "zona", "estado": "SUCCEEDED"}],
            }
        ),
        encoding="utf-8",
    )
    (folder / "descartes.json").write_text(
        json.dumps({"campana": None, "runs": {}}), encoding="utf-8"
    )
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "nombre": "khp-sint",
                "modelo": "koopman_hp",
                "params": {"fase": "reajuste", "decoder": "lineal"},
                "series": "zona",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "dashboard-modelos.json").write_text(
        json.dumps({"visibles": ["khp-sint"], "sin_selector": ["khp-sint"]}),
        encoding="utf-8",
    )
    filas: list[dict] = []
    for ventana in ("2023-01", "2023-02", "test"):
        for semilla in (0, 1, 2):
            for corte, momento in ((0, "inicio"), (15, "15")):
                filas.append(
                    _fila(
                        ventana=ventana,
                        semilla=semilla,
                        corte=corte,
                        momento=momento,
                        r=0.95 - 0.01 * semilla,
                    )
                )
                filas.append(
                    _fila(
                        ventana=ventana,
                        semilla=semilla,
                        corte=corte,
                        momento=momento,
                        modo=1,
                        r=0.90,
                    )
                )
                filas.append(
                    _fila(
                        ventana=ventana,
                        semilla=semilla,
                        corte=corte,
                        momento=momento,
                        modo=2,
                        r=0.94 - 0.01 * semilla,
                        theta=2.0 * np.pi / 12.0,
                    )
                )
    pd.DataFrame(filas).to_parquet(zona / "hp_modos.parquet", index=False)
    return folder


def _campana_hp_x5(tmp_path: Path) -> Path:
    """Koopman HP visible con `@x5`: `hp_modos` trae los dos combos."""
    nombre = "rl-khp-ridge-20260101-0000"
    folder = tmp_path / "training" / nombre
    zona = folder / "zona"
    zona.mkdir(parents=True)
    pd.DataFrame({"campana": [], "serie": []}).to_parquet(
        folder / "metricas.parquet", index=False
    )
    (folder / "resumen.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "estado": "COMPLETA",
                "corridas": [{"run": "zona", "estado": "SUCCEEDED"}],
            }
        ),
        encoding="utf-8",
    )
    (folder / "descartes.json").write_text(
        json.dumps({"campana": None, "runs": {}}), encoding="utf-8"
    )
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "nombre": "rl-khp-ridge",
                "modelo": "koopman_hp",
                "params": {"fase": "fija", "decoder": "mlp"},
                "series": "zona",
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "dashboard-modelos.json").write_text(
        json.dumps(
            {
                "visibles": ["rl-khp-ridge", "rl-khp-ridge@x5"],
                "sin_selector": [],
            }
        ),
        encoding="utf-8",
    )
    filas = [
        _fila(
            ventana="test",
            semilla=0,
            combo=combo,
            corte=corte,
            momento=str(corte),
            modo=modo,
            r=r,
            theta=2.0 * np.pi / 24.0,
        )
        for combo, r in (("x1_sigmoide", 0.91), ("x5_sigmoide", 0.97))
        for corte in (10, 30)
        for modo in (0,)
    ]
    pd.DataFrame(filas).to_parquet(zona / "hp_modos.parquet", index=False)
    return folder


def test_load_hp_modos_filtra_combo_por_entrada(tmp_path, monkeypatch):
    from sinca.dashboard import models

    folder = _campana_hp_x5(tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))

    base = models.load_hp_modos(folder.name)
    x5 = models.load_hp_modos(f"{folder.name}@x5")

    assert set(base["combo"]) == {"x1_sigmoide"}
    assert set(x5["combo"]) == {"x5_sigmoide"}


def test_final_toma_corte_mayor_su_momento_y_primera_semilla():
    from sinca.dashboard.calc import hp_modos

    frame = pd.DataFrame(
        [
            {"ventana": "test", "semilla": 1, "corte": 30, "momento": "30", "r": 0.9, "theta": 0.0},
            {"ventana": "test", "semilla": 0, "corte": 30, "momento": "30", "r": 0.9, "theta": 0.0},
            {"ventana": "test", "semilla": 0, "corte": 30, "momento": "inicio", "r": 0.8, "theta": 0.0},
            {"ventana": "test", "semilla": 0, "corte": 10, "momento": "10", "r": 0.7, "theta": 0.0},
        ]
    )

    out = hp_modos.final(frame)

    assert set(out["corte"]) == {30}
    assert set(out["momento"]) == {"30"}
    assert set(out["semilla"]) == {0}


def test_resumen_incluye_koopman_con_combo_segun_entrada(tmp_path, monkeypatch):
    from sinca.dashboard.calc import dmd_summary

    _campana_hp_x5(tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", "dmd_resumen")

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()

    assert not at.exception
    tabla = at.dataframe[0].value
    assert set(tabla.index) == {"rl-khp-ridge", "rl-khp-ridge@x5"}
    assert tabla.loc["rl-khp-ridge", dmd_summary.LAMBDA] == "0.91"
    assert tabla.loc["rl-khp-ridge@x5", dmd_summary.LAMBDA] == "0.97"
    assert tabla.loc["rl-khp-ridge", dmd_summary.DIARIOS] == "1"
    assert tabla.loc["rl-khp-ridge", dmd_summary.CONFIG] == "—"
    assert tabla.loc["rl-khp-ridge", dmd_summary.ENERGIA] == "—"
    assert tabla.loc["rl-khp-ridge", dmd_summary.ENTRADAS] == "—"


def test_selector_dinamica_ofrece_x5_como_entrada_propia(tmp_path, monkeypatch):
    folder = _campana_hp_x5(tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", "dmd_espectro")

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()

    assert not at.exception
    selector = at.selectbox(key="dmd_campana")
    assert len(selector.options) == 2
    assert any("rl-khp-ridge@x5" in opcion for opcion in selector.options)
    assert not any("sin calibrar" in opcion for opcion in selector.options)
    assert "Combo" not in [item.label for item in at.selectbox]
    selector.set_value(f"{folder.name}@x5").run()
    assert not at.exception
    assert at.selectbox(key="dmd_campana").value == f"{folder.name}@x5"


def test_cobertura_dinamica_acepta_hp_y_dmd_distingue_por_pagina(tmp_path):
    hp = _campana_hp(tmp_path)
    sin_hp = tmp_path / "training" / "khp-vacio-20260101-0001"
    sin_hp.mkdir(parents=True)
    for nombre in ("metricas.parquet", "resumen.json", "descartes.json", "campaign.json"):
        origen = hp / nombre
        (sin_hp / nombre).write_bytes(origen.read_bytes())
    (sin_hp / "campaign.json").write_text(
        json.dumps(
            {
                "campana": sin_hp.name,
                "nombre": "khp-vacio",
                "modelo": "koopman_hp",
                "params": {"fase": "reajuste"},
                "series": "zona",
            }
        ),
        encoding="utf-8",
    )
    dmd = tmp_path / "training" / "dmd-sint-20260101-0002"
    dmd.mkdir(parents=True)
    for nombre in ("metricas.parquet", "resumen.json", "descartes.json"):
        (dmd / nombre).write_bytes((hp / nombre).read_bytes())
    (dmd / "campaign.json").write_text(
        json.dumps(
            {
                "campana": dmd.name,
                "modelo": "dmd",
                "params": {},
                "series": "zona",
            }
        ),
        encoding="utf-8",
    )
    (dmd / "zona").mkdir()
    pd.DataFrame({"ventana": []}).to_parquet(dmd / "zona" / "modos.parquet")

    def modelo(folder, nombre):
        return visibles.Modelo(
            id=nombre,
            nombre=nombre,
            carpeta=folder,
            x5=False,
            con_selector=False,
            familia=visibles.familia(folder),
        )

    hp_modelo = modelo(hp, "khp-sint")
    sin_hp_modelo = modelo(sin_hp, "khp-vacio")
    dmd_modelo = modelo(dmd, "dmd-sint")

    assert cobertura.motivo(cobertura.DINAMICA, hp_modelo) is None
    assert cobertura.motivo(cobertura.DMD, hp_modelo) == (
        "sin modos DMD: modelo koopman_hp"
    )
    assert cobertura.motivo(cobertura.DINAMICA, sin_hp_modelo) == (
        "sin modos Koopman HP: modelo koopman_hp"
    )
    assert cobertura.motivo(cobertura.DINAMICA, dmd_modelo) is None
    assert cobertura.motivo(cobertura.DMD, dmd_modelo) is None


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def test_sidebar_hp_ofrece_semilla_corte_y_momento_sin_familia(
    tmp_path, monkeypatch
):
    _campana_hp(tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", "dmd_espectro")

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()

    assert not at.exception
    labels = [item.label for item in at.selectbox]
    assert "Semilla" in labels
    assert "Corte" in labels
    assert "Momento" in labels
    assert "Familia" not in labels
    assert at.selectbox(key="hp_ventana").value == "test"
    assert set(at.selectbox(key="hp_corte").options) == {"0", "15"}
    assert set(at.selectbox(key="hp_momento").options) == {"15", "inicio"}
    assert at.selectbox(key="hp_corte").value == 15
    assert at.selectbox(key="hp_momento").value == "15"
    at.selectbox(key="hp_corte").set_value(0).run()
    assert not at.exception
    assert at.selectbox(key="hp_momento").value == "inicio"
    at.selectbox(key="hp_corte").set_value(15).run()
    assert not at.exception
    assert at.selectbox(key="hp_momento").value == "15"


@pytest.mark.parametrize("pagina", ["dmd_espectro", "dmd_estabilidad"])
def test_paginas_hp_cargan_sin_precalc(tmp_path, monkeypatch, pagina):
    _campana_hp(tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", pagina)

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()

    assert not at.exception


def test_estabilidad_hp_muestra_vida_media_y_aviso_sin_bootstrap(
    tmp_path, monkeypatch
):
    _campana_hp(tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", "dmd_estabilidad")

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()

    assert not at.exception
    assert any("no tiene bootstrap ni Φ" in item.value for item in at.info)


def test_espectro_hp_avisa_sin_peso_por_serie(tmp_path, monkeypatch):
    _campana_hp(tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", "dmd_espectro")

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()

    assert not at.exception
    assert any("no guarda peso por serie" in item.value for item in at.info)


def test_energia_y_familias_avisan_koopman_sin_peso(tmp_path, monkeypatch):
    _campana_hp(tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", "dmd_energia")

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()

    assert not at.exception
    assert any("no trae peso por serie ni Φ" in item.value for item in at.caption)
