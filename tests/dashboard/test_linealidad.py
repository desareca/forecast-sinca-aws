"""Tests sintéticos de Linealidad: ρ(k), brecha y cobertura (P8)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard import filters, models
from sinca.dashboard.calc import cobertura, linealidad, visibles
from sinca.dashboard.pages.dmd import linealidad as pagina_linealidad

RUNNER = Path(__file__).with_name("_page_runner.py")
RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"
HAY_REAL = (
    (DATA / "training").is_dir()
    and (DATA / "comparacion" / "rho-dmd-offline.parquet").is_file()
)


def _fila_lin(
    ventana: str = "2023-01",
    tramo: str = "valid",
    zona: str = "gec",
    variante: str = "aprendida",
    k: int = 1,
    num_lin: float = 1.0,
    quieto: float = 1.0,
    den_lin: float = 10.0,
    semilla: int = 0,
    combo: str = "x1_lineal",
    corte: int = 5,
) -> dict:
    return {
        "ventana": ventana,
        "tramo": tramo,
        "semilla": semilla,
        "combo": combo,
        "corte": corte,
        "zona": zona,
        "variante": variante,
        "k": k,
        "num_lin": num_lin,
        "den_lin": den_lin,
        "quieto": quieto,
        "n": 10,
    }


def test_rho_suma_ventanas_por_variante_y_den_lin():
    frame = pd.DataFrame(
        [
            _fila_lin(ventana="2023-01", k=1, num_lin=1.0, quieto=1.0, den_lin=10.0),
            _fila_lin(ventana="2023-02", k=1, num_lin=3.0, quieto=1.0, den_lin=20.0),
            _fila_lin(
                ventana="2023-01", variante="ridge", k=1, num_lin=2.0,
                quieto=2.0, den_lin=5.0,
            ),
            _fila_lin(ventana="2023-01", tramo="test", k=1, num_lin=100.0),
            _fila_lin(ventana="2023-01", zona="fuera", k=1, num_lin=100.0),
        ]
    )

    out = linealidad.rho(frame, tramo="valid", zona="gec")

    assert out["variante"].tolist() == ["aprendida", "ridge"]
    aprendida = out[out["variante"] == "aprendida"].iloc[0]
    assert aprendida["k"] == 1
    assert aprendida["rho"] == pytest.approx(math.sqrt(4.0 / 2.0))
    assert aprendida["den_lin"] == pytest.approx(30.0)
    ridge = out[out["variante"] == "ridge"].iloc[0]
    assert ridge["rho"] == pytest.approx(1.0)
    assert ridge["den_lin"] == pytest.approx(5.0)


def test_referencia_es_quieto_sobre_den_lin():
    frame = pd.DataFrame(
        [_fila_lin(k=1, num_lin=1.0, quieto=2.0, den_lin=4.0)]
    )

    out = linealidad.rho(frame, tramo="valid", zona="gec")

    assert out.iloc[0]["den_lin"] == pytest.approx(4.0)
    assert out.iloc[0]["referencia"] == pytest.approx(0.5)


def _fila_dmd(
    ventana: str = "2023-01",
    tramo: str = "valid",
    zona: str = "gec",
    version: str = "completo",
    k: int = 1,
    num: float = 1.0,
    quieto: float = 1.0,
) -> dict:
    return {
        "campana": "dmd-x-20260101-0000",
        "ventana": ventana,
        "tramo": tramo,
        "k": k,
        "zona": zona,
        "version": version,
        "num": num,
        "quieto": quieto,
        "n": 10,
    }


def test_rho_dmd_suma_ventanas_por_version_sin_den_lin():
    frame = pd.DataFrame(
        [
            _fila_dmd(ventana="2023-01", version="completo", num=3.0, quieto=1.0),
            _fila_dmd(ventana="2023-02", version="completo", num=1.0, quieto=1.0),
            _fila_dmd(version="mp", num=4.0, quieto=4.0),
            _fila_dmd(tramo="test", num=100.0),
            _fila_dmd(zona="fuera", num=100.0),
        ]
    )

    out = linealidad.rho_dmd(frame, tramo="valid", zona="gec")

    assert out["version"].tolist() == ["completo", "mp"]
    completo = out[out["version"] == "completo"].iloc[0]
    assert completo["k"] == 1
    assert completo["rho"] == pytest.approx(math.sqrt(4.0 / 2.0))
    assert "den_lin" not in out.columns
    assert out[out["version"] == "mp"].iloc[0]["rho"] == pytest.approx(1.0)

    solo_mp = linealidad.rho_dmd(
        frame, tramo="valid", zona="gec", versiones=["mp"]
    )
    assert solo_mp["version"].tolist() == ["mp"]


def test_rho_filtra_variante_semilla_y_corte():
    frame = pd.DataFrame(
        [
            _fila_lin(variante="aprendida", semilla=0, corte=5, num_lin=4.0),
            _fila_lin(variante="ridge", semilla=0, corte=5, num_lin=9.0),
            _fila_lin(variante="ridge", semilla=1, corte=5, num_lin=1.0),
            _fila_lin(variante="ridge", semilla=0, corte=15, num_lin=16.0),
        ]
    )

    out = linealidad.rho(
        frame,
        tramo="valid",
        zona="gec",
        variantes=["ridge"],
        semilla=0,
        corte=5,
    )

    assert len(out) == 1
    assert out.iloc[0]["variante"] == "ridge"
    assert out.iloc[0]["rho"] == pytest.approx(3.0)


def test_pre_ausente_con_nota():
    frame = pd.DataFrame([_fila_lin(), _fila_lin(variante="ridge")])

    assert linealidad.opciones_variante(frame) == ["aprendida", "ridge"]
    assert not linealidad.tiene_pre(frame)
    assert "pre" in linealidad.NOTA_PRE
    assert linealidad.tiene_pre(
        pd.concat([frame, pd.DataFrame([_fila_lin(variante="pre")])])
    )


def test_brecha_gap_y_claves_con_semilla_y_combo():
    frame = pd.DataFrame(
        [
            {
                "ventana": "2023-01", "tramo": "valid", "semilla": 0,
                "combo": "a", "corte": 5, "rmse_train": 10.0,
                "rmse_eval": 5.0,
            },
            {
                "ventana": "2023-01", "tramo": "valid", "semilla": 1,
                "combo": "a", "corte": 5, "rmse_train": 4.0,
                "rmse_eval": 8.0,
            },
            {
                "ventana": "test", "tramo": "test", "semilla": 0,
                "combo": "a", "corte": 5, "rmse_train": 2.0,
                "rmse_eval": 4.0,
            },
            {
                "ventana": "2023-01", "tramo": "valid", "semilla": 0,
                "combo": "b", "corte": 5, "rmse_train": 0.0,
                "rmse_eval": 4.0,
            },
        ]
    )

    out = linealidad.brecha(frame)

    assert {"semilla", "combo"} <= set(out.columns)
    assert len(out) == 4
    fila0 = out[
        (out["ventana"] == "2023-01")
        & (out["semilla"] == 0)
        & (out["combo"] == "a")
    ].iloc[0]
    assert fila0["gap"] == pytest.approx(0.5)
    fila_b = out[out["combo"] == "b"].iloc[0]
    assert math.isnan(fila_b["gap"])

    filtrado = linealidad.brecha(frame, semilla=0, corte=5)
    assert "semilla" not in filtrado.columns
    assert set(filtrado["ventana"]) == {"2023-01", "test"}
    test = filtrado[filtrado["tramo"] == "test"].iloc[0]
    assert test["gap"] == pytest.approx(2.0)


def _campana_lin(
    root: Path,
    nombre: str = "khp-lin-20260101-0000",
    *,
    con_corte: bool = True,
) -> Path:
    folder = root / "training" / nombre
    zona = folder / "zona"
    zona.mkdir(parents=True)
    (folder / "metricas.parquet").write_bytes(
        pd.DataFrame({"campana": [], "serie": []}).to_parquet(index=False)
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
    base = nombre.rsplit("-", 2)[0]
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "nombre": base,
                "modelo": "koopman_hp",
                "params": {"fase": "reajuste", "decoder": "lineal"},
                "series": "zona",
            }
        ),
        encoding="utf-8",
    )
    path = root / "dashboard-modelos.json"
    doc = (
        json.loads(path.read_text(encoding="utf-8"))
        if path.is_file()
        else {"visibles": [], "sin_selector": []}
    )
    if base not in doc["visibles"]:
        doc["visibles"].append(base)
    path.write_text(json.dumps(doc), encoding="utf-8")
    filas: list[dict] = []
    for ventana, tramo in (("2023-01", "valid"), ("2023-02", "valid"), ("test", "test")):
        for semilla in (0, 1):
            for zona_valor in ("gec", "fuera"):
                for variante in ("aprendida", "ridge"):
                    for k in (1, 2):
                        filas.append(
                            _fila_lin(
                                ventana=ventana,
                                tramo=tramo,
                                zona=zona_valor,
                                variante=variante,
                                k=k,
                                num_lin=float(k + semilla),
                                quieto=1.0 + 0.1 * semilla,
                                den_lin=10.0 * k,
                                semilla=semilla,
                                corte=5,
                            )
                        )
    pd.DataFrame(filas).to_parquet(zona / "hp_linealidad.parquet", index=False)
    if con_corte:
        cortes: list[dict] = []
        for ventana, tramo in (
            ("2023-01", "valid"),
            ("2023-02", "valid"),
            ("test", "test"),
        ):
            for semilla in (0, 1):
                cortes.append(
                    {
                        "ventana": ventana,
                        "tramo": tramo,
                        "semilla": semilla,
                        "combo": "x1_lineal",
                        "corte": 5,
                        "rmse_train": 8.0 + semilla,
                        "rmse_eval": 4.0 + semilla,
                        "n_train": 10,
                        "n_eval": 5,
                        "recortes": 0,
                        "rho_ridge": 0.99,
                    }
                )
        pd.DataFrame(cortes).to_parquet(zona / "hp_corte.parquet", index=False)
    return folder


def test_cobertura_linealidad_pide_hp_linealidad(tmp_path):
    con = _campana_lin(tmp_path, "khp-lin-20260101-0000", con_corte=False)
    sin = _campana_lin(tmp_path, "khp-sin-20260101-0001", con_corte=False)
    (sin / "zona" / "hp_linealidad.parquet").unlink()

    def modelo(folder):
        return visibles.Modelo(
            id=folder.name,
            nombre=folder.name,
            carpeta=folder,
            x5=False,
            con_selector=False,
            familia=visibles.familia(folder),
        )

    assert cobertura.motivo(cobertura.LINEALIDAD, modelo(con)) is None
    assert cobertura.motivo(cobertura.LINEALIDAD, modelo(sin)) == (
        "sin hp_linealidad: modelo koopman_hp"
    )
    assert cobertura.motivo(cobertura.DMD, modelo(con)) == (
        "sin modos DMD: modelo koopman_hp"
    )


@pytest.fixture(autouse=True)
def cache_limpia():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def test_pagina_linealidad_carga_rho_brecha_y_nota_pre(tmp_path, monkeypatch):
    _campana_lin(tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", "dmd_linealidad")

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()

    assert not at.exception
    captions = [item.value for item in at.caption]
    assert any("no se guarda" in texto for texto in captions)
    assert len(at.get("plotly_chart")) == 3
    tabla = at.dataframe[0].value
    assert "gap" in tabla.columns
    assert set(tabla["ventana"]) == {"2023-01", "2023-02", "test"}
    labels = [item.label for item in at.selectbox]
    assert "Corte" not in labels
    assert "Semilla" in labels


def test_pagina_linealidad_sin_hp_corte_lo_informa(tmp_path, monkeypatch):
    _campana_lin(tmp_path, con_corte=False)
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", "dmd_linealidad")

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()

    assert not at.exception
    assert any("no tiene `hp_corte.parquet`" in item.value for item in at.info)


def test_pagina_linealidad_abre_en_corte_final(tmp_path, monkeypatch):
    folder = _campana_lin(tmp_path)
    zona = folder / "zona"
    lineal = pd.read_parquet(zona / "hp_linealidad.parquet")
    repetida = lineal.assign(corte=30)
    pd.concat([lineal.assign(corte=20), repetida], ignore_index=True).to_parquet(
        zona / "hp_linealidad.parquet", index=False
    )
    corte = pd.read_parquet(zona / "hp_corte.parquet")
    pd.concat(
        [corte.assign(corte=20), corte.assign(corte=30)], ignore_index=True
    ).to_parquet(zona / "hp_corte.parquet", index=False)
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", "dmd_linealidad")

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()

    assert not at.exception
    assert at.selectbox(key="lin_corte").value == 30
    tabla = at.dataframe[0].value
    assert set(tabla["corte"]) == {30}


def _campana_dmd(root: Path) -> Path:
    nombre = "dmd-x-20260101-0000"
    folder = root / "training" / nombre
    (folder / "zona").mkdir(parents=True)
    (folder / "metricas.parquet").write_bytes(
        pd.DataFrame({"campana": [], "serie": []}).to_parquet(index=False)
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
                "nombre": "dmd-x",
                "modelo": "dmd",
                "params": {},
                "series": "zona",
            }
        ),
        encoding="utf-8",
    )
    path = root / "dashboard-modelos.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    if "dmd-x" not in doc["visibles"]:
        doc["visibles"].append("dmd-x")
    path.write_text(json.dumps(doc), encoding="utf-8")
    filas = [
        _fila_dmd(
            version=version,
            k=k,
            num=float(k),
            quieto=1.0,
        )
        for version in ("completo", "mp")
        for k in (1, 2)
    ]
    comparacion = root / "comparacion"
    comparacion.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(filas).to_parquet(
        comparacion / "rho-dmd-offline.parquet", index=False
    )
    return folder


def _campana_x5(root: Path) -> Path:
    folder = _campana_lin(root, "khp-x5-20260101-0000")
    filas = [
        _fila_lin(k=k, combo=combo, num_lin=float(k + indice))
        for indice, combo in enumerate(("x1_sigmoide", "x5_sigmoide"))
        for k in (1, 2)
    ]
    pd.DataFrame(filas).to_parquet(
        folder / "zona" / "hp_linealidad.parquet", index=False
    )
    cortes = [
        {
            "ventana": "2023-01",
            "tramo": "valid",
            "semilla": 0,
            "combo": combo,
            "corte": 5,
            "rmse_train": 8.0,
            "rmse_eval": 4.0,
        }
        for combo in ("x1_sigmoide", "x5_sigmoide")
    ]
    pd.DataFrame(cortes).to_parquet(
        folder / "zona" / "hp_corte.parquet", index=False
    )
    path = root / "dashboard-modelos.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    if "khp-x5@x5" not in doc["visibles"]:
        doc["visibles"].append("khp-x5@x5")
    path.write_text(json.dumps(doc), encoding="utf-8")
    return folder


def test_x5_filtra_combo_en_linealidad_y_corte_y_se_ofrece(tmp_path, monkeypatch):
    folder = _campana_x5(tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    st.cache_data.clear()
    base = folder.name

    x1 = models.load_hp_linealidad(base)
    x5 = models.load_hp_linealidad(f"{base}@x5")

    assert set(x1["combo"]) == {"x1_sigmoide"}
    assert set(x5["combo"]) == {"x5_sigmoide"}
    assert set(models.load_hp_corte(f"{base}@x5")["combo"]) == {"x5_sigmoide"}

    monkeypatch.setenv("DASH_PAGE", "dmd_linealidad")
    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()

    assert not at.exception
    selector = at.multiselect(key="lin_modelos")
    esperada = filters.opcion_sin_calibracion(tmp_path, f"{base}@x5")
    assert esperada in selector.options
    assert "sin calibrar" not in esperada
    selector.set_value([base, f"{base}@x5"]).run()
    assert not at.exception
    assert at.multiselect(key="lin_modelos").value == [base, f"{base}@x5"]


def test_figura_rho_superpone_varios_modelos():
    datos = pd.DataFrame(
        [
            {"k": 1, "variante": "aprendida", "rho": 0.5, "num": 1.0, "modelo": "m1"},
            {"k": 1, "variante": "ridge", "rho": 0.6, "num": 1.0, "modelo": "m1"},
            {"k": 1, "variante": "aprendida", "rho": 0.7, "num": 1.0, "modelo": "m2"},
        ]
    )

    fig = pagina_linealidad.figura_rho(datos, "variante")

    assert [traza.name for traza in fig.data] == [
        "m1 · aprendida",
        "m1 · ridge",
        "m2 · aprendida",
    ]
    assert [traza.y[0] for traza in fig.data] == pytest.approx([0.5, 0.6, 0.7])
    colores = [traza.line.color for traza in fig.data]
    assert len(set(colores)) == 3


def test_figura_rho_junta_hp_y_dmd_con_color_por_modelo_y_version():
    datos = pd.DataFrame(
        [
            {
                "k": 1, "variante": "aprendida", "rho": 0.5,
                "den_lin": 10.0, "modelo": "khp",
            },
            {
                "k": 1, "variante": "completo", "rho": 0.4,
                "num": 2.0, "modelo": "dmd",
            },
            {
                "k": 1, "variante": "mp", "rho": 0.6,
                "num": 3.0, "modelo": "dmd",
            },
        ]
    )

    fig = pagina_linealidad.figura_rho(datos, "variante")

    assert [traza.name for traza in fig.data] == [
        "khp · aprendida",
        "dmd · completo",
        "dmd · mp",
    ]
    assert [traza.y[0] for traza in fig.data] == pytest.approx([0.5, 0.4, 0.6])
    colores = [traza.line.color for traza in fig.data]
    assert len(set(colores)) == 3
    assert list(fig.data[0].customdata) == pytest.approx([10.0])
    assert list(fig.data[1].customdata) == pytest.approx([2.0])
    assert len({traza.yaxis for traza in fig.data}) == 1


def test_pagina_linealidad_junta_dmd_con_hp_en_un_grafico(tmp_path, monkeypatch):
    khp = _campana_lin(tmp_path)
    dmd = _campana_dmd(tmp_path)
    monkeypatch.setenv("SINCA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("DASH_PAGE", "dmd_linealidad")

    at = AppTest.from_file(str(RUNNER), default_timeout=120)
    at.run()
    at.multiselect(key="lin_modelos").set_value([khp.name, dmd.name]).run()

    assert not at.exception
    # rho (HP y DMD juntos), referencia y brecha.
    assert len(at.get("plotly_chart")) == 3


@pytest.mark.real
@pytest.mark.skipif(not HAY_REAL, reason="sin data/training o rho-dmd-offline")
def test_linealidad_real_carga_los_17(monkeypatch):
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))
    st.cache_data.clear()
    incluidas, _ = cobertura.seccion(cobertura.LINEALIDAD, DATA)
    claves = list(dict.fromkeys(visibles.clave(item) for item in incluidas))

    assert len(claves) == 17
    hp = [clave for clave in claves if models.hay_hp_linealidad(clave)]
    dmd = [clave for clave in claves if not models.hay_hp_linealidad(clave)]
    assert len(hp) == 7
    assert len(dmd) == 10
    for clave in hp:
        frame = models.load_hp_linealidad(clave)
        assert not frame.empty, clave
        if "@x5" in clave:
            assert set(frame["combo"]) == {"x5_sigmoide"}
    for clave in dmd:
        frame = models.load_rho_dmd(clave)
        assert not frame.empty, clave
        assert {"num", "quieto", "version"} <= set(frame.columns)
