"""Tests sintéticos de Linealidad: ρ(k), brecha y cobertura (P8)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from sinca.dashboard.calc import cobertura, linealidad, visibles

RUNNER = Path(__file__).with_name("_page_runner.py")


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
