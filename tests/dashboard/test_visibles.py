"""Tests de `dashboard/calc/visibles.py` (design 1 y 2)."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from sinca.dashboard.calc import visibles


def _carpeta(root: Path, nombre: str, nombre_doc: str, modelo: str, *,
             descartada: bool = False) -> Path:
    folder = root / "training" / nombre
    folder.mkdir(parents=True)
    (folder / "campaign.json").write_text(
        json.dumps({"campana": nombre, "nombre": nombre_doc, "modelo": modelo}),
        encoding="utf-8",
    )
    (folder / "descartes.json").write_text(
        json.dumps(
            {
                "campana": {"motivo": "prueba", "fecha": "2026-12-01"}
                if descartada
                else None,
                "runs": {},
            }
        ),
        encoding="utf-8",
    )
    return folder


def _config(root: Path, visibles_lista, sin_selector=()) -> None:
    (root / "dashboard-modelos.json").write_text(
        json.dumps(
            {
                "visibles": list(visibles_lista),
                "sin_selector": list(sin_selector),
            }
        ),
        encoding="utf-8",
    )


def test_carga_resuelve_familia_selector_y_x5(tmp_path):
    ae = _carpeta(tmp_path, "rl-ae-mlp-20261219-2359", "rl-ae-mlp", "ae_dmd")
    _carpeta(tmp_path, "rl-khp-modal-20261219-2354", "rl-khp-modal", "koopman_hp")
    _carpeta(tmp_path, "dmd-sin-pesos-20261129-0125", "dmd-sin-pesos", "dmd")
    _carpeta(
        tmp_path,
        "dmd-cal-sin-pesos-20261202-0027",
        "dmd-cal-sin-pesos",
        "dmd_entradas",
    )
    _carpeta(tmp_path, "persistencia-20261127-2352", "persistencia", "persistencia")
    _config(
        tmp_path,
        [
            "rl-ae-mlp",
            "rl-khp-modal",
            "rl-khp-modal@x5",
            "dmd-sin-pesos",
            "dmd-cal-sin-pesos",
            "persistencia",
        ],
        sin_selector=["dmd-cal-sin-pesos", "persistencia"],
    )

    catalogo = visibles.cargar(tmp_path)

    assert catalogo.avisos == ()
    por_id = {modelo.id: modelo for modelo in catalogo.modelos}
    assert list(por_id) == [
        "rl-ae-mlp",
        "rl-khp-modal",
        "rl-khp-modal@x5",
        "dmd-sin-pesos",
        "dmd-cal-sin-pesos",
        "persistencia",
    ]
    assert por_id["rl-ae-mlp"].carpeta == ae
    assert por_id["rl-ae-mlp"].nombre == "rl-ae-mlp"
    assert por_id["rl-ae-mlp"].familia == "AE"
    assert por_id["rl-ae-mlp"].con_selector is True
    assert por_id["rl-ae-mlp"].x5 is False
    assert por_id["rl-khp-modal@x5"].nombre == "rl-khp-modal"
    assert por_id["rl-khp-modal@x5"].x5 is True
    assert por_id["rl-khp-modal@x5"].con_selector is True
    assert por_id["dmd-sin-pesos"].familia == "DMD"
    assert por_id["dmd-cal-sin-pesos"].familia == "DMDc"
    assert por_id["dmd-cal-sin-pesos"].con_selector is False
    assert por_id["persistencia"].familia == "Referencias"
    assert por_id["persistencia"].con_selector is False


def test_familia_segun_modelo(tmp_path):
    _carpeta(tmp_path, "a-20260101-0000", "a", "ae_dmd")
    _carpeta(tmp_path, "b-20260101-0000", "b", "koopman_hp")
    _carpeta(tmp_path, "c-20260101-0000", "c", "dmd")
    _carpeta(tmp_path, "d-20260101-0000", "d", "dmd_entradas")
    _carpeta(tmp_path, "e-20260101-0000", "e", "lightgbm_a")
    _config(tmp_path, ["a", "b", "c", "d", "e"])

    catalogo = visibles.cargar(tmp_path)

    assert {modelo.id: modelo.familia for modelo in catalogo.modelos} == {
        "a": "AE",
        "b": "Koopman",
        "c": "DMD",
        "d": "DMDc",
        "e": "Referencias",
    }


def test_repetida_toma_la_mas_nueva_no_descartada(tmp_path):
    _carpeta(
        tmp_path,
        "dmd-con-pesos-20261129-0055",
        "dmd-con-pesos",
        "dmd",
        descartada=True,
    )
    nueva = _carpeta(
        tmp_path, "dmd-con-pesos-20261129-0127", "dmd-con-pesos", "dmd"
    )
    _config(tmp_path, ["dmd-con-pesos"])

    catalogo = visibles.cargar(tmp_path)

    assert [modelo.carpeta for modelo in catalogo.modelos] == [nueva]


def test_nombre_sin_carpeta_avisa_y_omite(tmp_path):
    _carpeta(tmp_path, "dmd-20260101-0000", "dmd", "dmd")
    _config(tmp_path, ["dmd", "no-existe"])

    catalogo = visibles.cargar(tmp_path)

    assert [modelo.id for modelo in catalogo.modelos] == ["dmd"]
    assert len(catalogo.avisos) == 1
    assert "no-existe" in catalogo.avisos[0]


def test_tabla_selector_a_sufijo(tmp_path):
    _carpeta(tmp_path, "rl-khp-20260101-0000", "rl-khp", "koopman_hp")
    _carpeta(tmp_path, "dmd-20260101-0001", "dmd", "dmd")
    _config(
        tmp_path,
        ["rl-khp", "rl-khp@x5", "dmd"],
        sin_selector=["dmd"],
    )
    por_id = {modelo.id: modelo for modelo in visibles.cargar(tmp_path).modelos}

    assert visibles.SUFIJOS == {
        ("sin calibrar", False): "",
        ("V0", False): "v0",
        ("V2+V4+V1", False): "v241",
        ("sin calibrar", True): "x5",
        ("V0", True): "x5v0",
        ("V2+V4+V1", True): "x5v241",
    }
    base = por_id["rl-khp"]
    x5 = por_id["rl-khp@x5"]
    assert [visibles.clave(base, c) for c in visibles.CALIBRACIONES] == [
        "rl-khp-20260101-0000",
        "rl-khp-20260101-0000@v0",
        "rl-khp-20260101-0000@v241",
    ]
    assert [visibles.clave(x5, c) for c in visibles.CALIBRACIONES] == [
        "rl-khp-20260101-0000@x5",
        "rl-khp-20260101-0000@x5v0",
        "rl-khp-20260101-0000@x5v241",
    ]
    assert visibles.clave(por_id["dmd"]) == "dmd-20260101-0001"
    assert visibles.clave(por_id["dmd"], "V0") == "dmd-20260101-0001"


def test_etiqueta_con_y_sin_selector(tmp_path):
    _carpeta(tmp_path, "rl-khp-modal-20260101-0000", "rl-khp-modal", "koopman_hp")
    _carpeta(tmp_path, "dmd-con-pesos-20260101-0001", "dmd-con-pesos", "dmd")
    _config(
        tmp_path,
        ["rl-khp-modal", "rl-khp-modal@x5", "dmd-con-pesos"],
        sin_selector=["dmd-con-pesos"],
    )
    por_id = {modelo.id: modelo for modelo in visibles.cargar(tmp_path).modelos}

    assert visibles.etiqueta(por_id["rl-khp-modal"], "V2+V4+V1") == (
        "rl-khp-modal · V2+V4+V1"
    )
    assert visibles.etiqueta(por_id["rl-khp-modal@x5"], "sin calibrar") == (
        "rl-khp-modal@x5 · sin calibrar"
    )
    assert visibles.etiqueta(por_id["dmd-con-pesos"]) == "dmd-con-pesos"
    assert visibles.etiqueta(por_id["dmd-con-pesos"], "V0") == "dmd-con-pesos"


def test_sufijo_desconocido_falla(tmp_path):
    folder = _carpeta(tmp_path, "dmd-20260101-0000", "dmd", "dmd")
    modelo = visibles.Modelo(
        "dmd", "dmd", folder, False, True, "DMD"
    )

    with pytest.raises(ValueError):
        visibles.sufijo(modelo, "otra")
