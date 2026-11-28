"""Tests de `dashboard/calc/campaigns.py` (design 2)."""
from __future__ import annotations

import json

import pandas as pd

from sinca.dashboard.calc import campaigns


def _campana(
    root,
    nombre: str,
    resumen=None,
    *,
    metricas: bool = True,
    descartes: dict | None = None,
):
    folder = root / "training" / nombre
    folder.mkdir(parents=True)
    if metricas:
        pd.DataFrame({"campana": [], "serie": []}).to_parquet(
            folder / "metricas.parquet", index=False
        )
    if resumen is not None:
        (folder / "resumen.json").write_text(
            resumen if isinstance(resumen, str) else json.dumps(resumen),
            encoding="utf-8",
        )
    if descartes is not None:
        (folder / "descartes.json").write_text(json.dumps(descartes), encoding="utf-8")
    return folder


def _resumen(*estados: str, estado: str | None = None) -> dict:
    doc = {
        "campana": "x",
        "corridas": [{"run": f"r{index}", "estado": value} for index, value in enumerate(estados)],
    }
    if estado is not None:
        doc["estado"] = estado
    return doc


def test_sin_training_devuelve_vacio(tmp_path):
    inventario = campaigns.listar(tmp_path)

    assert inventario.campanas == ()
    assert inventario.avisos == ()


def test_lista_completa_y_deriva_estado(tmp_path):
    _campana(tmp_path, "completa", _resumen("SUCCEEDED", "SUCCEEDED"))
    _campana(tmp_path, "parcial", _resumen("SUCCEEDED", "FAILED"))

    inventario = campaigns.listar(tmp_path)

    assert [item.nombre for item in inventario.campanas] == ["completa", "parcial"]
    assert [item.estado for item in inventario.campanas] == [
        campaigns.COMPLETA,
        campaigns.PARCIAL,
    ]


def test_estado_leido_del_resumen(tmp_path):
    _campana(tmp_path, "con-estado", _resumen("FAILED", estado="COMPLETA"))

    inventario = campaigns.listar(tmp_path)

    assert inventario.campanas[0].estado == campaigns.COMPLETA


def test_fallida_no_aparece(tmp_path):
    _campana(tmp_path, "fallida", _resumen("FAILED", "FAILED"))

    assert campaigns.listar(tmp_path).campanas == ()


def test_descartada_no_aparece(tmp_path):
    _campana(
        tmp_path,
        "descartada",
        _resumen("SUCCEEDED"),
        descartes={"campana": {"motivo": "timeout", "fecha": "2026-11-28"}, "runs": {}},
    )
    _campana(
        tmp_path,
        "run-descartado",
        _resumen("SUCCEEDED"),
        descartes={"campana": None, "runs": {"pm25-enc": {"motivo": "x", "fecha": "y"}}},
    )

    assert campaigns.listar(tmp_path).campanas == ()


def test_sin_resumen_no_aparece(tmp_path):
    _campana(tmp_path, "sin-resumen", metricas=True)

    assert campaigns.listar(tmp_path).campanas == ()


def test_sin_metricas_no_aparece(tmp_path):
    _campana(tmp_path, "sin-metricas", _resumen("SUCCEEDED"), metricas=False)

    assert campaigns.listar(tmp_path).campanas == ()


def test_doble_codificado_se_lee(tmp_path):
    doble = json.dumps(json.dumps(_resumen("SUCCEEDED", "SUCCEEDED")))
    _campana(tmp_path, "doble", doble)

    inventario = campaigns.listar(tmp_path)

    assert [item.nombre for item in inventario.campanas] == ["doble"]
    assert inventario.campanas[0].estado == campaigns.COMPLETA


def test_resumen_ilegible_queda_fuera_con_aviso(tmp_path):
    folder = _campana(tmp_path, "rota", _resumen("SUCCEEDED"))
    (folder / "resumen.json").write_text("{ no es json", encoding="utf-8")

    inventario = campaigns.listar(tmp_path)

    assert inventario.campanas == ()
    assert any("rota" in aviso and "ilegible" in aviso for aviso in inventario.avisos)


def test_baseline_existentes_respeta_orden(tmp_path):
    for nombre in reversed(campaigns.BASELINE):
        _campana(tmp_path, nombre, _resumen("SUCCEEDED"))

    nombres = [item.nombre for item in campaigns.listar(tmp_path).campanas]

    assert campaigns.baseline_existentes(nombres) == list(campaigns.BASELINE)


def test_baseline_existentes_sin_las_tres(tmp_path):
    _campana(tmp_path, campaigns.BASELINE[1], _resumen("SUCCEEDED"))

    nombres = [item.nombre for item in campaigns.listar(tmp_path).campanas]

    assert campaigns.baseline_existentes(nombres) == [campaigns.BASELINE[1]]


def test_estado_derivado_sin_corridas_es_fallida():
    assert campaigns.estado({"corridas": []}) == campaigns.FALLIDA


def test_fixture_training_lista_el_baseline(datos_sinteticos):
    from sinca.dashboard.data import data_dir

    inventario = campaigns.listar(data_dir())

    assert sorted(item.nombre for item in inventario.campanas) == sorted(
        datos_sinteticos["training"]["baseline"]
    )
    assert sorted(item.estado for item in inventario.campanas) == [
        campaigns.COMPLETA,
        campaigns.COMPLETA,
        campaigns.COMPLETA,
    ]
