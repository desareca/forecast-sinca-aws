"""Tests de `dashboard/calc/cobertura.py` (design 2)."""
from __future__ import annotations

import json

import pandas as pd

from sinca.dashboard.calc import campaigns
from sinca.dashboard.calc import cobertura
from sinca.dashboard.data import data_dir


def _campana(tmp_path, nombre: str, modelo: str, *, resumen=None):
    folder = tmp_path / "training" / nombre
    folder.mkdir(parents=True)
    pd.DataFrame({"campana": [], "serie": []}).to_parquet(
        folder / "metricas.parquet", index=False
    )
    (folder / "resumen.json").write_text(
        json.dumps(resumen or {"campana": nombre, "estado": "COMPLETA", "corridas": []}),
        encoding="utf-8",
    )
    (folder / "descartes.json").write_text(
        json.dumps({"campana": None, "runs": {}}), encoding="utf-8"
    )
    (folder / "campaign.json").write_text(
        json.dumps({"campana": nombre, "modelo": modelo, "params": {}}),
        encoding="utf-8",
    )
    return folder


def _archivo(folder, nombre: str, *, parquet: bool = True) -> None:
    zona = folder / "zona"
    zona.mkdir(exist_ok=True)
    path = zona / nombre
    if parquet:
        pd.DataFrame({"ventana": []}).to_parquet(path, index=False)
    else:
        path.write_bytes(b"")


def _log(folder) -> None:
    zona = folder / "zona"
    zona.mkdir(exist_ok=True)
    (zona / "params.json").write_text(
        json.dumps({"modelo": "dmd_entradas", "params": {"transformacion": "log1p"}}),
        encoding="utf-8",
    )


def test_particion_completa_en_cada_seccion(datos_sinteticos):
    inventario = campaigns.listar(data_dir())
    nombres = [item.nombre for item in inventario.campanas]

    for seccion in cobertura.SECCIONES:
        incluidas, excluidas = cobertura.seccion(seccion, data_dir())
        vistos = [item.nombre for item in incluidas] + [
            item.nombre for item, _ in excluidas
        ]
        assert len(vistos) == len(set(vistos))
        assert sorted(vistos) == sorted(nombres)


def test_descartadas_y_fallidas_no_entran(datos_sinteticos):
    nombres = {item.nombre for item in campaigns.listar(data_dir()).campanas}

    for seccion in cobertura.SECCIONES:
        incluidas, excluidas = cobertura.seccion(seccion, data_dir())
        vistos = {item.nombre for item in incluidas} | {
            item.nombre for item, _ in excluidas
        }
        assert datos_sinteticos["training"]["descartada"] not in vistos
        assert datos_sinteticos["training"]["sin_resumen"] not in vistos
        assert vistos == nombres


def test_motivo_sin_modos_dmd(tmp_path):
    folder = _campana(tmp_path, "lightgbm-b-20260101-0000", "lightgbm_b")

    assert cobertura.motivo(cobertura.DMD, folder) == (
        "sin modos DMD: modelo lightgbm_b"
    )


def test_motivo_ae_sin_modos(tmp_path):
    folder = _campana(tmp_path, "aedmd-meteo-20260101-0000", "ae_dmd")
    _archivo(folder, "reconstruccion.parquet")

    assert cobertura.motivo(cobertura.DMD, folder) == "sin modos DMD: modelo ae_dmd"
    assert cobertura.motivo(cobertura.AE, folder) is None


def test_motivo_no_es_ae(tmp_path):
    folder = _campana(tmp_path, "dmd-20260101-0000", "dmd")

    assert cobertura.motivo(cobertura.AE, folder) == "no es AE"


def test_motivo_log_en_diagnostico_y_dmd_adentro(tmp_path):
    folder = _campana(tmp_path, "dmda-meteo-log-20260101-0000", "dmd_entradas")
    _archivo(folder, "modos.parquet")
    _archivo(folder, "operadores.npz", parquet=False)
    _log(folder)

    assert cobertura.motivo(cobertura.DMD, folder) is None
    assert cobertura.motivo(cobertura.DIAGNOSTICO, folder) == cobertura.MOTIVO_LOG


def test_motivo_ae_log_es_sin_operadores(tmp_path):
    """Iteración I9: un AE log no tiene operadores y no es un log con SHAP."""
    folder = _campana(tmp_path, "aedmd-meteo-log-20260101-0000", "ae_dmd")
    _log(folder)

    assert cobertura.motivo(cobertura.DIAGNOSTICO, folder) == (
        cobertura.MOTIVO_SIN_OPERADORES
    )


def test_motivo_sin_operadores(tmp_path):
    folder = _campana(tmp_path, "dmd-20260101-0000", "dmd")
    _archivo(folder, "modos.parquet")

    assert cobertura.motivo(cobertura.DMD, folder) is None
    assert cobertura.motivo(cobertura.DIAGNOSTICO, folder) == "sin operadores"


def test_modelos_incluye_todo(tmp_path):
    folders = [
        _campana(tmp_path, "persistencia-20260101-0000", "persistencia"),
        _campana(tmp_path, "lightgbm-a-20260101-0001", "lightgbm_a"),
    ]

    incluidas, excluidas = cobertura.cobertura(cobertura.MODELOS, folders)

    assert incluidas == tuple(folders)
    assert excluidas == ()


def test_alterna_solo_entra_a_modelos(tmp_path):
    folder = _campana(tmp_path, "dmd-log-20260101-0000", "dmd_entradas")
    _archivo(folder, "modos.parquet")
    _archivo(folder, "operadores.npz", parquet=False)

    assert cobertura.motivo(cobertura.MODELOS, folder, alterna=True) is None
    for seccion in (cobertura.DMD, cobertura.DIAGNOSTICO, cobertura.AE):
        assert cobertura.motivo(seccion, folder, alterna=True) == (
            cobertura.MOTIVO_ALTERNA
        )


def test_fixture_alterna_en_modelos_y_fuera_del_resto(datos_sinteticos):
    training = datos_sinteticos["training"]
    alternas = {f"{training['ae_log']}@bc", f"{training['dmd_log']}@bc"}

    incluidas, _ = cobertura.seccion(cobertura.MODELOS, data_dir())
    assert alternas <= {item.nombre for item in incluidas}

    for seccion in (cobertura.DMD, cobertura.DIAGNOSTICO, cobertura.AE):
        _, excluidas = cobertura.seccion(seccion, data_dir())
        motivos = {item.nombre: motivo for item, motivo in excluidas}
        assert alternas <= set(motivos)
        assert all(motivos[nombre] == cobertura.MOTIVO_ALTERNA for nombre in alternas)
