"""Tests de `dashboard/calc/cobertura.py` (design 4)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from sinca.dashboard.calc import campaigns, cobertura, visibles
from sinca.dashboard.data import data_dir

RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"
HAY_TRAINING = (DATA / "training").is_dir()


def _campana(tmp_path, nombre: str, modelo: str, *, nombre_doc=None):
    folder = tmp_path / "training" / nombre
    folder.mkdir(parents=True)
    pd.DataFrame({"campana": [], "serie": []}).to_parquet(
        folder / "metricas.parquet", index=False
    )
    (folder / "resumen.json").write_text(
        json.dumps({"campana": nombre, "estado": "COMPLETA", "corridas": []}),
        encoding="utf-8",
    )
    (folder / "descartes.json").write_text(
        json.dumps({"campana": None, "runs": {}}), encoding="utf-8"
    )
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "nombre": nombre_doc or nombre.split("-2026")[0],
                "modelo": modelo,
                "params": {},
            }
        ),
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


def _log(folder, modelo: str = "dmd_entradas") -> None:
    zona = folder / "zona"
    zona.mkdir(exist_ok=True)
    (zona / "params.json").write_text(
        json.dumps({"modelo": modelo, "params": {"transformacion": "log1p"}}),
        encoding="utf-8",
    )


def _modelo(folder: Path) -> visibles.Modelo:
    return visibles.Modelo(
        id=folder.name,
        nombre=folder.name,
        carpeta=folder,
        x5=False,
        con_selector=True,
        familia=visibles.familia(folder),
    )


def test_particion_completa_en_cada_seccion(datos_sinteticos):
    catalogo = visibles.cargar(data_dir())
    esperados = {modelo.id for modelo in catalogo.modelos}

    for seccion in cobertura.SECCIONES:
        incluidas, excluidas = cobertura.seccion(seccion, data_dir())
        vistos = [item.id for item in incluidas] + [
            item.id for item, _ in excluidas
        ]
        assert len(vistos) == len(set(vistos))
        assert set(vistos) == esperados
        assert all(motivo for _, motivo in excluidas)


def test_descartadas_y_fallidas_no_entran(datos_sinteticos):
    training = datos_sinteticos["training"]
    esperadas = {
        modelo.carpeta.name for modelo in visibles.cargar(data_dir()).modelos
    }

    for seccion in cobertura.SECCIONES:
        incluidas, excluidas = cobertura.seccion(seccion, data_dir())
        vistas = {item.carpeta.name for item in incluidas} | {
            item.carpeta.name for item, _ in excluidas
        }
        assert training["descartada"] not in vistas
        assert training["sin_resumen"] not in vistas
        assert vistas <= esperadas


def test_modelos_incluye_todo_visible(datos_sinteticos):
    catalogo = visibles.cargar(data_dir())

    incluidas, excluidas = cobertura.seccion(cobertura.MODELOS, data_dir())

    assert [item.id for item in incluidas] == [item.id for item in catalogo.modelos]
    assert excluidas == ()


def test_motivo_sin_modos_dmd(tmp_path):
    folder = _campana(tmp_path, "lightgbm-b-20260101-0000", "lightgbm_b")

    assert cobertura.motivo(cobertura.DMD, _modelo(folder)) == (
        "sin modos DMD: modelo lightgbm_b"
    )


def test_motivo_ae_sin_hp_curvas(tmp_path):
    folder = _campana(tmp_path, "dmd-20260101-0000", "dmd")

    assert cobertura.motivo(cobertura.AE, _modelo(folder)) == (
        cobertura.MOTIVO_SIN_HP_CURVAS
    )


def test_koopman_en_modelos_y_fuera_del_resto(tmp_path):
    folder = _campana(tmp_path, "koop-gru-cal-20261210-0001", "koopman")
    modelo = _modelo(folder)

    assert cobertura.motivo(cobertura.MODELOS, modelo) is None
    assert cobertura.motivo(cobertura.DMD, modelo) == (
        "sin modos DMD: modelo koopman"
    )
    assert cobertura.motivo(cobertura.DIAGNOSTICO, modelo) == (
        cobertura.MOTIVO_NO_DMD
    )
    assert cobertura.motivo(cobertura.AE, modelo) == cobertura.MOTIVO_SIN_HP_CURVAS


def test_motivo_log_en_diagnostico_y_dmd_adentro(tmp_path):
    folder = _campana(tmp_path, "dmda-meteo-log-20260101-0000", "dmd_entradas")
    _archivo(folder, "modos.parquet")
    _archivo(folder, "operadores.npz", parquet=False)
    _log(folder)

    modelo = _modelo(folder)
    assert cobertura.motivo(cobertura.DMD, modelo) is None
    assert cobertura.motivo(cobertura.DIAGNOSTICO, modelo) == cobertura.MOTIVO_LOG


def test_motivo_ae_log_es_no_es_dmd(tmp_path):
    """Un AE queda fuera de Diagnóstico porque no es DMD."""
    folder = _campana(tmp_path, "aedmd-meteo-log-20260101-0000", "ae_dmd")
    _log(folder, "ae_dmd")

    assert cobertura.motivo(cobertura.DIAGNOSTICO, _modelo(folder)) == (
        cobertura.MOTIVO_NO_DMD
    )


def test_ae_con_operadores_queda_fuera_de_diagnostico(tmp_path):
    folder = _campana(tmp_path, "ae-20260101-0000", "ae_dmd")
    _archivo(folder, "operadores.npz", parquet=False)

    assert cobertura.motivo(cobertura.DIAGNOSTICO, _modelo(folder)) == (
        cobertura.MOTIVO_NO_DMD
    )


def _precalc_archivo(folder: Path, clave: str, archivo: str) -> None:
    path = folder.parent.parent / "precalc" / clave / archivo
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def test_familias_koopman_con_precalculo_y_ae_fuera(tmp_path):
    koop = _campana(tmp_path, "rl-khp-modal-20261219-2354", "koopman_hp")
    _archivo(koop, "operadores.npz", parquet=False)
    ae = _campana(tmp_path, "rl-ae-mlp-20261219-2359", "ae_dmd")
    _precalc_archivo(ae, ae.name, "energia.parquet")
    dmd = _campana(tmp_path, "dmd-20260101-0000", "dmd")
    _archivo(dmd, "modos.parquet")

    assert cobertura.motivo(cobertura.FAMILIAS, _modelo(koop)) is not None
    _precalc_archivo(koop, koop.name, "ventanas.parquet")
    assert cobertura.motivo(cobertura.FAMILIAS, _modelo(koop)) is None
    assert cobertura.motivo(cobertura.FAMILIAS, _modelo(ae)) == (
        cobertura.MOTIVO_AE_SIN_PHI
    )
    assert cobertura.motivo(cobertura.FAMILIAS, _modelo(dmd)) is None


def test_familias_koopman_x5_lee_su_carpeta(tmp_path):
    koop = _campana(tmp_path, "rl-khp-modal-20261219-2354", "koopman_hp")
    modelo = visibles.Modelo(
        id="rl-khp-modal@x5",
        nombre="rl-khp-modal",
        carpeta=koop,
        x5=True,
        con_selector=False,
        familia="Koopman",
    )
    _precalc_archivo(koop, koop.name, "ventanas.parquet")
    assert cobertura.motivo(cobertura.FAMILIAS, modelo) is not None

    _precalc_archivo(koop, f"{koop.name}@x5", "ventanas.parquet")
    assert cobertura.motivo(cobertura.FAMILIAS, modelo) is None


def test_energia_incluye_koopman_y_ae_con_precalculo(tmp_path):
    koop = _campana(tmp_path, "rl-khp-ridge-20261219-2355", "koopman_hp")
    ae = _campana(tmp_path, "rl-ae-conv-20261219-2356", "ae_dmd")
    dmd = _campana(tmp_path, "dmd-20260101-0000", "dmd")
    _archivo(dmd, "modos.parquet")

    assert cobertura.motivo(cobertura.ENERGIA, _modelo(koop)) is not None
    assert cobertura.motivo(cobertura.ENERGIA, _modelo(ae)) is not None
    assert cobertura.motivo(cobertura.ENERGIA, _modelo(dmd)) is None
    _precalc_archivo(koop, koop.name, "energia.parquet")
    _precalc_archivo(ae, ae.name, "energia.parquet")
    assert cobertura.motivo(cobertura.ENERGIA, _modelo(koop)) is None
    assert cobertura.motivo(cobertura.ENERGIA, _modelo(ae)) is None


def test_diagnostico_incluye_redes_de_koopman_y_ae(tmp_path):
    koop = _campana(tmp_path, "rl-khp-modal-20261219-2354", "koopman_hp")
    ae = _campana(tmp_path, "rl-ae-mlp-20261219-2359", "ae_dmd")
    redes = koop / "zona" / "redes"
    redes.mkdir(parents=True)
    (redes / "test_x1_sigmoide_s0_c30.pt").write_bytes(b"")

    assert cobertura.motivo(cobertura.DIAGNOSTICO, _modelo(koop)) is None
    assert cobertura.motivo(cobertura.DIAGNOSTICO, _modelo(ae)) == (
        cobertura.MOTIVO_NO_DMD
    )
    redes_ae = ae / "zona" / "redes"
    redes_ae.mkdir(parents=True)
    (redes_ae / "test_s0_c30.pt").write_bytes(b"")
    assert cobertura.motivo(cobertura.DIAGNOSTICO, _modelo(ae)) is None


def test_motivo_sin_operadores(tmp_path):
    folder = _campana(tmp_path, "dmd-20260101-0000", "dmd")
    _archivo(folder, "modos.parquet")

    modelo = _modelo(folder)
    assert cobertura.motivo(cobertura.DMD, modelo) is None
    assert cobertura.motivo(cobertura.DIAGNOSTICO, modelo) == "sin operadores"


def test_dinamica_acepta_hp_modos_y_operadores_de_ae(tmp_path):
    hp = _campana(tmp_path, "khp-20260101-0000", "koopman_hp")
    _archivo(hp, "hp_modos.parquet")
    sin_hp = _campana(tmp_path, "khp-sin-20260101-0001", "koopman_hp")
    ae = _campana(tmp_path, "ae-20260101-0002", "ae_dmd")
    _archivo(ae, "operadores.npz", parquet=False)
    ae_sin = _campana(tmp_path, "ae-sin-20260101-0003", "ae_dmd")

    assert cobertura.motivo(cobertura.DINAMICA, _modelo(hp)) is None
    assert cobertura.motivo(cobertura.DMD, _modelo(hp)) == (
        "sin modos DMD: modelo koopman_hp"
    )
    assert cobertura.motivo(cobertura.DINAMICA, _modelo(sin_hp)) == (
        "sin modos Koopman HP: modelo koopman_hp"
    )
    assert cobertura.motivo(cobertura.DINAMICA, _modelo(ae)) is None
    assert cobertura.motivo(cobertura.DINAMICA, _modelo(ae_sin)) == (
        "sin modos DMD: modelo ae_dmd"
    )


def test_linealidad_acepta_hp_linealidad_o_rho_dmd(tmp_path):
    dmd = _campana(tmp_path, "dmd-x-20260101-0000", "dmd")
    sin_rho = _campana(tmp_path, "dmd-y-20260101-0001", "dmd_entradas")
    hp = _campana(tmp_path, "khp-20260101-0002", "koopman_hp")
    _archivo(hp, "hp_linealidad.parquet")
    comparacion = tmp_path / "comparacion"
    comparacion.mkdir()
    pd.DataFrame({"campana": [dmd.name]}).to_parquet(
        comparacion / "rho-dmd-offline.parquet", index=False
    )

    assert cobertura.motivo(cobertura.LINEALIDAD, _modelo(dmd)) is None
    assert cobertura.motivo(cobertura.LINEALIDAD, _modelo(sin_rho)) == (
        "sin hp_linealidad: modelo dmd_entradas"
    )
    assert cobertura.motivo(cobertura.LINEALIDAD, _modelo(hp)) is None
    assert cobertura.motivo(cobertura.DMD, _modelo(hp)) == (
        "sin modos DMD: modelo koopman_hp"
    )


def test_modelos_no_excluye_control_ni_alterna(tmp_path):
    ctl = _campana(tmp_path, "calep-khp-lc-ctl-20261218-1502", "koopman_hp")
    (ctl / "campaign.json").write_text(
        json.dumps(
            {
                "campana": ctl.name,
                "nombre": "calep-khp-lc-ctl",
                "modelo": "koopman_hp",
                "params": {"calibracion": {"modo": "epoca", "control": True}},
            }
        ),
        encoding="utf-8",
    )

    assert cobertura.motivo(cobertura.MODELOS, _modelo(ctl)) is None


def test_seccion_ignora_ocultos(tmp_path):
    visible = _campana(tmp_path, "dmd-20260101-0000", "dmd", nombre_doc="dmd")
    _archivo(visible, "modos.parquet")
    oculta = _campana(tmp_path, "dmd-20260101-0001", "dmd", nombre_doc="otra")
    _archivo(oculta, "modos.parquet")
    (tmp_path / "dashboard-modelos.json").write_text(
        json.dumps({"visibles": ["dmd"], "sin_selector": []}),
        encoding="utf-8",
    )

    incluidas, excluidas = cobertura.seccion(cobertura.DMD, tmp_path)

    assert [item.carpeta.name for item in incluidas] == [visible.name]
    assert excluidas == ()


@pytest.mark.real
@pytest.mark.skipif(not HAY_TRAINING, reason="sin data/training real")
def test_particion_completa_con_datos_reales(monkeypatch):
    monkeypatch.setenv("SINCA_DATA_DIR", str(DATA))

    catalogo = visibles.cargar(DATA)
    esperados = {item.id for item in catalogo.modelos}
    assert len(esperados) == 20

    for seccion in cobertura.SECCIONES:
        incluidas, excluidas = cobertura.seccion(seccion, DATA)
        vistos = [item.id for item in incluidas] + [
            item.id for item, _ in excluidas
        ]
        assert len(vistos) == len(set(vistos)), f"{seccion}: repetidas"
        assert set(vistos) == esperados, f"{seccion}: no es partición"
        assert all(motivo for _, motivo in excluidas), f"{seccion}: motivo vacío"
