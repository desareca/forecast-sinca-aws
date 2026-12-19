"""Filtros de la barra lateral de Modelos (iteración I4)."""
from __future__ import annotations

from sinca.dashboard import filters

VISIBLES = ["a-20261207-0001", "b-20261207-0002"]


def _estado(**valores) -> dict:
    return dict(valores)


def test_sin_memoria_abre_con_el_default_del_grupo():
    state = _estado()

    assert filters.campanas_previas(state, "Todos", VISIBLES) == []
    assert filters.campanas_previas(state, "2026-12-07", VISIBLES) == VISIBLES


def test_el_mismo_grupo_recupera_las_campanas_de_la_memoria():
    state = _estado(
        **{
            filters.MEMORIA_GRUPO: "2026-12-07",
            filters.MEMORIA_CAMPANAS: ["b-20261207-0002"],
        }
    )

    assert filters.campanas_previas(state, "2026-12-07", VISIBLES) == [
        "b-20261207-0002"
    ]


def test_un_grupo_nuevo_ignora_la_memoria_del_anterior():
    state = _estado(
        **{
            filters.MEMORIA_GRUPO: "2026-11-27",
            filters.MEMORIA_CAMPANAS: ["persistencia-20261127-2352"],
        }
    )

    assert filters.campanas_previas(state, "2026-12-07", VISIBLES) == VISIBLES


def test_las_campanas_que_ya_no_estan_se_recortan():
    state = _estado(
        **{
            filters.MEMORIA_GRUPO: "2026-12-07",
            filters.MEMORIA_CAMPANAS: ["a-20261207-0001", "borrada-20261207-0003"],
        }
    )

    assert filters.campanas_previas(state, "2026-12-07", VISIBLES) == [
        "a-20261207-0001"
    ]


def test_memorizar_guarda_grupo_y_campanas(monkeypatch):
    state = _estado()
    monkeypatch.setattr(filters.st, "session_state", state)

    filters.memorizar("2026-12-07", list(VISIBLES))

    assert state[filters.MEMORIA_GRUPO] == "2026-12-07"
    assert state[filters.MEMORIA_CAMPANAS] == VISIBLES
    state[filters.MEMORIA_CAMPANAS].append("otra")
    assert state[filters.MEMORIA_CAMPANAS] == [*VISIBLES, "otra"]
    assert VISIBLES == ["a-20261207-0001", "b-20261207-0002"]


def test_calibrados_previos_por_defecto_y_memoria():
    assert filters.calibrados_previos(_estado()) == "Sí"
    assert filters.calibrados_previos(_estado(**{filters.MEMORIA_CALIBRADOS: "Solo"})) == "Solo"
    assert filters.calibrados_previos(_estado(**{filters.MEMORIA_CALIBRADOS: "otra"})) == "Sí"


def _nota_campaign(root, nombre: str, modelo: str, params: dict):
    import json

    folder = root / "training" / nombre
    folder.mkdir(parents=True)
    (folder / "campaign.json").write_text(
        json.dumps({"campana": nombre, "modelo": modelo, "params": params}),
        encoding="utf-8",
    )
    return folder


def test_notas_modelos_koopman_busqueda_y_ae_v241(tmp_path):
    _nota_campaign(
        tmp_path,
        "khp-mlp-lc-20261215-2228",
        "koopman_hp",
        {"fase": "busqueda"},
    )
    _nota_campaign(
        tmp_path,
        "cal-ae-b0-20261218-0238",
        "ae_dmd",
        {"calibracion": {"modo": "final"}},
    )

    assert filters.notas_modelos(
        ["khp-mlp-lc-20261215-2228"], tmp_path
    ) == [filters.NOTA_KOOPMAN_BUSQUEDA]
    assert filters.notas_modelos(
        ["cal-ae-b0-20261218-0238@v241"], tmp_path
    ) == [filters.NOTA_AE_V241]
    assert filters.notas_modelos(
        ["cal-ae-b0-20261218-0238@bc"], tmp_path
    ) == []
    assert filters.notas_modelos(
        ["persistencia-20261127-2352"], tmp_path
    ) == []
