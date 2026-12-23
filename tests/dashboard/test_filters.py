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


def test_calibracion_previa_por_defecto_y_memoria():
    assert filters.calibracion_previa(_estado(), "rl-ae-mlp") == "sin calibrar"
    state = _estado(
        **{filters.MEMORIA_CALIBRACION: {"rl-ae-mlp": "V0"}}
    )
    assert filters.calibracion_previa(state, "rl-ae-mlp") == "V0"
    state = _estado(
        **{filters.MEMORIA_CALIBRACION: {"rl-ae-mlp": "otra"}}
    )
    assert filters.calibracion_previa(state, "rl-ae-mlp") == "sin calibrar"


def test_memorizar_calibracion_conserva_las_demas(monkeypatch):
    state = _estado(
        **{filters.MEMORIA_CALIBRACION: {"rl-ae-mlp": "V0"}}
    )
    monkeypatch.setattr(filters.st, "session_state", state)

    filters.memorizar_calibracion("rl-ae-conv", "V2+V4+V1")

    assert state[filters.MEMORIA_CALIBRACION] == {
        "rl-ae-mlp": "V0",
        "rl-ae-conv": "V2+V4+V1",
    }
