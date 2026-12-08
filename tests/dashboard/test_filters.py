"""Filtros de la barra lateral de Modelos (iteración I4)."""
from __future__ import annotations

from sinca.dashboard import filters


def _estado(**valores) -> dict:
    return dict(valores)


def test_restaura_grupo_y_campanas_tras_cambiar_de_pagina():
    state = _estado(
        **{
            filters.MEMORIA_GRUPO: "2026-12-07",
            filters.MEMORIA_CAMPANAS: ["a", "b"],
        }
    )

    filters.recordado(filters.CLAVE_GRUPO, filters.MEMORIA_GRUPO, ["Todos", "2026-12-07"], state)
    filters.recordado(filters.CLAVE_CAMPANAS, filters.MEMORIA_CAMPANAS, ["a", "b", "c"], state)

    assert state["modelos_grupo"] == "2026-12-07"
    assert state["modelos_campanas"] == ["a", "b"]


def test_campanas_restauradas_se_recortan_a_las_visibles():
    state = _estado(**{filters.MEMORIA_CAMPANAS: ["a", "b", "d"]})

    filters.recordado(filters.CLAVE_CAMPANAS, filters.MEMORIA_CAMPANAS, ["a", "b", "c"], state)

    assert state["modelos_campanas"] == ["a", "b"]


def test_grupo_que_ya_no_existe_no_se_restaura():
    state = _estado(**{filters.MEMORIA_GRUPO: "2026-01-01"})

    filters.recordado(filters.CLAVE_GRUPO, filters.MEMORIA_GRUPO, ["Todos", "2026-12-07"], state)

    assert "modelos_grupo" not in state


def test_sin_memoria_no_toca_el_estado():
    state = _estado()

    filters.recordado(filters.CLAVE_GRUPO, filters.MEMORIA_GRUPO, ["Todos"], state)
    filters.recordado(filters.CLAVE_CAMPANAS, filters.MEMORIA_CAMPANAS, ["a"], state)

    assert state == {}


def test_un_widget_con_valor_no_se_pisa():
    state = _estado(
        **{
            "modelos_grupo": "Todos",
            filters.MEMORIA_GRUPO: "2026-12-07",
        }
    )

    filters.recordado(filters.CLAVE_GRUPO, filters.MEMORIA_GRUPO, ["Todos", "2026-12-07"], state)

    assert state["modelos_grupo"] == "Todos"


def test_memoriza_una_copia_del_valor():
    state = _estado(**{"modelos_grupo": "Todos", "modelos_campanas": ["a", "b"]})

    filters.memorizar(filters.CLAVE_GRUPO, filters.MEMORIA_GRUPO, state)
    filters.memorizar(filters.CLAVE_CAMPANAS, filters.MEMORIA_CAMPANAS, state)

    assert state[filters.MEMORIA_GRUPO] == "Todos"
    assert state[filters.MEMORIA_CAMPANAS] == ["a", "b"]
    state["modelos_campanas"].append("c")
    assert state[filters.MEMORIA_CAMPANAS] == ["a", "b"]
