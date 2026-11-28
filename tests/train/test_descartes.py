"""Tests de `sinca.train.descartes` (formato y suma de items)."""
from __future__ import annotations

import json

import pytest

from sinca.ingest.store import Store
from sinca.train import descartes

FECHA = "2026-11-28T12:00:00"


def test_load_archivo_ausente_es_vacio(tmp_path):
    doc = descartes.load(tmp_path)

    assert doc == {"campana": None, "runs": {}}
    assert not descartes.campana_descartada(doc)
    assert descartes.runs_descartados(doc) == set()


def test_load_lee_el_archivo(tmp_path):
    raw = {
        "campana": None,
        "runs": {"pm25-enc": {"motivo": "timeout", "fecha": FECHA}},
    }
    (tmp_path / "descartes.json").write_text(json.dumps(raw), encoding="utf-8")

    doc = descartes.load(tmp_path)

    assert doc["runs"]["pm25-enc"]["motivo"] == "timeout"
    assert descartes.runs_descartados(doc) == {"pm25-enc"}


def test_load_s3_ausente_es_vacio(tmp_path):
    store = Store(str(tmp_path))

    doc = descartes.load_s3(store, "persistencia-20261127-2130")

    assert doc == {"campana": None, "runs": {}}


def test_add_campana_entera():
    doc = descartes.add(descartes.empty(), None, "timeout", FECHA)

    assert descartes.campana_descartada(doc)
    assert doc["campana"] == {"motivo": "timeout", "fecha": FECHA}
    assert doc["runs"] == {}


def test_add_un_run():
    doc = descartes.add(descartes.empty(), "pm25-enc", "timeout", FECHA)

    assert not descartes.campana_descartada(doc)
    assert descartes.runs_descartados(doc) == {"pm25-enc"}


def test_add_suma_sin_perder_items_previos():
    previo = descartes.add(descartes.empty(), "pm25-enc", "timeout", FECHA)

    doc = descartes.add(previo, "pm10-enc", "sin datos", FECHA)

    assert descartes.runs_descartados(doc) == {"pm25-enc", "pm10-enc"}
    assert doc["runs"]["pm25-enc"]["motivo"] == "timeout"
    assert descartes.runs_descartados(previo) == {"pm25-enc"}


def test_add_item_ya_descartado_no_pisa_el_motivo():
    previo = descartes.add(descartes.empty(), "pm25-enc", "timeout", FECHA)

    with pytest.raises(descartes.DescartesError, match="ya esta descartado"):
        descartes.add(previo, "pm25-enc", "otro motivo", FECHA)

    assert previo["runs"]["pm25-enc"]["motivo"] == "timeout"
