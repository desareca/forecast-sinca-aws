"""Tests de `dashboard/calc/ae.py` (design 9, tramo 9)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc import ae, cobertura
from sinca.dashboard.data import data_dir
from sinca.ingest.config import TIMEZONE
from sinca.train import config, partition


def _folder(datos_sinteticos, clave: str):
    return data_dir() / "training" / datos_sinteticos["training"][clave]


# --- 9.1 Selector y lectores tolerantes --------------------------------------
def test_listar_ae_incluye_las_ae_y_excluye_con_motivo(datos_sinteticos):
    training = datos_sinteticos["training"]
    incluidas, excluidas = ae.listar_ae(data_dir())

    nombres = {item.nombre for item in incluidas}
    assert {training["ae_fija"], training["ae_gec"], training["ae_log"]} <= nombres
    motivos = {item.nombre: motivo for item, motivo in excluidas}
    assert motivos[training["dmd"]] == cobertura.MOTIVO_NO_AE


def test_lectores_tolerantes(datos_sinteticos):
    fija = _folder(datos_sinteticos, "ae_fija")
    gec = _folder(datos_sinteticos, "ae_gec")

    assert ae.leer_configs(fija)["configs"]
    assert ae.leer_entrenamiento(fija)["semillas"]
    assert ae.leer_curvas(fija) == {}
    assert ae.leer_curvas(gec)["busqueda"]
    assert ae.leer_configs(data_dir() / "training" / "no-existe") == {}
