"""Test real de Resumen de Calibración contra `calibracion-offline.parquet`."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from sinca.dashboard.calc import calibracion, visibles

RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"
OFFLINE = DATA / "comparacion" / "calibracion-offline.parquet"
HAY = (DATA / "training").is_dir() and OFFLINE.is_file()

CLAVES = {
    visibles.SIN_CALIBRAR: "sin",
    visibles.V0: "v0",
    visibles.V241: "v241",
}


@pytest.mark.real
@pytest.mark.skipif(not HAY, reason="sin data/training o calibracion-offline.parquet")
def test_rmse_pond_y_f1_coinciden_con_la_tabla_offline():
    catalogo = visibles.cargar(DATA)
    modelos = [modelo.id for modelo in catalogo.modelos if modelo.con_selector]
    offline = pd.read_parquet(OFFLINE).set_index("modelo")

    assert modelos
    for modelo_id in modelos:
        assert modelo_id in offline.index, modelo_id
        _, metricas = calibracion.metricas_versiones(DATA, modelo_id)
        fila = offline.loc[modelo_id]
        for version, clave in CLAVES.items():
            for tramo in calibracion.TRAMOS:
                metrica = metricas[version][tramo]
                assert metrica is not None, (modelo_id, version, tramo)
                assert metrica.rmse_pond == pytest.approx(
                    float(fila[f"{clave}_rmse_pond_{tramo}"]), abs=0.01
                ), (modelo_id, version, tramo, "rmse_pond")
                assert metrica.f1 == pytest.approx(
                    float(fila[f"{clave}_f1_{tramo}"]), abs=0.01
                ), (modelo_id, version, tramo, "f1")
