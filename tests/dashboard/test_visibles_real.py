"""Test real de `dashboard/calc/visibles.py` (tramo 1, tarea 1.4)."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from sinca.dashboard.calc import campaigns, visibles
from sinca.train import compare, config, descartes

RAIZ = Path(__file__).resolve().parents[2]
DATA = RAIZ / "data"
HAY_TRAINING = (DATA / "training").is_dir()


@pytest.mark.real
@pytest.mark.skipif(not HAY_TRAINING, reason="sin data/training real")
def test_visibles_reales_resuelven_carpeta_y_archivos():
    catalogo = visibles.cargar(DATA)

    assert catalogo.avisos == ()
    assert len(catalogo.modelos) == 20
    assert sum(modelo.con_selector for modelo in catalogo.modelos) == 14
    assert Counter(modelo.familia for modelo in catalogo.modelos) == {
        "AE": 3,
        "Koopman": 4,
        "DMD": 2,
        "DMDc": 8,
        "Referencias": 3,
    }

    for modelo in catalogo.modelos:
        carpeta = modelo.carpeta
        assert carpeta.is_dir(), modelo.id
        doc = campaigns.campaign_doc(carpeta)
        desc = descartes.load(carpeta)
        descartados = descartes.runs_descartados(desc)
        runs = [
            str(item.get("run"))
            for item in config.series_runs(doc)
            if str(item.get("run")) not in descartados
        ]
        assert runs, f"{modelo.id}: sin runs vigentes"
        zona = carpeta / campaigns.ZONA_DIR
        if modelo.con_selector:
            assert (zona / "calibracion_v0.json").is_file(), modelo.id
            assert (zona / "calibracion_v241.json").is_file(), modelo.id
            calibraciones = visibles.CALIBRACIONES
        else:
            calibraciones = (visibles.SIN_CALIBRAR,)
        for calibracion in calibraciones:
            sufijo = visibles.sufijo(modelo, calibracion)
            archivo = (
                "predictions.parquet"
                if sufijo == ""
                else compare.ALTERNAS[sufijo]
            )
            for run in runs:
                assert (carpeta / run / archivo).is_file(), (
                    f"{modelo.id} · {calibracion}: falta {run}/{archivo}"
                )
