"""Tests del modelo `koopman_hp` (D58-D60)."""
from __future__ import annotations

import subprocess
import sys

import pytest


def test_koopman_hp_no_importa_torch():
    codigo = (
        "import sys, sinca.train.koopman_hp; "
        "assert 'torch' not in sys.modules, "
        "sorted(m for m in sys.modules if 'torch' in m)"
    )
    subprocess.run([sys.executable, "-c", codigo], check=True)


def test_constantes():
    from sinca.train import koopman_hp

    assert koopman_hp.CORTES == (15, 30, 45, 60)
    assert koopman_hp.FACTORES_W_LIN == (1, 5, 20)
    assert koopman_hp.PARAMS_R == ("sigmoide", "exp")
    assert koopman_hp.E0_HP == 30
    assert koopman_hp.K_PASOS == (1, 4, 8, 12, 16, 20, 24)
    assert koopman_hp.VENTANAS_PRUEBA_HP == (
        "2023-07",
        "2024-01",
        "2024-10",
        "2025-04",
    )


def test_seis_combos():
    from sinca.train import koopman_hp

    combos = {
        (combo["w_lin_factor"], combo["param_r"]) for combo in koopman_hp.COMBOS_HP
    }
    assert len(koopman_hp.COMBOS_HP) == 6
    assert len(combos) == 6
    assert combos == {
        (factor, param_r)
        for factor in koopman_hp.FACTORES_W_LIN
        for param_r in koopman_hp.PARAMS_R
    }


def test_model_pendiente():
    from sinca.train import koopman_hp

    with pytest.raises(NotImplementedError):
        koopman_hp.model(None, {})
