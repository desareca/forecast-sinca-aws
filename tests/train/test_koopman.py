"""Tests del modelo `koopman` (D55)."""
from __future__ import annotations

import subprocess
import sys


def test_koopman_no_importa_torch():
    codigo = (
        "import sys, sinca.train.koopman; "
        "assert 'torch' not in sys.modules, "
        "sorted(m for m in sys.modules if 'torch' in m)"
    )
    subprocess.run([sys.executable, "-c", codigo], check=True)


def test_constantes():
    from sinca.train import koopman

    assert koopman.K_PASOS == (1, 4, 8, 12, 16, 20, 24)
    assert koopman.D_KOOP == (64, 128)
    assert [config["d"] for config in koopman.CONFIGS_KOOP] == [64, 128]
    assert koopman.VENTANAS_PRUEBA == ("2023-07", "2024-01", "2024-10", "2025-04")
