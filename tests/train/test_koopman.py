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


# --- Regla de epocas (design 11, D57) -----------------------------------------
CURVA = {
    0: 100.0,
    5: 90.0,
    10: 85.0,
    15: 83.5,
    20: 83.0,
    25: 82.5,
    30: 82.4,
}


def test_regla_epocas_del_escenario():
    from sinca.train import koopman

    assert koopman.regla_epocas(CURVA) == 30
    assert koopman.regla_epocas(sorted(CURVA.items())) == 30


def test_regla_epocas_mejora_justo_en_el_borde():
    from sinca.train import koopman

    # Epoca 10: mejora exactamente 1 %, no cuenta; la 15 si (empeora).
    curva = [(0, 100.0), (5, 95.0), (10, 99.0), (15, 98.8)]
    assert koopman.regla_epocas(curva) == 15


def test_regla_epocas_curva_que_no_se_aplana():
    from sinca.train import koopman

    curva = [(0, 100.0), (5, 81.0), (10, 65.0), (15, 52.0), (20, 41.0)]
    assert koopman.regla_epocas(curva) is None


def test_regla_epocas_ignora_antes_del_minimo():
    from sinca.train import koopman

    # La epoca 5 se aplana, pero no cuenta antes de `minimo`.
    curva = [(0, 100.0), (5, 99.5), (10, 98.0)]
    assert koopman.regla_epocas(curva) is None
