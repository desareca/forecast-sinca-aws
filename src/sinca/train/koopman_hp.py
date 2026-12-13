"""Koopman con hiperparametros (`koopman_hp`, D58-D60).

`torch` se importa dentro de las funciones, igual que `koopman`, para que
`config.py` registre el modelo sin cargar la dependencia. Estado de entrada: el
de `ae_dmd` (`dmdc.states_in`); el calendario entra solo por `B` y la meteo por
el encoder.
"""
from __future__ import annotations

import numpy as np

from . import aedmd, metrics

SERIES_MP = aedmd.SERIES_MP  # 6
SERIES_METEO = aedmd.SERIES_METEO  # 5

# Cortes de la corrida de 60 epocas (design 5).
CORTES: tuple[int, ...] = (15, 30, 45, 60)
# Factores de `w_lin_base` y parametrizaciones de `r` (design 1).
FACTORES_W_LIN: tuple[int, ...] = (1, 5, 20)
PARAMS_R: tuple[str, ...] = ("sigmoide", "exp")
# Epocas del AE beta 0 del precalentado (design 4).
E0_HP = 30
# Pasos de la perdida de prediccion y de los diagnosticos (design 5).
K_PASOS: tuple[int, ...] = (1, 4, 8, 12, 16, 20, 24)
# Ventanas de la prueba corta (design 12): todas dentro de la busqueda de 12.
VENTANAS_PRUEBA_HP: tuple[str, ...] = ("2023-07", "2024-01", "2024-10", "2025-04")
# Dimension del latente y de la parte fija V_r (design 2).
D_HP = 128
D_V = 64
# Los 6 combos: `w_lin_factor` x `param_r` (design 7).
COMBOS_HP: list[dict] = [
    {"w_lin_factor": factor, "param_r": param_r}
    for factor in FACTORES_W_LIN
    for param_r in PARAMS_R
]


def pesos_pred(real, umbrales) -> np.ndarray:
    """`w = 1 + max(0, y - umbral)` por fila, paso y serie (design 5)."""
    return metrics.weights(np.asarray(real, dtype=float), np.asarray(umbrales, dtype=float))


def perdida_pred(pred, objetivo, pesos, mascara):
    """`L_pred` ponderada: `sum(w e^2) / sum(w)` en las filas de la mascara.

    `pred` y `objetivo` son `(n, |K|, 6)`; `pesos` `(n, |K|, 6)`; `mascara`
    `(n,)` vale 1 en las filas evaluables.
    """
    import torch

    err = (pred - objetivo) ** 2
    peso = torch.as_tensor(np.asarray(pesos, dtype=float), dtype=err.dtype)
    sel = torch.as_tensor(np.asarray(mascara, dtype=float), dtype=err.dtype)
    w = peso * sel[:, None, None]
    return (w * err).sum() / w.sum().clamp(min=1e-12)


def perdida_lin(zhat, objetivo, mascara):
    """`num_lin`, `den_lin` y `lin = num_lin / den_lin` (design 5).

    `zhat` y `objetivo` son `(n, |K|, d)`. `num_lin` es la media sobre filas y
    K de `||zhat - objetivo||^2` y `den_lin` la de `||objetivo||^2`, solo en las
    filas con `mascara` = 1. El gradiente llega a `zhat` por el numerador y al
    objetivo por el numerador y el denominador.
    """
    import torch

    sel = torch.as_tensor(np.asarray(mascara, dtype=float), dtype=zhat.dtype)
    n = (sel.sum() * zhat.shape[1]).clamp(min=1.0)
    num = ((zhat - objetivo) ** 2).sum(dim=2)
    den = (objetivo**2).sum(dim=2)
    num_lin = (num * sel[:, None]).sum() / n
    den_lin = (den * sel[:, None]).sum() / n
    return num_lin, den_lin, num_lin / den_lin.clamp(min=1e-12)


def model(frame, params: dict, escritor=None):
    """Modelo multiserie `koopman_hp` (design 10); pendiente de implementar."""
    raise NotImplementedError("koopman_hp.model: se implementa en el Tramo 5")
