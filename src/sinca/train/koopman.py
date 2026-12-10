"""Koopman con dinamica modal entrenable (`koopman`, D55).

`torch` se importa dentro de las funciones, igual que `aedmd`, para que
`config.py` registre el modelo sin cargar la dependencia.

Estado de entrada: el de `ae_dmd` (`dmdc.states_in`); la dinamica es
`z_{t+1} = A z_t + B c_t`, con `A` modal, `B` solo para el calendario y la
meteo por el encoder.
"""
from __future__ import annotations

# Pasos del entrenamiento y del diagnostico (D55: K = {1, 4, 8, 12, 16, 20, 24}).
K_PASOS: tuple[int, ...] = (1, 4, 8, 12, 16, 20, 24)
D_KOOP: tuple[int, ...] = (64, 128)
CONFIGS_KOOP: list[dict] = [{"d": d} for d in D_KOOP]
# Ventanas de la prueba corta (design 11): todas dentro de la busqueda de 12.
VENTANAS_PRUEBA: tuple[str, ...] = ("2023-07", "2024-01", "2024-10", "2025-04")


def model(frame, params: dict):
    """Run multiserie `zona` de `koopman`."""
    raise NotImplementedError("koopman: pendiente de implementar")
