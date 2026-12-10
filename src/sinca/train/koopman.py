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


def regla_epocas(curva, minimo: int = 10, umbral: float = 0.01):
    """Epoca `E` de la prueba corta (D57) a partir de la curva de valid.

    `curva` es la sucesion de `(epoca, valor)` (o un dict `epoca -> valor`) con
    la epoca 0 (antes de entrenar). Devuelve el primer multiplo de 5 que sea
    `>= minimo` y cuya mejora frente a 10 epocas antes sea menor que `umbral`;
    `None` si ninguna se aplana. Sin punto 10 epocas antes, se sigue.
    """
    if hasattr(curva, "items"):
        puntos = {int(epoca): float(valor) for epoca, valor in curva.items()}
    else:
        puntos = {int(epoca): float(valor) for epoca, valor in curva}
    for epoca in sorted(puntos):
        if epoca < minimo or epoca % 5 != 0:
            continue
        antes = puntos.get(epoca - 10)
        if antes is None or antes == 0:
            continue
        if (antes - puntos[epoca]) / antes < umbral:
            return epoca
    return None


def model(frame, params: dict):
    """Run multiserie `zona` de `koopman`."""
    raise NotImplementedError("koopman: pendiente de implementar")
