"""Koopman con dinamica modal entrenable (`koopman`, D55).

`torch` se importa dentro de las funciones, igual que `aedmd`, para que
`config.py` registre el modelo sin cargar la dependencia.

Estado de entrada: el de `ae_dmd` (`dmdc.states_in`); la dinamica es
`z_{t+1} = A z_t + B c_t`, con `A` modal, `B` solo para el calendario y la
meteo por el encoder.
"""
from __future__ import annotations

from . import aedmd

SERIES_MP = aedmd.SERIES_MP  # 6
SERIES_METEO = aedmd.SERIES_METEO  # 5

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


# --- Redes (design 2) --------------------------------------------------------
def build_net_koopman(encoder: str, h: int, m: int, d: int):
    """Red con encoder `mlp` o `gru` y el decoder comun de `ae_dmd`.

    `encode` va de `(n, 6h + 5m)` a `(n, d)`; `decode` de `(n, d)` a `(n, 6h)`.
    La meteo entra solo al encoder; el calendario no entra a la red (va por `B`).
    La red expone `net.enc[-1]` (ultima lineal del encoder) y `net.dec[0]`
    (primera del decoder) para absorber `P`.
    """
    if encoder == "mlp":
        return aedmd.build_net("mlp", h, m, d)
    if encoder != "gru":
        raise ValueError(f"encoder desconocido: {encoder}")

    import torch
    from torch import nn

    class NetGRU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.h, self.m = h, m
            # MLP por hora sobre el MP (6 -> 32) y una GRU de 1 capa de 64.
            self.mp_hora = nn.Sequential(nn.Linear(SERIES_MP, 32), nn.ReLU())
            self.gru = nn.GRU(32, 64, num_layers=1, batch_first=True)
            # Meteo plana (5*m) a 64.
            self.met = nn.Sequential(nn.Linear(SERIES_METEO * m, 64), nn.ReLU())
            self.enc = nn.Sequential(nn.Linear(128, d))
            self.dec = nn.Sequential(
                nn.Linear(d, 256),
                nn.ReLU(),
                nn.Linear(256, 512),
                nn.ReLU(),
                nn.Linear(512, SERIES_MP * h),
            )

        def encode(self, x):
            mp, met = aedmd._canales(x, self.h, self.m)
            # El estado trae la hora `t` primero; la GRU la lee al final.
            secuencia = torch.flip(mp, dims=(-1,)).transpose(1, 2)  # (n, h, 6)
            horas = self.mp_hora(secuencia)
            salida, _ = self.gru(horas)
            ultimo = salida[:, -1]
            plano = met.reshape(len(x), -1)
            return self.enc(torch.cat([ultimo, self.met(plano)], dim=1))

        def decode(self, z):
            return self.dec(z)

    return NetGRU()


def model(frame, params: dict):
    """Run multiserie `zona` de `koopman`."""
    raise NotImplementedError("koopman: pendiente de implementar")
