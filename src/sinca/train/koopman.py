"""Koopman con dinamica modal entrenable (`koopman`, D55).

`torch` se importa dentro de las funciones, igual que `aedmd`, para que
`config.py` registre el modelo sin cargar la dependencia.

Estado de entrada: el de `ae_dmd` (`dmdc.states_in`); la dinamica es
`z_{t+1} = A z_t + B c_t`, con `A` modal, `B` solo para el calendario y la
meteo por el encoder.
"""
from __future__ import annotations

import numpy as np

from . import aedmd, dmd, dmdc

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


# --- Dinamica latente (design 3) ---------------------------------------------
def _lambda_max(A) -> float:
    """Modulo maximo de los autovalores de `A` (tensor de torch)."""
    import torch

    with torch.no_grad():
        valores = torch.linalg.eigvals(A.double())
    return float(valores.abs().max())


class DinamicaModal:
    """`A` diagonal por bloques 2x2 `r_i·R(theta_i)` y 1x1 `r_i`, con `r = sigmoid(p)`.

    Latente ordenado `[2x2 | 1x1]`, `d = 2*n2 + n1`. `B` (`d x q`) existe solo con
    calendario. `matriz()` arma la `A` densa en float64 (para inspeccion); el
    rollout la castea al dtype del latente.
    """

    def __init__(
        self,
        d: int,
        n2: int | None = None,
        n1: int | None = None,
        con_calendario: bool = False,
        B_init=None,
    ) -> None:
        import torch
        from torch import nn

        if n2 is None and n1 is None:
            n2, n1 = d // 2, d % 2
        d, n2, n1 = int(d), int(n2), int(n1)
        if 2 * n2 + n1 != d:
            raise ValueError(f"DinamicaModal: 2*{n2} + {n1} != {d}")
        self.d, self.n2, self.n1 = d, n2, n1
        self.p = nn.Parameter(torch.zeros(n2 + n1))
        self.theta = nn.Parameter(torch.zeros(n2))
        if con_calendario:
            from ..features.build import CALENDARIO_COLS

            inicial = (
                torch.zeros(d, len(CALENDARIO_COLS))
                if B_init is None
                else torch.as_tensor(B_init, dtype=torch.float32)
            )
            self.B = nn.Parameter(inicial)
        else:
            self.B = None

    def parametros(self):
        return [self.p, self.theta] if self.B is None else [self.p, self.theta, self.B]

    def matriz(self):
        import torch

        r = torch.sigmoid(self.p.double())
        bloques = []
        for i in range(self.n2):
            ri, ti = r[i], self.theta[i].double()
            cos, sin = torch.cos(ti), torch.sin(ti)
            bloques.append(
                torch.stack(
                    [
                        torch.stack([ri * cos, -ri * sin]),
                        torch.stack([ri * sin, ri * cos]),
                    ]
                )
            )
        for i in range(self.n1):
            bloques.append(r[self.n2 + i].reshape(1, 1))
        return torch.block_diag(*bloques)

    def lambda_max(self) -> float:
        return _lambda_max(self.matriz())

    def rollout(self, z, c, pasos: int):
        A = self.matriz().to(z.dtype)
        return aedmd.rollout_latente(z, A, self.B, c, pasos)


class DinamicaLibre:
    """`A` (`d x d`) entrenable y `B` (`d x q`) solo con calendario."""

    def __init__(
        self,
        d: int,
        con_calendario: bool = False,
        A_init=None,
        B_init=None,
    ) -> None:
        import torch
        from torch import nn

        self.d = int(d)
        inicial = (
            torch.zeros(self.d, self.d)
            if A_init is None
            else torch.as_tensor(A_init, dtype=torch.float32)
        )
        self.A = nn.Parameter(inicial)
        if con_calendario:
            from ..features.build import CALENDARIO_COLS

            q = len(CALENDARIO_COLS)
            b = (
                torch.zeros(self.d, q)
                if B_init is None
                else torch.as_tensor(B_init, dtype=torch.float32)
            )
            self.B = nn.Parameter(b)
        else:
            self.B = None

    def parametros(self):
        return [self.A] if self.B is None else [self.A, self.B]

    def matriz(self):
        return self.A

    def lambda_max(self) -> float:
        return _lambda_max(self.A)

    def rollout(self, z, c, pasos: int):
        return aedmd.rollout_latente(z, self.A, self.B, c, pasos)


# --- Precalentado (design 4) ---------------------------------------------------
def _l_rec_valid(net, ventana, h: int, m: int) -> float:
    """`L_rec` del tramo `valid` (z-score) de la red actual; NaN sin filas."""
    import torch

    ini, fin = ventana.tramos["valid"]
    lo = max(ini, h - 1, (m - 1) if ventana.meteo is not None else 0)
    if lo > fin:
        return float("nan")
    states = dmdc.states_in(ventana, h, lo, fin, m)
    mask = dmd.state_mask(states, ventana.observado[lo : fin + 1])
    objetivo = np.asarray(ventana.z, dtype=float)[lo : fin + 1, :SERIES_MP]
    sel = mask & np.isfinite(objetivo).all(axis=1)
    if not sel.any():
        return float("nan")
    x = torch.tensor(np.nan_to_num(states[sel]), dtype=torch.float32)
    with torch.no_grad():
        rec = net.decode(net.encode(x)).numpy()
    rec = rec.reshape(len(rec), h, SERIES_MP)[:, 0, :]
    err = (rec - np.nan_to_num(objetivo[sel])) ** 2
    return float(err.mean())


def calentar_ae(pares, ventana, config: dict, epocas: int, seed: int, curva: bool = False):
    """AE beta 0 de `epocas` epocas con `L_rec` (design 4).

    Adam 1e-3 y lote 256, igual que `aedmd.fit_ae` con beta 0. Devuelve
    `(net, historial, curvas)`: `historial` trae el `L_rec` medio del train por
    epoca; `curvas` es `[]` salvo `curva = True`, y entonces trae `{epoca, rec}` de
    `valid` en la epoca 0 (antes de entrenar) y cada 5 epocas.
    """
    import torch

    h, m, d = int(config["h"]), int(config["m"]), int(config["d"])
    if len(pares) == 0:
        raise ValueError("sin pares para calentar")

    torch.manual_seed(int(seed))
    net = build_net_koopman(config["encoder"], h, m, d)
    opt = torch.optim.Adam(net.parameters(), lr=aedmd.LR)
    x0 = torch.tensor(np.asarray(pares.x0, dtype=float), dtype=torch.float32)
    n = len(x0)

    curvas: list[dict] = []
    if curva:
        curvas.append({"epoca": 0, "rec": _l_rec_valid(net, ventana, h, m)})
    historial: list[float] = []
    for epoca in range(1, int(epocas) + 1):
        suma = 0.0
        lotes = 0
        perm = torch.randperm(n)
        for i in range(0, n, aedmd.BATCH):
            idx = perm[i : i + aedmd.BATCH]
            xb = x0[idx]
            rec = net.decode(net.encode(xb))
            l_rec = torch.mean((rec - xb[:, : SERIES_MP * h]) ** 2)
            opt.zero_grad()
            l_rec.backward()
            opt.step()
            suma += float(l_rec.detach())
            lotes += 1
        historial.append(suma / lotes)
        if curva and epoca % 5 == 0:
            curvas.append({"epoca": epoca, "rec": _l_rec_valid(net, ventana, h, m)})
    net.eval()
    return net, historial, curvas


def model(frame, params: dict):
    """Run multiserie `zona` de `koopman`."""
    raise NotImplementedError("koopman: pendiente de implementar")
