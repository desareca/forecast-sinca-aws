"""Koopman con hiperparametros (`koopman_hp`, D58-D60).

`torch` se importa dentro de las funciones, igual que `koopman`, para que
`config.py` registre el modelo sin cargar la dependencia. Estado de entrada: el
de `ae_dmd` (`dmdc.states_in`); el calendario entra solo por `B` y la meteo por
el encoder.
"""
from __future__ import annotations

import hashlib

import numpy as np

from . import aedmd, koopman, metrics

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


# --- Red y estado aumentado (design 2) -----------------------------------------
# SVD de `pares.x0ᵀ` por ventana: la matriz `V` no cambia dentro del job.
_CACHE_V: dict = {}
# Cota inferior de `r` con `param_r = "exp"` (design 3).
R_MIN_HP = 1e-3
S_MAX_HP = float(np.log(0.999))


def _llave_v(pares) -> tuple:
    """Huella barata de los pares para el cache de `V` por ventana."""
    x0 = np.ascontiguousarray(np.asarray(pares.x0, dtype=float))
    digest = hashlib.blake2b(x0.tobytes(), digest_size=16).digest()
    return (x0.shape, digest)


def limpiar_cache_v() -> None:
    """Vacia el cache de `v_proyeccion` (tests y cambios de ventana)."""
    _CACHE_V.clear()


def v_proyeccion(pares, clave=None) -> np.ndarray:
    """`V_r` (984 x 64): las 64 primeras columnas `U` de la SVD de `pares.x0ᵀ`.

    Se calcula una vez por ventana y se guarda en un cache por job (design 2);
    `clave` es opcional (`None` usa la huella de los pares). Falla si el rango
    es menor que 64: el job no puede seguir (caso 2).
    """
    llave = _llave_v(pares) if clave is None else clave
    if llave in _CACHE_V:
        return _CACHE_V[llave]
    x0 = np.asarray(pares.x0, dtype=float)
    if x0.ndim != 2 or x0.shape[0] == 0:
        raise ValueError("v_proyeccion: sin pares")
    u, s, _vt = np.linalg.svd(x0.T, full_matrices=False)
    if s.size:
        tol = float(s[0]) * max(x0.shape) * np.finfo(float).eps
        rango = int((s > tol).sum())
    else:
        rango = 0
    if rango < D_V:
        raise ValueError(f"v_proyeccion: rango {rango} < {D_V} (sin pares suficientes)")
    v = np.ascontiguousarray(u[:, :D_V])
    _CACHE_V[llave] = v
    return v


def build_net_hp(
    decoder: str = "mlp",
    h: int = 144,
    m: int = 24,
    d: int = D_HP,
    aumentado: bool = False,
    V=None,
):
    """Red `NetHP` (design 2): encoder MLP, decoder MLP o lineal sin bias.

    `encode` va de `(n, 6h + 5m)` a `(n, d)`; sin aumentado `z = enc(x)` y con
    aumentado `z = [V_rᵀx ; enc(x)]` (`V` es un buffer fijo de 984 x 64, fuera
    de los parametros). `decode` va de `(n, d)` a `(n, 6h)`.
    """
    import torch
    from torch import nn

    h, m, d = int(h), int(m), int(d)
    dim = SERIES_MP * h + SERIES_METEO * m
    d_enc = d - D_V if aumentado else d
    if d_enc <= 0:
        raise ValueError(f"build_net_hp: d={d} no alcanza para el estado aumentado")
    if decoder not in ("mlp", "lineal"):
        raise ValueError(f"decoder desconocido: {decoder}")
    if aumentado and V is None:
        raise ValueError("build_net_hp: el estado aumentado requiere V")

    class NetHP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.h, self.m = h, m
            self.d, self.d_enc = d, d_enc
            self.kind = decoder
            self.aumentado = bool(aumentado)
            self.enc = nn.Sequential(
                nn.Linear(dim, 512),
                nn.ReLU(),
                nn.Linear(512, 256),
                nn.ReLU(),
                nn.Linear(256, d_enc),
            )
            if decoder == "mlp":
                self.dec = nn.Sequential(
                    nn.Linear(d, 256),
                    nn.ReLU(),
                    nn.Linear(256, 512),
                    nn.ReLU(),
                    nn.Linear(512, SERIES_MP * h),
                )
            else:
                self.dec = nn.Linear(d, SERIES_MP * h, bias=False)
            if aumentado:
                self.register_buffer(
                    "V",
                    torch.tensor(np.asarray(V, dtype=float), dtype=torch.float32),
                )

        def encode(self, x):
            z = self.enc(x)
            if not self.aumentado:
                return z
            return torch.cat([x @ self.V, z], dim=1)

        def decode(self, z):
            return self.dec(z)

    return NetHP()


def model(frame, params: dict, escritor=None):
    """Modelo multiserie `koopman_hp` (design 10); pendiente de implementar."""
    raise NotImplementedError("koopman_hp.model: se implementa en el Tramo 5")
