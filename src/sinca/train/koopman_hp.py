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


# --- Dinamica `P M P^-1` (design 3) --------------------------------------------
class DinamicaHP:
    """`A = P M P⁻¹` con `M` modal entrenable y `P` de `iniciar_modal` (design 3).

    `M` son bloques 2x2 `r R(theta)` y 1x1 `r`; `r` sale de `sigma(p)` o de
    `1 - e^s` con `s <= ln 0.999`. `P` es un parametro con estado aumentado y un
    buffer fijo sin el. `matriz()` trabaja en float64 (un solo `inv` por lote);
    `rollout` castea `A` al dtype del latente.
    """

    def __init__(
        self,
        d: int,
        n2: int | None = None,
        n1: int | None = None,
        param_r: str = "sigmoide",
        con_aumentado: bool = False,
        P_init=None,
        B_init=None,
        r_init=None,
        theta_init=None,
    ) -> None:
        import torch
        from torch import nn

        from ..features.build import CALENDARIO_COLS

        if param_r not in PARAMS_R:
            raise ValueError(f"param_r desconocido: {param_r}")
        if n2 is None and n1 is None:
            n2, n1 = d // 2, d % 2
        d, n2, n1 = int(d), int(n2), int(n1)
        if 2 * n2 + n1 != d:
            raise ValueError(f"DinamicaHP: 2*{n2} + {n1} != {d}")
        self.d, self.n2, self.n1 = d, n2, n1
        self.param_r = param_r
        self.con_aumentado = bool(con_aumentado)

        r = np.full(n2 + n1, 0.9) if r_init is None else np.asarray(r_init, dtype=float)
        if param_r == "sigmoide":
            self.p = nn.Parameter(torch.tensor(_logit(r), dtype=torch.float32))
            self.s = None
        else:
            self.p = None
            self.s = nn.Parameter(
                torch.tensor(np.log(np.clip(1.0 - r, R_MIN_HP, 1.0)), dtype=torch.float32)
            )
        theta = (
            np.zeros(n2) if theta_init is None else np.asarray(theta_init, dtype=float)
        )
        self.theta = nn.Parameter(torch.tensor(theta, dtype=torch.float32))

        p_np = np.eye(d) if P_init is None else np.asarray(P_init, dtype=float)
        p_t = torch.tensor(p_np, dtype=torch.float64)
        if con_aumentado:
            self.P = nn.Parameter(p_t)
        else:
            self.P = p_t

        q = len(CALENDARIO_COLS)
        b_np = np.zeros((d, q)) if B_init is None else np.asarray(B_init, dtype=float)
        self.B = nn.Parameter(torch.tensor(b_np, dtype=torch.float32))

    def parametros(self) -> list:
        """Parametros para el optimizador; `P` solo con estado aumentado."""
        base = [self.p if self.p is not None else self.s, self.theta, self.B]
        return base + [self.P] if self.con_aumentado else base

    def r(self):
        """`r` por bloque (float64): `sigma(p)` o `1 - e^s` con `s` acotado."""
        import torch

        if self.param_r == "sigmoide":
            return torch.sigmoid(self.p.double())
        return 1.0 - torch.exp(torch.clamp(self.s.double(), max=S_MAX_HP))

    def matriz(self):
        """`A = P M P⁻¹` densa en float64 (un `inv` por lote)."""
        import torch

        r = self.r()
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
        m = torch.block_diag(*bloques)
        p = self.P.double()
        return p @ m @ torch.linalg.inv(p)

    def inversa(self):
        """`P⁻¹` en float64 (para el diagnostico de `cond(P)`)."""
        import torch

        return torch.linalg.inv(self.P.double())

    def lambda_max(self) -> float:
        """Modulo maximo de los autovalores de `M`, que es `r` maximo."""
        return float(self.r().detach().max())

    def cond_P(self) -> float:
        """`cond(P)` con `numpy.linalg.cond` (parada de la prueba si > 1e8)."""
        p = self.P.detach().double().cpu().numpy()
        return float(np.linalg.cond(p))

    def modos(self) -> dict:
        """`r` y `theta` por bloque (diagnostico)."""
        return {
            "r": [float(v) for v in self.r().detach().cpu().numpy()],
            "theta": [float(v) for v in self.theta.detach().double().cpu().numpy()],
        }

    def rollout(self, z, c, pasos: int):
        """Rollout latente; `A` se castea al dtype del latente (float32)."""
        a = self.matriz().to(z.dtype)
        return aedmd.rollout_latente(z, a, self.B, c, pasos)


def _logit(r) -> np.ndarray:
    """Logit estable de `r` (recorta a `[R_MIN_HP, 0.999]`)."""
    r = np.clip(np.asarray(r, dtype=float), R_MIN_HP, 0.999)
    return np.log(r / (1.0 - r))


# --- Precalentado (design 4) ----------------------------------------------------
def calentar_hp(pares, ventana, config: dict, seed: int, epocas: int | None = None):
    """AE beta 0 de `E0_HP` epocas con `L_rec` (design 4).

    Adam 1e-3 y lote 256, como `aedmd.fit_ae` con beta 0. Devuelve `(red, curva)`
    con el `L_rec` medio del train por epoca (informativa).
    """
    import torch

    h, m = int(config["h"]), int(config["m"])
    d = int(config.get("d", D_HP))
    aumentado = bool(config.get("aumentado", False))
    if len(pares) == 0:
        raise ValueError("sin pares para calentar")
    v = v_proyeccion(pares) if aumentado else None
    n_epocas = E0_HP if epocas is None else int(epocas)

    torch.manual_seed(int(seed))
    red = build_net_hp(
        config.get("decoder", "mlp"), h, m, d=d, aumentado=aumentado, V=v
    )
    opt = torch.optim.Adam(red.parameters(), lr=aedmd.LR)
    x0 = torch.tensor(np.asarray(pares.x0, dtype=float), dtype=torch.float32)
    n = len(x0)

    curva: list[dict] = []
    for epoca in range(1, n_epocas + 1):
        suma = 0.0
        lotes = 0
        perm = torch.randperm(n)
        for i in range(0, n, aedmd.BATCH):
            idx = perm[i : i + aedmd.BATCH]
            xb = x0[idx]
            l_rec = torch.mean((red.decode(red.encode(xb)) - xb[:, : SERIES_MP * h]) ** 2)
            opt.zero_grad()
            l_rec.backward()
            opt.step()
            suma += float(l_rec.detach())
            lotes += 1
        curva.append({"epoca": epoca, "rec": suma / lotes})
    red.eval()
    return red, curva


def iniciar_hp(red, pares, config: dict) -> dict:
    """Ridge sobre el latente y dinámica modal de `iniciar_modal` (design 4).

    Devuelve `red`, `dinamica`, `A_r`, `B_r`, `modal` y `pre` (la variante
    `@pre`: la red calentada con `A_r` y `B_r` sin recortar). No absorbe `P` en
    la red; `B = B_r` en la base del encoder.
    """
    import torch

    con_calendario = pares.c is not None and np.shape(pares.c)[1] > 0
    with torch.no_grad():
        x0 = torch.tensor(np.asarray(pares.x0, dtype=float), dtype=torch.float32)
        x1 = torch.tensor(np.asarray(pares.x1, dtype=float), dtype=torch.float32)
        z0 = red.encode(x0).numpy().astype(float)
        z1 = red.encode(x1).numpy().astype(float)
    c_np = np.asarray(pares.c, dtype=float) if con_calendario else None
    a_r, b_r = aedmd.ridge_latente(z0, c_np, z1, koopman.RIDGE_KOOP)
    modal = koopman.iniciar_modal(a_r)
    dinamica = DinamicaHP(
        a_r.shape[0],
        n2=modal["n2"],
        n1=modal["n1"],
        param_r=config.get("param_r", "sigmoide"),
        con_aumentado=bool(config.get("aumentado", False)),
        P_init=modal["P"],
        B_init=b_r,
        r_init=modal["r"],
        theta_init=modal["theta"],
    )
    return {
        "red": red,
        "dinamica": dinamica,
        "A_r": a_r,
        "B_r": b_r,
        "modal": modal,
        "pre": {"red": red, "A": a_r, "B": b_r},
    }


def medir_w_lin_hp(red, A_r, B_r, pares, ventana, config: dict) -> float:
    """`w_lin = L_rec^0 / L_lin^0` con la `A` (y `B`) del ridge (design 4).

    Misma medida que `koopman.medir_w_lin`: sin gradiente y sobre los pares del
    train. Solo la usa la prueba corta.
    """
    return koopman.medir_w_lin(red, A_r, B_r, pares, ventana, config)


def model(frame, params: dict, escritor=None):
    """Modelo multiserie `koopman_hp` (design 10); pendiente de implementar."""
    raise NotImplementedError("koopman_hp.model: se implementa en el Tramo 5")
