"""Koopman con hiperparametros (`koopman_hp`, D58-D60).

`torch` se importa dentro de las funciones, igual que `koopman`, para que
`config.py` registre el modelo sin cargar la dependencia. Estado de entrada: el
de `ae_dmd` (`dmdc.states_in`); el calendario entra solo por `B` y la meteo por
el encoder.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import aedmd, dmd, dmdc, koopman, metrics

SERIES_MP = aedmd.SERIES_MP  # 6
SERIES_METEO = aedmd.SERIES_METEO  # 5

# Cortes de la corrida de 60 epocas (design 5).
CORTES: tuple[int, ...] = (15, 30, 45, 60)
# Factores de `w_lin_base` y parametrizaciones de `r` (design 1).
FACTORES_W_LIN: tuple[int, ...] = (1, 5, 20)
PARAMS_R: tuple[str, ...] = ("sigmoide", "exp")


def combos(factores=FACTORES_W_LIN, params_r=PARAMS_R) -> list[dict]:
    """Producto `factores_w_lin` x `params_r` en combos (design 2)."""
    return [
        {"w_lin_factor": factor, "param_r": param_r}
        for factor in factores
        for param_r in params_r
    ]
# Epocas del AE beta 0 del precalentado (design 4).
E0_HP = 30
# Pasos de la perdida de prediccion y de los diagnosticos (design 5).
K_PASOS: tuple[int, ...] = (1, 4, 8, 12, 16, 20, 24)
# `rmse_train` de `hp_corte`: una de cada 6 horas del train (design 6).
PASO_RMSE_TRAIN = 6
# Ventanas de la prueba corta (design 12): todas dentro de la busqueda de 12.
VENTANAS_PRUEBA_HP: tuple[str, ...] = ("2023-07", "2024-01", "2024-10", "2025-04")
# Ventanas de la medicion de `w_lin_base` (design 8).
VENTANAS_W_LIN_BASE: tuple[str, ...] = ("2023-07", "2024-01", "2024-10", "2025-04")
# Dimension del latente y de la parte fija V_r (design 2).
D_HP = 128
D_V = 64
# Los 6 combos: `w_lin_factor` x `param_r` (design 7).
COMBOS_HP: list[dict] = combos(FACTORES_W_LIN, PARAMS_R)


def pesos_pred(real, umbrales) -> np.ndarray:
    """`w = 1 + max(0, y - umbral)` por fila, paso y serie (design 5)."""
    return metrics.weights(np.asarray(real, dtype=float), np.asarray(umbrales, dtype=float))


def perdida_pred(pred, objetivo, pesos, mascara, ponderar: bool = True):
    """`L_pred`: `sum(w e^2) / sum(w)` en las filas de la mascara.

    `pred` y `objetivo` son `(n, |K|, 6)`; `pesos` `(n, |K|, 6)`; `mascara`
    `(n,)` vale 1 en las filas evaluables. Con `ponderar = false` todos los `w`
    valen 1: la perdida es la media de `e^2` de las celdas validas (design 3).
    """
    import torch

    err = (pred - objetivo) ** 2
    sel = torch.as_tensor(np.asarray(mascara, dtype=float), dtype=err.dtype)
    if ponderar:
        peso = torch.as_tensor(np.asarray(pesos, dtype=float), dtype=err.dtype)
        w = peso * sel[:, None, None]
    else:
        w = sel[:, None, None].expand_as(err)
    return (w * err).sum() / w.sum().clamp(min=1e-12)


def perdida_cal(
    pred,
    y_cal,
    w_cal,
    mascara_cal,
    sigma,
    media,
    g_t,
    z_cal,
    a,
    b,
    c,
):
    """`L_cal` de V2+V4+V1 por serie y media sobre las 6 series (design 6).

    `pred` es `(n, |K|, 6)` en unidades normalizadas; `y_cal`, `w_cal`, `g_t`
    y `z_cal` por fila y serie (o `(n, 1)` para `g_t`); `sigma` y `media` por
    serie; `a`, `b`, `c` vectores por serie sin gradiente. `ŷ` es la media de
    `pred` sobre los pasos del entrenamiento y `ȳ_cal` la formula V2+V4+V1.
    """
    yhat = pred.mean(dim=1) * sigma + media
    ycal = yhat + g_t * (a + (b - 1.0) * yhat + c * z_cal)
    err = w_cal * ((y_cal - ycal) / sigma) ** 2
    mb = mascara_cal
    den = (mb[:, None] * w_cal).sum(dim=0).clamp(min=1.0)
    return ((err * mb[:, None]).sum(dim=0) / den).mean()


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


def perdida_lin_centrada(zhat, z8, mascara):
    """`L_lin` centrada en la trayectoria de cada fila (D63, design 2).

    `zhat` es `(n, |K|, d)`; `z8` `(n, 8, d)` con `z8[:, 0] = z_t` y
    `z8[:, 1:] = z_{t+k}`; `mascara` `(n,)` vale 1 en las filas validas.
    Devuelve `(num, den, eps, lin)` con `lin = num / (den + eps)` calculado
    despues de promediar el lote. El gradiente pasa por `num`, `den`, `zbar` y
    `eps` (sin `detach`).
    """
    import torch

    sel = torch.as_tensor(np.asarray(mascara, dtype=float), dtype=z8.dtype)
    w = sel[:, None, None]
    cnt = sel.sum().clamp(min=1.0)
    zbar = z8.mean(dim=1, keepdim=True)
    num = (((zhat - z8[:, 1:]) ** 2).sum(dim=2) * sel[:, None]).sum() / (
        cnt * zhat.shape[1]
    ).clamp(min=1.0)
    den = ((((z8 - zbar) ** 2).sum(dim=2)) * sel[:, None]).sum() / (
        cnt * z8.shape[1]
    ).clamp(min=1.0)
    celdas = (cnt * z8.shape[1]).clamp(min=1.0)
    media_d = (z8 * w).sum(dim=(0, 1)) / celdas
    var_d = (((z8 - media_d) ** 2) * w).sum(dim=(0, 1)) / celdas
    eps = 1e-3 * var_d.sum()
    lin = num / (den + eps).clamp(min=1e-12)
    return num, den, eps, lin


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
    capas=None,
    dropout: float = 0.0,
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
    capas = [512, 256] if capas is None else [int(c) for c in capas]
    if len(capas) != 2 or any(c < 1 for c in capas):
        raise ValueError(f"build_net_hp: capas debe ser 2 enteros >= 1 (vino {capas!r})")
    c1, c2 = capas
    dropout = float(dropout)
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"build_net_hp: dropout fuera de [0, 1) (vino {dropout!r})")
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
            self.capas = list(capas)
            self.dropout = dropout
            self.kind = decoder
            self.aumentado = bool(aumentado)
            enc = [nn.Linear(dim, c1), nn.ReLU()]
            if dropout > 0:
                enc.append(nn.Dropout(dropout))
            enc += [nn.Linear(c1, c2), nn.ReLU()]
            if dropout > 0:
                enc.append(nn.Dropout(dropout))
            enc.append(nn.Linear(c2, d_enc))
            self.enc = nn.Sequential(*enc)
            if decoder == "mlp":
                dec = [nn.Linear(d, c2), nn.ReLU()]
                if dropout > 0:
                    dec.append(nn.Dropout(dropout))
                dec += [nn.Linear(c2, c1), nn.ReLU()]
                if dropout > 0:
                    dec.append(nn.Dropout(dropout))
                dec.append(nn.Linear(c1, SERIES_MP * h))
                self.dec = nn.Sequential(*dec)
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


# --- Dinamica por ridge en cada epoca (D64, design 4) -------------------------
def estabilizar(A) -> dict:
    """Deja `A` con todos los autovalores de modulo < 1 (design 4).

    Si todos los modulos son < 1 devuelve `A` sin tocarla. Si no, cada
    autovalor con modulo >= 1 pasa a modulo 0.999 con el mismo angulo y
    devuelve `Re(V Λ' V⁻¹)` (los pares conjugados se conservan, asi que la
    matriz es real). Informa `recortes`, `rho_ridge` (modulo maximo antes de
    recortar) y `cond_V`.
    """
    A = np.asarray(A, dtype=float)
    valores, vectores = np.linalg.eig(A)
    modulos = np.abs(valores)
    rho_ridge = float(modulos.max()) if modulos.size else 0.0
    cond_v = float(np.linalg.cond(vectores)) if modulos.size else float("nan")
    recortes = modulos >= 1.0
    n_recortes = int(recortes.sum())
    if n_recortes == 0:
        return {
            "A": A,
            "recortes": 0,
            "rho_ridge": rho_ridge,
            "cond_V": cond_v,
        }
    nuevos = valores.copy()
    angulos = np.angle(valores[recortes])
    nuevos[recortes] = 0.999 * np.exp(1j * angulos)
    a_est = np.real(vectores @ np.diag(nuevos) @ np.linalg.inv(vectores))
    return {
        "A": np.asarray(a_est, dtype=float),
        "recortes": n_recortes,
        "rho_ridge": rho_ridge,
        "cond_V": cond_v,
    }


class DinamicaRidge:
    """`A` y `B` por ridge 1e-4 sobre el latente, con `A` estabilizada (design 4).

    Misma interfaz que `DinamicaHP` donde la usan `fit_hp`, `evaluar_corte` y
    `_filas_modos_hp`: `matriz()`, `B`, `parametros()` (vacia), `lambda_max()`,
    `modos()`, `cond_P()`. `A` y `B` son tensores sin gradiente; `actualizar`
    los recalcula desde la red y los pares del train.
    """

    tipo = "ridge_epoca"

    def __init__(
        self,
        d: int,
        A_init=None,
        B_init=None,
        con_aumentado: bool = False,
    ) -> None:
        import torch

        self.d = int(d)
        self.con_aumentado = bool(con_aumentado)
        self.A = None
        self.B = None
        if B_init is not None:
            self.B = torch.tensor(np.asarray(B_init, dtype=float), dtype=torch.float32)
        a_np = np.eye(self.d) if A_init is None else np.asarray(A_init, dtype=float)
        self._cargar(a_np)

    def _cargar(self, A) -> None:
        import torch

        est = estabilizar(A)
        a_np = np.asarray(est["A"], dtype=float)
        self.recortes = int(est["recortes"])
        self.rho_ridge = float(est["rho_ridge"])
        self.cond_V = float(est["cond_V"])
        self.A = torch.tensor(a_np, dtype=torch.float64, requires_grad=False)
        self._lambda = float(np.abs(np.linalg.eigvals(a_np)).max()) if a_np.size else 0.0

    def actualizar(self, red, x0, x1, c=None):
        """Ridge 1e-4 de la red en `eval`, sin gradiente, y `A` estabilizada."""
        import torch

        if hasattr(red, "eval"):
            red.eval()
        with torch.no_grad():
            x0_t = (
                x0
                if torch.is_tensor(x0)
                else torch.tensor(np.asarray(x0, dtype=float), dtype=torch.float32)
            )
            x1_t = (
                x1
                if torch.is_tensor(x1)
                else torch.tensor(np.asarray(x1, dtype=float), dtype=torch.float32)
            )
            z0 = red.encode(x0_t)
            z1 = red.encode(x1_t)
        z0_np = (z0.detach().cpu().numpy() if torch.is_tensor(z0) else np.asarray(z0))
        z1_np = (z1.detach().cpu().numpy() if torch.is_tensor(z1) else np.asarray(z1))
        con_control = c is not None and np.ndim(c) == 2 and np.shape(c)[1] > 0
        c_np = np.asarray(c, dtype=float) if con_control else None
        a_r, b_r = aedmd.ridge_latente(
            np.asarray(z0_np, dtype=float), c_np, np.asarray(z1_np, dtype=float), koopman.RIDGE_KOOP
        )
        self._cargar(a_r)
        self.B = (
            None
            if b_r is None
            else torch.tensor(np.asarray(b_r, dtype=float), dtype=torch.float32)
        )
        return self

    def parametros(self) -> list:
        """Sin parametros para el optimizador (design 4)."""
        return []

    def matriz(self):
        """`A` estabilizada en float64, sin gradiente."""
        import torch

        return self.A.to(torch.float64).clone()

    def lambda_max(self) -> float:
        """Modulo maximo de los autovalores de `A` estabilizada."""
        return float(self._lambda)

    def cond_P(self) -> float:
        """`cond(V)` del cambio de base de la estabilizacion."""
        return float(self.cond_V)

    def modos(self) -> dict:
        """`r` y `theta` de los `d` autovalores de `A` (uno por autovalor)."""
        valores = np.linalg.eigvals(self.A.detach().cpu().numpy().astype(float))
        return {
            "r": [float(abs(valor)) for valor in valores],
            "theta": [float(np.angle(valor)) for valor in valores],
        }

    def rollout(self, z, c, pasos: int):
        """Rollout latente con `A` y `B` fijas."""
        a = self.matriz().to(z.dtype)
        b = None if self.B is None else self.B.to(z.dtype)
        return aedmd.rollout_latente(z, a, b, c, pasos)


def _optimizador_hp(red, params_dinamica, weight_decay: float = 0.0):
    """`Adam` con decay 0; `AdamW` con decay solo en la red (design 3)."""
    import torch

    wd = float(weight_decay or 0.0)
    params_red = list(red.parameters())
    params_din = list(params_dinamica or [])
    if wd > 0:
        grupos = [{"params": params_red, "weight_decay": wd}]
        if params_din:
            grupos.append({"params": params_din, "weight_decay": 0.0})
        return torch.optim.AdamW(grupos, lr=aedmd.LR)
    return torch.optim.Adam(params_red + params_din, lr=aedmd.LR)


# Cache de bloques apartados por contenido de la ventana (design 2 y 5).
_CACHE_BLOQUES: dict = {}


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
        config.get("decoder", "mlp"),
        h,
        m,
        d=d,
        aumentado=aumentado,
        V=v,
        capas=config.get("capas"),
        dropout=float(config.get("dropout", 0.0)),
    )
    opt = _optimizador_hp(red, [], config.get("weight_decay", 0.0))
    x0 = torch.tensor(np.asarray(pares.x0, dtype=float), dtype=torch.float32)
    n = len(x0)

    curva: list[dict] = []
    for epoca in range(1, n_epocas + 1):
        red.train()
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

    Con `l_lin = "z2"` (por defecto) es `koopman.medir_w_lin`. Con `"centrada"`
    promedia `lin` de `perdida_lin_centrada` sobre lotes de 256 de los pares del
    train en orden aleatorio con la semilla del caso, sin gradiente; `z8` y la
    mascara salen de `_tensores_fit`. Solo la usa la prueba corta.
    """
    if str(config.get("l_lin", "z2")) != "centrada":
        return koopman.medir_w_lin(red, A_r, B_r, pares, ventana, config)
    import torch

    h = int(config["h"])
    if len(pares) == 0:
        return float("nan")
    datos = _tensores_fit(pares, ventana, config)
    n = len(pares)
    x0 = torch.tensor(datos["x0"], dtype=torch.float32)
    xk_t = torch.tensor(np.nan_to_num(datos["xk"]), dtype=torch.float32)
    con_calendario = bool(datos["con_calendario"])
    cseq = torch.tensor(np.nan_to_num(datos["cseq"]), dtype=torch.float32)
    ks_t = torch.tensor(datos["ks_t"], dtype=torch.long)
    mascara = datos["mascara"]
    A_t = torch.tensor(np.asarray(A_r, dtype=float), dtype=torch.float32)
    B_t = (
        None
        if B_r is None
        else torch.tensor(np.asarray(B_r, dtype=float), dtype=torch.float32)
    )
    usa_b = con_calendario and B_t is not None
    torch.manual_seed(int(config.get("seed", 0)))
    with torch.no_grad():
        z = red.encode(x0)
        rec = red.decode(z).reshape(len(x0), h, SERIES_MP)[:, 0, :]
        l_rec = float(torch.mean((rec - x0[:, :SERIES_MP]) ** 2))
        perm = torch.randperm(n)
        total = 0.0
        lotes = 0
        for i in range(0, n, aedmd.BATCH):
            idx = perm[i : i + aedmd.BATCH]
            idx_np = idx.numpy()
            z0 = red.encode(x0[idx])
            zs = aedmd.rollout_latente(
                z0,
                A_t,
                B_t if usa_b else None,
                cseq[idx] if usa_b else None,
                aedmd.HORIZONTE,
            )
            zhat = zs[:, ks_t]
            objetivo = red.encode(
                xk_t[idx].reshape(-1, xk_t.shape[-1])
            ).reshape(len(idx), len(datos["ks_t"]), -1)
            z8 = torch.cat([z0[:, None], objetivo], dim=1)
            _num, _den, _eps, lin = perdida_lin_centrada(zhat, z8, mascara[idx_np])
            total += float(lin)
            lotes += 1
    if lotes == 0:
        return float("nan")
    l_lin = total / lotes
    return l_rec / l_lin if l_lin > 0 else float("nan")


def medir_w_lin_base(ventanas: list, config: dict, seed: int) -> tuple[float, dict]:
    """Mide `w_lin_base` (design 8): mediana de `L_rec⁰/L_lin⁰` en 4 ventanas.

    Usa el precalentado (pares sin bloques) de cada ventana con la semilla
    `seed`; esos precalentados quedan en el cache para reusarse al llegar a
    esas ventanas con la semilla 0. Devuelve `(valor, documento)` para
    `zona/w_lin_base.json`.
    """
    por_ventana: dict[str, float] = {}
    for ventana in ventanas:
        pre = _precalentado(ventana, config, seed)
        por_ventana[ventana.nombre] = float(
            medir_w_lin_hp(
                pre["red"], pre["A_r"], pre["B_r"], pre["pares"], ventana, config
            )
        )
    nombres = [ventana.nombre for ventana in ventanas]
    valor = float(np.median([por_ventana[nombre] for nombre in nombres]))
    doc = {
        "valor": valor,
        "mediana_de": nombres,
        "por_ventana": por_ventana,
        "semilla": int(seed),
    }
    return valor, doc


def _w_lin_base_fija(params: dict, ventanas: list, config: dict):
    """`w_lin_base` de la fase `fija` (design 8).

    Con `params.w_lin_base` numerico no mide: devuelve `(None, None)`. Sin el,
    mide la mediana en las 4 ventanas de `VENTANAS_W_LIN_BASE` con el
    precalentado de semilla `seed` y devuelve `(valor, documento)`.
    """
    if "w_lin_base" in params:
        return None, None
    por_nombre = {ventana.nombre: ventana for ventana in ventanas}
    faltan = [nombre for nombre in VENTANAS_W_LIN_BASE if nombre not in por_nombre]
    if faltan:
        raise ValueError(f"w_lin_base: faltan ventanas {faltan!r}")
    seleccion = [por_nombre[nombre] for nombre in VENTANAS_W_LIN_BASE]
    return medir_w_lin_base(seleccion, config, int(params.get("seed", 0)))


# --- Entrenamiento con cortes (design 5) ---------------------------------------
def _bloques_hp(ventana, h: int):
    """`calibracion.bloques(ventana, h)` cacheado por contenido de la ventana."""
    from . import calibracion

    target = np.ascontiguousarray(np.asarray(ventana.target, dtype=float))
    digest = hashlib.blake2b(target.tobytes(), digest_size=8).digest()
    tramos = tuple(sorted((str(k), tuple(int(v) for v in r)) for k, r in ventana.tramos.items()))
    clave = (ventana.nombre, int(h), len(ventana.index), tramos, digest)
    if clave not in _CACHE_BLOQUES:
        _CACHE_BLOQUES[clave] = calibracion.bloques(ventana, h)
    return _CACHE_BLOQUES[clave]


def _pares_sin_bloques(ventana, h: int, m: int, cal: dict | None):
    """Pares del train sin los que tocan los bloques apartados (design 2 y 5)."""
    pares = dmdc.train_pairs(ventana, h, m=m)
    if cal is None:
        return pares
    mask = _bloques_hp(ventana, h).mascara_pares(pares.pos)
    return dmdc.Pares(
        x0=pares.x0[mask],
        c=None if pares.c is None else pares.c[mask],
        x1=pares.x1[mask],
        w=pares.w[mask],
        pos=pares.pos[mask],
    )


def combo_id(combo: dict) -> str:
    """Nombre corto del combo (`x5_exp`, `x0.2_sigmoide`; design 2)."""
    factor = float(combo["w_lin_factor"])
    texto = str(int(factor)) if factor.is_integer() else str(factor)
    return f"x{texto}_{combo['param_r']}"


def _tensores_fit(pares, ventana, config: dict) -> dict:
    """Mascara y tensores del entrenamiento (design 5), como `fit_koopman`.

    La mascara pide `t + 24` dentro del train, `x_{t+k}` y el MP real a `t+k`
    finitos y el calendario finito. Los pesos de `L_pred` salen del MP real en
    µg/m³ con `metrics.weights` por serie.
    """
    h, m = int(config["h"]), int(config["m"])
    n = len(pares)
    t = np.asarray(pares.pos, dtype=int) - 1
    _, fin_train = ventana.tramos["train"]
    ks = np.asarray(K_PASOS, dtype=int)
    fila_ok = t + aedmd.HORIZONTE <= fin_train
    # Las filas fuera de la mascara igual necesitan un indice valido.
    pos_obj = np.minimum(t[:, None] + ks[None, :], len(ventana.z) - 1)
    lo, hi = int(pos_obj.min()), int(pos_obj.max())
    estados = dmdc.states_in(ventana, h, lo, hi, m)
    xk = estados[pos_obj - lo]
    z = np.asarray(ventana.z, dtype=float)
    mp_obj = z[pos_obj][:, :, :SERIES_MP]
    raw_obj = np.asarray(ventana.raw, dtype=float)[pos_obj][:, :, :SERIES_MP]
    ok_x = np.isfinite(xk).all(axis=2)
    ok_mp = np.isfinite(mp_obj).all(axis=2)
    ok_raw = np.isfinite(raw_obj).all(axis=2)
    con_calendario = ventana.c is not None and np.shape(ventana.c)[1] > 0
    if con_calendario:
        c_np = np.asarray(ventana.c, dtype=float)
        pos_c = np.minimum(
            t[:, None] + np.arange(aedmd.HORIZONTE)[None, :], len(c_np) - 1
        )
        cseq_np = c_np[pos_c]
        ok_c = np.isfinite(cseq_np).all(axis=(1, 2))
    else:
        cseq_np = np.zeros((n, aedmd.HORIZONTE, 0))
        ok_c = np.ones(n, dtype=bool)
    mascara = fila_ok & ok_x.all(axis=1) & ok_mp.all(axis=1) & ok_raw.all(axis=1) & ok_c
    umbrales = np.asarray(ventana.umbrales, dtype=float)[:SERIES_MP]
    if bool(config.get("ponderar", True)):
        pesos = pesos_pred(np.nan_to_num(raw_obj), umbrales)
        pesos = pesos * mascara[:, None, None]
    else:
        pesos = np.broadcast_to(mascara[:, None, None], raw_obj.shape).astype(float)
    salida = {
        "mascara": mascara,
        "pesos": pesos,
        "x0": np.asarray(pares.x0, dtype=float),
        "xk": xk,
        "mp": mp_obj,
        "cseq": cseq_np,
        "con_calendario": con_calendario,
        "ks_t": ks - 1,
    }
    cal = config.get("calibracion")
    if cal is not None and str(cal.get("modo", "final")) == "epoca":
        from . import calibracion

        target = np.asarray(ventana.target, dtype=float)
        t_y = np.minimum(t + aedmd.HORIZONTE, len(target) - 1)
        y_cal = target[t_y][:, :SERIES_MP]
        mascara_cal = fila_ok & np.isfinite(y_cal).all(axis=1) & ok_c
        alpha = float(cal.get("alpha", calibracion.ALPHA))
        w_cal = 1.0 + alpha * np.maximum(
            0.0, np.nan_to_num(y_cal) - umbrales[None, :]
        )
        salida["y_cal"] = y_cal
        salida["pesos_cal"] = w_cal
        salida["mascara_cal"] = mascara_cal
    return salida


def _epoca_cero_hp(red, pares, ventana, config: dict, datos=None) -> dict:
    """Epoca 0 de `fija` (design 7): pasada sin paso del optimizador.

    En `eval`, sin gradiente, con la red recien precalentada y la `A`/`B` del
    ridge del precalentado (tambien en `modal`), con los mismos lotes y semilla
    que `medir_w_lin_hp`. `rec`/`lin` reproducen el `w_lin` medido sobre el
    mismo precalentado. Devuelve las 5 perdidas (`rec`, `pred`, `lin`,
    `num_lin`, `den_lin`).
    """
    import torch

    h, m = int(config["h"]), int(config["m"])
    n = len(pares)
    if n == 0:
        raise ValueError("sin pares para ajustar")
    if datos is None:
        datos = _tensores_fit(pares, ventana, config)
    x0 = torch.tensor(datos["x0"], dtype=torch.float32)
    xk_t = torch.tensor(np.nan_to_num(datos["xk"]), dtype=torch.float32)
    mp_t = torch.tensor(np.nan_to_num(datos["mp"]), dtype=torch.float32)
    con_calendario = bool(datos["con_calendario"])
    cseq = torch.tensor(np.nan_to_num(datos["cseq"]), dtype=torch.float32)
    ks_t = torch.tensor(datos["ks_t"], dtype=torch.long)
    mascara = datos["mascara"]
    pesos = datos["pesos"]
    centrada = str(config.get("l_lin", "z2")) == "centrada"
    red.eval()
    with torch.no_grad():
        x1 = torch.tensor(np.asarray(pares.x1, dtype=float), dtype=torch.float32)
        z0_np = red.encode(x0).numpy().astype(float)
        z1_np = red.encode(x1).numpy().astype(float)
    c_np = np.asarray(pares.c, dtype=float) if con_calendario else None
    a_r, b_r = aedmd.ridge_latente(z0_np, c_np, z1_np, koopman.RIDGE_KOOP)
    A_t = torch.tensor(np.asarray(a_r, dtype=float), dtype=torch.float32)
    B_t = (
        None
        if b_r is None
        else torch.tensor(np.asarray(b_r, dtype=float), dtype=torch.float32)
    )
    usa_b = con_calendario and B_t is not None
    torch.manual_seed(int(config.get("seed", 0)))
    fila = {"epoca": 0}
    with torch.no_grad():
        z_all = red.encode(x0)
        rec = red.decode(z_all).reshape(n, h, SERIES_MP)[:, 0, :]
        l_rec = float(torch.mean((rec - x0[:, :SERIES_MP]) ** 2))
        perm = torch.randperm(n)
        sum_pred = 0.0
        lotes = 0
        for i in range(0, n, aedmd.BATCH):
            idx = perm[i : i + aedmd.BATCH]
            z0 = red.encode(x0[idx])
            zs = aedmd.rollout_latente(
                z0,
                A_t,
                B_t if usa_b else None,
                cseq[idx] if usa_b else None,
                aedmd.HORIZONTE,
            )
            zhat = zs[:, ks_t]
            pred = red.decode(zhat.reshape(-1, zhat.shape[-1])).reshape(
                len(idx), len(datos["ks_t"]), -1
            )
            l_pred = perdida_pred(
                pred[:, :, :SERIES_MP],
                mp_t[idx],
                pesos[idx.numpy()],
                mascara[idx.numpy()],
                ponderar=bool(config.get("ponderar", True)),
            )
            sum_pred += float(l_pred)
            lotes += 1
        if lotes == 0:
            raise ValueError("epoca 0: sin lotes")
        fila["pred"] = sum_pred / lotes
        if centrada:
            sum_num = sum_den = sum_eps = sum_lin = 0.0
            for i in range(0, n, aedmd.BATCH):
                idx = perm[i : i + aedmd.BATCH]
                z0 = red.encode(x0[idx])
                zs = aedmd.rollout_latente(
                    z0,
                    A_t,
                    B_t if usa_b else None,
                    cseq[idx] if usa_b else None,
                    aedmd.HORIZONTE,
                )
                zhat = zs[:, ks_t]
                objetivo = red.encode(xk_t[idx].reshape(-1, xk_t.shape[-1])).reshape(
                    len(idx), len(datos["ks_t"]), -1
                )
                z8 = torch.cat([z0[:, None], objetivo], dim=1)
                num, den, eps, lin = perdida_lin_centrada(
                    zhat, z8, mascara[idx.numpy()]
                )
                sum_num += float(num)
                sum_den += float(den)
                sum_eps += float(eps)
                sum_lin += float(lin)
            fila.update(
                {
                    "rec": l_rec,
                    "lin": sum_lin / lotes,
                    "num_lin": sum_num / lotes,
                    "den_lin": sum_den / lotes,
                    "eps_lin": sum_eps / lotes,
                }
            )
        else:
            # `z2`: `rec`/`lin` como `koopman.medir_w_lin` (global sobre K_PASOS).
            t = np.asarray(pares.pos, dtype=int) - 1
            fin_train = ventana.tramos["train"][1]
            if B_t is not None:
                c_np_all = np.asarray(ventana.c, dtype=float)
                pos_c = t[:, None] + np.arange(aedmd.HORIZONTE)[None, :]
                ok_c = pos_c < len(c_np_all)
                cseq_med = np.full(
                    (len(t), aedmd.HORIZONTE, c_np_all.shape[1]), np.nan
                )
                cseq_med[ok_c] = c_np_all[pos_c[ok_c]]
                c_med = torch.tensor(np.nan_to_num(cseq_med), dtype=torch.float32)
            else:
                cseq_med = np.zeros((len(t), aedmd.HORIZONTE, 0))
                c_med = None
            zs = aedmd.rollout_latente(
                z_all, A_t, B_t, c_med, aedmd.HORIZONTE
            )
            num_sum = den_sum = 0.0
            count = 0
            for k in K_PASOS:
                destino = t + k
                fila_ok = destino <= fin_train
                if not fila_ok.any():
                    continue
                primero = int(destino.min())
                estados = dmdc.states_in(ventana, h, primero, int(destino.max()), m)
                xk = estados[destino - primero]
                finito = np.isfinite(xk).all(axis=1) & fila_ok
                if B_t is not None:
                    finito &= np.isfinite(cseq_med[:, :k]).all(axis=(1, 2))
                if not finito.any():
                    continue
                objetivo = red.encode(
                    torch.tensor(np.nan_to_num(xk[finito]), dtype=torch.float32)
                )
                zhat = zs[finito, k - 1]
                num_sum += float(((zhat - objetivo) ** 2).sum())
                den_sum += float((objetivo**2).sum())
                count += int(finito.sum())
            count = max(count, 1)
            num_lin = num_sum / count
            den_lin = den_sum / count
            fila.update(
                {
                    "rec": l_rec,
                    "lin": float(num_lin / max(den_lin, 1e-12)),
                    "num_lin": float(num_lin),
                    "den_lin": float(den_lin),
                }
            )
    return fila


def fit_hp(
    net,
    dinamica,
    pares,
    ventana,
    config: dict,
    epocas: int,
    seed: int,
    w_lin: float = 1.0,
    cortes=CORTES,
    en_corte=None,
):
    """Entrena red, dinamica y `B` con `L_rec + L_pred + w_lin*L_lin` (design 5).

    Adam 1e-3 y lote 256, `epocas` fijas, sin scheduler ni parada. El historial
    trae por epoca `rec`, `pred`, `lin`, `num_lin` y `den_lin` (medias de los
    lotes; `lin = num_lin / den_lin`). Con `calibracion = {modo: epoca}` (design
    6) `L_pred` se reemplaza por `L_cal` con V2+V4+V1 y `a`, `b`, `c` fijos por
    epoca y sin gradiente; el historial trae `cal`, `a`, `b` y `c`. En cada
    epoca de `cortes` llama a `en_corte(epoca, red, dinamica, cal_epoca=...)`
    con una copia profunda del estado (la copia no sobrevive al corte salvo lo
    que `en_corte` guarde).
    """
    import copy

    import torch

    h, m = int(config["h"]), int(config["m"])
    if len(pares) == 0:
        raise ValueError("sin pares para ajustar")
    datos = _tensores_fit(pares, ventana, config)
    n = len(pares)
    ks_t = torch.tensor(datos["ks_t"], dtype=torch.long)
    x0 = torch.tensor(datos["x0"], dtype=torch.float32)
    xk_t = torch.tensor(np.nan_to_num(datos["xk"]), dtype=torch.float32)
    mp_t = torch.tensor(np.nan_to_num(datos["mp"]), dtype=torch.float32)
    con_calendario = bool(datos["con_calendario"])
    cseq = torch.tensor(np.nan_to_num(datos["cseq"]), dtype=torch.float32)
    mascara = datos["mascara"]
    pesos = datos["pesos"]
    b_din = dinamica.B if con_calendario else None

    cal = config.get("calibracion")
    epoca_cal = cal is not None and str(cal.get("modo", "final")) == "epoca"
    control = bool(cal.get("control", False)) if epoca_cal else False
    if epoca_cal:
        from . import calibracion, gec as gec_mod

        alpha = float(cal.get("alpha", calibracion.ALPHA))
        umbral_np = np.asarray(ventana.umbrales, dtype=float)[:SERIES_MP]
        umbral_t = torch.tensor(umbral_np, dtype=torch.float32)
        desv_np = np.asarray(ventana.desv, dtype=float)[:SERIES_MP]
        sigma_t = torch.tensor(
            np.where(desv_np > 0, desv_np, 1.0), dtype=torch.float32
        )
        media_t = torch.tensor(
            np.asarray(ventana.media, dtype=float)[:SERIES_MP], dtype=torch.float32
        )
        y_cal_t = torch.tensor(np.nan_to_num(datos["y_cal"]), dtype=torch.float32)
        w_cal_t = torch.tensor(
            np.nan_to_num(datos["pesos_cal"]), dtype=torch.float32
        )
        mask_cal_t = torch.tensor(datos["mascara_cal"], dtype=torch.float32)
        t_pos = np.asarray(pares.pos, dtype=int) - 1
        xt_all = calibracion.media_movil_24h(ventana.raw)[:, :SERIES_MP]
        gec_all = gec_mod.zone_mask(ventana.index)
        bloques = _bloques_hp(ventana, h)
        xt_np = xt_all[t_pos]
        z_cal_t = torch.tensor(
            calibracion.exceso_v241(xt_np, umbral_np), dtype=torch.float32
        )
        g_t = torch.tensor(
            gec_all[t_pos].astype(float)[:, None],
            dtype=torch.float32,
        )
        a_vig = np.zeros(SERIES_MP)
        b_vig = np.ones(SERIES_MP)
        c_vig = np.zeros(SERIES_MP)

    torch.manual_seed(int(seed))
    opt = _optimizador_hp(net, dinamica.parametros(), config.get("weight_decay", 0.0))
    cortes = tuple(sorted(int(c) for c in cortes))
    historial: list[dict] = []
    evaluaciones: dict[int, dict] = {}
    centrada = str(config.get("l_lin", "z2")) == "centrada"
    ridge = isinstance(dinamica, DinamicaRidge)
    if str(config.get("fase", "")) == "fija":
        estado_rng = torch.get_rng_state()
        try:
            fila_cero = _epoca_cero_hp(net, pares, ventana, config, datos=datos)
        finally:
            torch.set_rng_state(estado_rng)
        if ridge:
            fila_cero["recortes"] = int(dinamica.recortes)
            fila_cero["rho_ridge"] = float(dinamica.rho_ridge)
        historial.append(fila_cero)

    for epoca in range(1, int(epocas) + 1):
        if ridge:
            net.eval()
            dinamica.actualizar(net, pares.x0, pares.x1, pares.c)
        net.train()
        suma = {"rec": 0.0}
        if epoca_cal:
            suma["cal"] = 0.0
            a_t = torch.tensor(a_vig, dtype=torch.float32)
            b_t = torch.tensor(b_vig, dtype=torch.float32)
            c_t = torch.tensor(c_vig, dtype=torch.float32)
        else:
            suma["pred"] = 0.0
        suma["num_lin"] = 0.0
        suma["den_lin"] = 0.0
        if centrada:
            suma["lin"] = 0.0
            suma["eps_lin"] = 0.0
        lotes = 0
        perm = torch.randperm(n)
        for i in range(0, n, aedmd.BATCH):
            idx = perm[i : i + aedmd.BATCH]
            idx_np = idx.numpy()
            z0 = net.encode(x0[idx])
            l_rec = koopman.perdida_rec(
                net.decode(z0), x0[idx][:, : SERIES_MP * h]
            )
            a = dinamica.matriz().to(z0.dtype)
            zs = aedmd.rollout_latente(
                z0, a, b_din, cseq[idx] if con_calendario else None, aedmd.HORIZONTE
            )
            zhat = zs[:, ks_t]
            mb = mascara[idx_np]
            pred = net.decode(zhat.reshape(-1, zhat.shape[-1])).reshape(
                len(idx), len(datos["ks_t"]), -1
            )
            if epoca_cal:
                l_cal = perdida_cal(
                    pred[:, :, :SERIES_MP],
                    y_cal_t[idx],
                    w_cal_t[idx],
                    mask_cal_t[idx],
                    sigma_t,
                    media_t,
                    g_t[idx],
                    z_cal_t[idx],
                    a_t,
                    b_t,
                    c_t,
                )
                largo = l_rec + l_cal
            else:
                l_pred = perdida_pred(
                    pred[:, :, :SERIES_MP],
                    mp_t[idx],
                    pesos[idx_np],
                    mb,
                    ponderar=bool(config.get("ponderar", True)),
                )
                largo = l_rec + l_pred
            objetivo = net.encode(xk_t[idx].reshape(-1, xk_t.shape[-1])).reshape(
                len(idx), len(datos["ks_t"]), -1
            )
            if centrada:
                z8 = torch.cat([z0[:, None], objetivo], dim=1)
                num, den, eps, lin = perdida_lin_centrada(zhat, z8, mb)
            else:
                num, den, lin = perdida_lin(zhat, objetivo, mb)
            loss = largo + float(w_lin) * lin
            opt.zero_grad()
            loss.backward()
            opt.step()
            suma["rec"] += float(l_rec.detach())
            if epoca_cal:
                suma["cal"] += float(l_cal.detach())
            else:
                suma["pred"] += float(l_pred.detach())
            suma["num_lin"] += float(num.detach())
            suma["den_lin"] += float(den.detach())
            if centrada:
                suma["lin"] += float(lin.detach())
                suma["eps_lin"] += float(eps.detach())
            lotes += 1
        datos_cal = None
        if epoca_cal:
            net.eval()
            if ridge:
                dinamica.actualizar(net, pares.x0, pares.x1, pares.c)
            a_cal, b_cal = _matriz_y_b(dinamica, ventana)
            datos_aj = _calibrar_epoca(
                ventana,
                net,
                a_cal,
                b_cal,
                h,
                m,
                bloques,
                alpha,
                xt_all,
                gec_all,
                control=control,
            )
            if not control:
                a_vig, b_vig, c_vig = calibracion.actualizar_v241(
                    (a_vig, b_vig, c_vig),
                    (
                        np.asarray(datos_aj["a"], dtype=float),
                        np.asarray(datos_aj["b"], dtype=float),
                        np.asarray(datos_aj["c"], dtype=float),
                    ),
                    epoca,
                )
            else:
                a_vig = np.zeros(SERIES_MP)
                b_vig = np.ones(SERIES_MP)
                c_vig = np.zeros(SERIES_MP)
            datos_cal = {
                "a": [float(v) for v in a_vig],
                "b": [float(v) for v in b_vig],
                "c": [float(v) for v in c_vig],
                "n": list(datos_aj["n"]),
                "epoca": int(epoca),
            }
        medias = {clave: valor / lotes for clave, valor in suma.items()}
        if epoca_cal:
            medias["pred"] = None
            medias["a"] = list(datos_cal["a"])
            medias["b"] = list(datos_cal["b"])
            medias["c"] = list(datos_cal["c"])
            medias["n"] = list(datos_cal["n"])
            medias["epoca"] = int(datos_cal["epoca"])
        if not centrada:
            medias["lin"] = medias["num_lin"] / max(medias["den_lin"], 1e-12)
        if ridge:
            medias["recortes"] = int(dinamica.recortes)
            medias["rho_ridge"] = float(dinamica.rho_ridge)
        historial.append({"epoca": epoca, **medias})
        if epoca in cortes:
            net.eval()
            if ridge and not epoca_cal:
                dinamica.actualizar(net, pares.x0, pares.x1, pares.c)
            copia_red = copy.deepcopy(net)
            copia_din = copy.deepcopy(dinamica)
            if en_corte is not None:
                if epoca_cal:
                    evaluaciones[epoca] = en_corte(
                        epoca, copia_red, copia_din, cal_epoca=datos_cal
                    )
                else:
                    evaluaciones[epoca] = en_corte(epoca, copia_red, copia_din)
            else:
                evaluaciones[epoca] = {"red": copia_red, "dinamica": copia_din}
            net.train()

    net.eval()
    return {
        "net": net,
        "dinamica": dinamica,
        "historial": historial,
        "cortes": evaluaciones,
        "lambda_max": float(dinamica.lambda_max()),
    }


# --- Evaluacion de un corte (design 6) -----------------------------------------
def _matriz_y_b(dinamica, ventana):
    """`A` y `B` (o `None` sin calendario) de la dinamica, en numpy."""
    import torch

    a = dinamica.matriz()
    a = a.detach().cpu().double().numpy() if torch.is_tensor(a) else np.asarray(a, float)
    b = getattr(dinamica, "B", None)
    if b is None or ventana.c is None:
        return np.asarray(a, dtype=float), None
    b = b.detach().cpu().double().numpy() if torch.is_tensor(b) else np.asarray(b, float)
    return np.asarray(a, dtype=float), np.asarray(b, dtype=float)


def _diagnosticos_hp(
    ventana,
    red,
    A,
    B,
    config: dict,
    tramo: str,
    semilla: int,
    combo,
    corte: int,
    variante: str,
):
    """Tablas de linealidad y de error de un tramo (design 6).

    `linealidad`: por k = 1..24, zona y variante, la suma de
    `||ẑ_{t+k} - z_{t+k}||²` (`num_lin`), la de `||z_{t+k}||²` (`den_lin`), la de
    `||z_t - z_{t+k}||²` (`quieto`) y `n`. `error`: la SSE en µg/m³ por serie del
    error de red (`dec(enc(x_{t+k}))` frente al real) y del de dinámica
    (`dec(ẑ_{t+k})` frente a `dec(enc(x_{t+k}))`). Solo filas con estado completo
    en `t` y `t+k` y con el real de `t+k` finito; la zona sale de la hora local
    de `t`.
    """
    import torch

    from . import gec

    if tramo not in ventana.tramos:
        return [], []
    h, m = int(config["h"]), int(config["m"])
    ini, fin = ventana.tramos[tramo]
    lo = aedmd._lo(ventana, h, m, ini)
    if lo > fin:
        return [], []
    n = fin - lo + 1
    if n <= 1:
        return [], []
    states = dmdc.states_in(ventana, h, lo, fin, m)
    estado_ok = dmd.state_mask(states, ventana.observado[lo : fin + 1])
    A_t = torch.tensor(np.asarray(A, dtype=float), dtype=torch.float32)
    B_t = None if B is None else torch.tensor(np.asarray(B, dtype=float), dtype=torch.float32)
    if B_t is not None:
        cseq = aedmd._control_pasos(ventana, lo, fin)
        control_ok = np.isfinite(cseq).all(axis=(1, 2))
        c_t = torch.tensor(np.nan_to_num(cseq), dtype=torch.float32)
    else:
        control_ok = np.ones(n, dtype=bool)
        c_t = None
    with torch.no_grad():
        x = torch.tensor(np.nan_to_num(states), dtype=torch.float32)
        z = red.encode(x).numpy().astype(float)
        rec = koopman._desnormaliza(
            red.decode(torch.tensor(z, dtype=torch.float32))
            .numpy()
            .astype(float)[:, :SERIES_MP],
            ventana,
        )
        zs = aedmd.rollout_latente(
            torch.tensor(z, dtype=torch.float32), A_t, B_t, c_t, koopman.K_DIAG
        ).numpy().astype(float)
        din = [
            koopman._desnormaliza(
                red.decode(torch.tensor(zs[:, k - 1], dtype=torch.float32))
                .numpy()
                .astype(float)[:, :SERIES_MP],
                ventana,
            )
            for k in range(1, koopman.K_DIAG + 1)
        ]
    raw = np.asarray(ventana.raw, dtype=float)[:, :SERIES_MP]
    real_ok = np.isfinite(raw).all(axis=1)
    zonas = gec.zone_mask(ventana.index[lo : fin + 1])
    nombre_combo = combo_id(combo) if combo is not None else None
    filas_lin: list[dict] = []
    filas_err: list[dict] = []
    for k in range(1, koopman.K_DIAG + 1):
        i = np.arange(n - k)
        sel = estado_ok[i] & estado_ok[i + k] & control_ok[i] & real_ok[lo + i + k]
        if not sel.any():
            continue
        for zona, es_gec in ((gec.ZONA_GEC, True), (gec.ZONA_FUERA, False)):
            rows = sel & (zonas[i] == es_gec)
            if not rows.any():
                continue
            ii = i[rows]
            num = ((zs[ii, k - 1] - z[ii + k]) ** 2).sum(axis=1)
            den = (z[ii + k] ** 2).sum(axis=1)
            quieto = ((z[ii] - z[ii + k]) ** 2).sum(axis=1)
            filas_lin.append(
                {
                    "ventana": ventana.nombre,
                    "tramo": tramo,
                    "semilla": int(semilla),
                    "combo": nombre_combo,
                    "corte": int(corte),
                    "zona": zona,
                    "variante": variante,
                    "k": k,
                    "num_lin": float(num.sum()),
                    "den_lin": float(den.sum()),
                    "quieto": float(quieto.sum()),
                    "n": int(rows.sum()),
                }
            )
            real = raw[lo + ii + k]
            red_k = rec[ii + k]
            dinam = din[k - 1][ii]
            for serie in range(SERIES_MP):
                filas_err.append(
                    {
                        "ventana": ventana.nombre,
                        "tramo": tramo,
                        "semilla": int(semilla),
                        "combo": nombre_combo,
                        "corte": int(corte),
                        "zona": zona,
                        "variante": variante,
                        "k": k,
                        "serie": serie,
                        "sse_red": float(((red_k[:, serie] - real[:, serie]) ** 2).sum()),
                        "sse_din": float(((dinam[:, serie] - red_k[:, serie]) ** 2).sum()),
                    }
                )
    return filas_lin, filas_err


def _filas_modos_hp(ventana, semilla: int, combo, corte: int, momento: str, dinamica):
    """Una fila por autovalor de los modos (`r`, `theta`) con `cond_P` (design 6)."""
    modos = dinamica.modos() if hasattr(dinamica, "modos") else {}
    r = np.asarray(modos.get("r", []), dtype=float)
    theta = np.asarray(modos.get("theta", []), dtype=float)
    if len(r) == len(theta):
        pares = list(zip(r, theta))
    else:
        pares = []
        for j in range(len(theta)):
            pares.append((r[j], theta[j]))
            pares.append((r[j], -theta[j]))
        for j in range(len(theta), len(r)):
            pares.append((r[j], 0.0))
    cond = dinamica.cond_P() if hasattr(dinamica, "cond_P") else float("nan")
    nombre_combo = combo_id(combo) if combo is not None else None
    return [
        {
            "ventana": ventana.nombre,
            "semilla": int(semilla),
            "combo": nombre_combo,
            "corte": int(corte),
            "momento": momento,
            "modo": modo,
            "r": float(ri),
            "theta": float(ti),
            "cond_P": float(cond),
        }
        for modo, (ri, ti) in enumerate(pares)
    ]


def predecir_filas_hp(
    ventana, modelo, A, B, h: int, m: int, ini: int, fin: int, filas
) -> np.ndarray:
    """Prediccion `(len(filas), 6)` en ug/m3 de las filas pedidas (design 6).

    `filas` son indices relativos a `ini` dentro de `[ini, fin]`; devuelve NaN
    fuera de rango o donde `predict_range_ae` daria NaN. Copia de
    `aedmd.predict_range_ae` restringida a esas filas; solo identidad (con
    `log1p` da error).
    """
    import torch

    if ventana.transformacion == "log1p":
        raise ValueError("predecir_filas_hp: solo transformacion 'ninguna'")
    filas_arr = np.asarray(filas, dtype=int).reshape(-1)
    out = np.full((len(filas_arr), SERIES_MP), np.nan)
    if filas_arr.size == 0 or fin < ini:
        return out
    n = fin - ini + 1
    idx = np.flatnonzero((filas_arr >= 0) & (filas_arr < n))
    if not idx.size:
        return out
    pos = ini + filas_arr[idx]
    lo = aedmd._lo(ventana, h, m, ini)
    ok_pos = pos >= lo
    if not ok_pos.any():
        return out
    idx = idx[ok_pos]
    pos = pos[ok_pos]
    z_vent = np.asarray(ventana.z, dtype=float)
    states = np.hstack([z_vent[pos - k] for k in range(h)])
    if ventana.meteo is not None:
        meteo = np.asarray(ventana.meteo, dtype=float)
        states = np.hstack([states, *[meteo[pos - k] for k in range(m)]])
    mask = dmd.state_mask(states, ventana.observado[pos])
    x = torch.tensor(np.nan_to_num(states), dtype=torch.float32)
    d = int(np.asarray(A).shape[0])
    A_t = torch.tensor(np.asarray(A, dtype=float), dtype=torch.float32)
    c_t = None
    if B is not None:
        c_np = np.asarray(ventana.c, dtype=float)
        cseq = np.full((len(pos), aedmd.HORIZONTE, c_np.shape[1]), np.nan)
        for k in range(aedmd.HORIZONTE):
            t_idx = pos + k
            ok = t_idx < len(c_np)
            cseq[ok, k] = c_np[t_idx[ok]]
        mask &= np.isfinite(cseq).all(axis=(1, 2))
        c_t = torch.tensor(np.nan_to_num(cseq), dtype=torch.float32)
        B_t = torch.tensor(np.asarray(B, dtype=float), dtype=torch.float32)
    else:
        B_t = None
    with torch.no_grad():
        z = modelo.encode(x)
        zs = aedmd.rollout_latente(z, A_t, B_t, c_t, aedmd.HORIZONTE)
        dec = modelo.decode(zs.reshape(-1, d)).reshape(len(x), aedmd.HORIZONTE, -1)
        pred_z = dec[:, :, :SERIES_MP].mean(dim=1).numpy().astype(float)
    filas_pred = pred_z * np.asarray(ventana.desv, dtype=float)[:SERIES_MP] + (
        np.asarray(ventana.media, dtype=float)[:SERIES_MP]
    )
    out[idx] = np.where(mask[:, None], filas_pred, np.nan)
    return out


def _calibrar_corte(
    ventana,
    red,
    A,
    B,
    h: int,
    m: int,
    bloques,
    alpha: float,
    semilla: int | None = None,
    salida: list | None = None,
) -> dict:
    """`a`, `b` y `n` por serie con la red y la dinamica de un corte (design 5)."""
    from . import calibracion

    target = np.asarray(ventana.target, dtype=float)
    n_series = target.shape[1]
    ys, yhats, stamps = [], [], []
    for ini, fin in bloques.rangos:
        rel = np.arange(0, fin - ini + 1, dtype=int)
        pred = predecir_filas_hp(ventana, red, A, B, h, m, ini, fin, rel)
        sel = bloques.calibracion[ini : fin + 1]
        if not sel.any():
            continue
        ys.append(target[ini : fin + 1][sel])
        yhats.append(pred[sel])
        if salida is not None:
            stamps.append(ventana.index[ini : fin + 1][sel])
    if ys:
        y = np.concatenate(ys, axis=0)
        yhat = np.concatenate(yhats, axis=0)
    else:
        y = np.zeros((0, n_series), dtype=float)
        yhat = np.zeros((0, n_series), dtype=float)
    if salida is not None and stamps:
        from .config import ALL_SERIES

        ts = stamps[0]
        for extra in stamps[1:]:
            ts = ts.append(extra)
        salida.append(
            calibracion.filas_bloques_predicciones(
                ventana.nombre,
                0 if semilla is None else semilla,
                ts,
                y,
                yhat,
                ALL_SERIES,
            )
        )
    a, b, n = [], [], []
    for s in range(n_series):
        av, bv = calibracion.ajustar(y[:, s], yhat[:, s], ventana.umbrales[s], alpha)
        a.append(float(av))
        b.append(float(bv))
        n.append(int(np.sum(np.isfinite(y[:, s]) & np.isfinite(yhat[:, s]))))
    return {"a": a, "b": b, "n": n}


def _calibrar_epoca(
    ventana,
    red,
    A,
    B,
    h: int,
    m: int,
    bloques,
    alpha: float,
    xt_all,
    gec_all,
    control: bool = False,
) -> dict:
    """`a`, `b`, `c` y `n` de V2+V4+V1 por serie con la red de la epoca (design 7).

    Predice los bloques con los 24 pasos (`predecir_filas_hp`) y ajusta por
    NNLS con `calibracion.ajustar_v241`; con `control` devuelve identidad.
    """
    from . import calibracion

    target = np.asarray(ventana.target, dtype=float)
    n_series = target.shape[1]
    ys, yhats, xts, gs = [], [], [], []
    for ini, fin in bloques.rangos:
        rel = np.arange(0, fin - ini + 1, dtype=int)
        pred = predecir_filas_hp(ventana, red, A, B, h, m, ini, fin, rel)
        sel = bloques.calibracion[ini : fin + 1]
        if not sel.any():
            continue
        ys.append(target[ini : fin + 1][sel])
        yhats.append(pred[sel])
        xts.append(np.asarray(xt_all)[ini : fin + 1][sel])
        gs.append(np.asarray(gec_all)[ini : fin + 1][sel])
    if ys:
        y = np.concatenate(ys, axis=0)
        yhat = np.concatenate(yhats, axis=0)
        xt = np.concatenate(xts, axis=0)
        g = np.concatenate(gs, axis=0)
    else:
        y = np.zeros((0, n_series), dtype=float)
        yhat = np.zeros((0, n_series), dtype=float)
        xt = np.zeros((0, n_series), dtype=float)
        g = np.zeros((0,), dtype=bool)
    a, b, c, n = [], [], [], []
    for s in range(n_series):
        if control:
            av, bv, cv = 0.0, 1.0, 0.0
        else:
            av, bv, cv = calibracion.ajustar_v241(
                y[:, s], yhat[:, s], xt[:, s], ventana.umbrales[s], g, alpha
            )
        a.append(float(av))
        b.append(float(bv))
        c.append(float(cv))
        n.append(int(np.sum(np.isfinite(y[:, s]) & np.isfinite(yhat[:, s]))))
    return {"a": a, "b": b, "c": c, "n": n}


def _aplicar_calibracion(pred: np.ndarray, datos: dict) -> np.ndarray:
    """Aplica `max(0, a + b*yhat)` por serie a la prediccion `pred`."""
    from . import calibracion

    out = np.empty_like(pred, dtype=float)
    for s in range(pred.shape[1]):
        out[:, s] = calibracion.aplicar(pred[:, s], datos["a"][s], datos["b"][s])
    return out


def evaluar_corte(
    ventana,
    red,
    dinamica,
    pre: dict,
    pares,
    config: dict,
    tramo: str = "valid",
    semilla: int = 0,
    combo=None,
    corte: int = 0,
    bloques=None,
    bloques_salida=None,
    cal_epoca=None,
):
    """Un corte (design 6): predicciones y diagnosticos de la aprendida, ridge y pre.

    Predice el tramo (`train` si la ventana no tiene el tramo pedido) con la
    dinamica entrenada (aprendida), con el ridge 1e-4 del latente del corte
    (`@ridge`) y con el precalentado (`@pre`). Con `calibracion` final (design
    5) calibra la `aprendida` con los bloques apartados (`a`, `b` y `n` en
    `calibracion`) y deja la prediccion sin calibrar en `sin_calibrar`. Con
    `modo = epoca` (design 7) aplica `cal_epoca` (V2+V4+V1) a la `aprendida` y
    deja la sin calibrar en `sin_calibrar`.
    Devuelve `predicciones`, `linealidad`, `error`, `modos`, `A_ridge`,
    `B_ridge`, `lambda_max`, `hp_corte` (una fila si la dinamica es
    `ridge_epoca`, vacia si no) y `calibracion` (o `None`).
    """
    import torch

    h, m = int(config["h"]), int(config["m"])
    a_ap, b_ap = _matriz_y_b(dinamica, ventana)
    con_calendario = pares.c is not None and np.shape(pares.c)[1] > 0
    with torch.no_grad():
        x0 = torch.tensor(np.asarray(pares.x0, dtype=float), dtype=torch.float32)
        x1 = torch.tensor(np.asarray(pares.x1, dtype=float), dtype=torch.float32)
        z0 = red.encode(x0).numpy().astype(float)
        z1 = red.encode(x1).numpy().astype(float)
    c_np = np.asarray(pares.c, dtype=float) if con_calendario else None
    a_r, b_r = aedmd.ridge_latente(z0, c_np, z1, koopman.RIDGE_KOOP)
    pre_base = pre.get("pre", pre)
    variantes = {
        "aprendida": (red, a_ap, b_ap),
        "ridge": (red, a_r, b_r),
        "pre": (pre_base["red"], pre_base["A"], pre_base["B"]),
    }
    tramos = [tramo] if tramo in ventana.tramos else ["train"]
    predicciones = {
        nombre: {
            t: aedmd.predict_range_ae(ventana, r, A, B, h, m, *ventana.tramos[t])
            for t in tramos
        }
        for nombre, (r, A, B) in variantes.items()
    }
    cal_doc = None
    cal = config.get("calibracion")
    if cal is not None and str(cal.get("modo", "final")) == "final":
        from . import calibracion

        if bloques is None:
            bloques = _bloques_hp(ventana, h)
        cal_doc = _calibrar_corte(
            ventana,
            red,
            a_ap,
            b_ap,
            h,
            m,
            bloques,
            float(cal.get("alpha", calibracion.ALPHA)),
            semilla=semilla,
            salida=bloques_salida,
        )
        sin_calibrar = {}
        for t in tramos:
            pred = predicciones["aprendida"].get(t)
            if pred is None:
                continue
            sin_calibrar[t] = pred
            predicciones["aprendida"][t] = _aplicar_calibracion(pred, cal_doc)
        predicciones["sin_calibrar"] = sin_calibrar
    elif cal is not None and str(cal.get("modo", "final")) == "epoca":
        from . import calibracion, gec as gec_mod

        if cal_epoca is None:
            raise ValueError("evaluar_corte: falta cal_epoca con modo 'epoca'")
        cal_doc = {
            "a": [float(v) for v in cal_epoca["a"]],
            "b": [float(v) for v in cal_epoca["b"]],
            "c": [float(v) for v in cal_epoca["c"]],
            "n": [int(v) for v in cal_epoca.get("n", [0] * len(cal_epoca["a"]))],
            "epoca": int(cal_epoca.get("epoca", 0)),
        }
        xt_all = calibracion.media_movil_24h(ventana.raw)[:, :SERIES_MP]
        gec_all = gec_mod.zone_mask(ventana.index)
        sin_calibrar = {}
        for t in tramos:
            pred = predicciones["aprendida"].get(t)
            if pred is None:
                continue
            sin_calibrar[t] = pred
            ini_t, fin_t = ventana.tramos[t]
            predicciones["aprendida"][t] = aedmd._aplicar_cal_v241(
                ventana,
                pred,
                cal_doc,
                xt_all[ini_t : fin_t + 1],
                gec_all[ini_t : fin_t + 1],
            )
        predicciones["sin_calibrar"] = sin_calibrar
    bloques_out = None
    if cal is not None and str(cal.get("modo", "final")) == "apartar":
        bloques_b = _bloques_hp(ventana, h)
        pos_b = np.flatnonzero(bloques_b.calibracion)
        if pos_b.size:
            pred_b = predecir_filas_hp(
                ventana, red, a_ap, b_ap, h, m, 0, len(ventana.index) - 1, pos_b
            )
        else:
            pred_b = np.zeros((0, SERIES_MP), dtype=float)
        bloques_out = {"pos": pos_b, "pred": pred_b}
    filas_lin: list[dict] = []
    filas_err: list[dict] = []
    for variante in ("aprendida", "ridge"):
        r, A, B = variantes[variante]
        for t in tramos:
            lin, err = _diagnosticos_hp(
                ventana, r, A, B, config, t, semilla, combo, corte, variante
            )
            filas_lin += lin
            filas_err += err
    hp_corte: list[dict] = []
    es_fija = str(config.get("fase", "")) == "fija"
    if getattr(dinamica, "tipo", None) == "ridge_epoca" or es_fija:
        eval_tramo = tramo if tramo in ventana.tramos else "train"
        ini_e, fin_e = ventana.tramos[eval_tramo]
        pred_eval = predicciones["aprendida"].get(eval_tramo)
        rmse_eval = (
            _media_rmse(ventana, pred_eval, eval_tramo)
            if pred_eval is not None
            else None
        )
        ini_t, fin_t = ventana.tramos["train"]
        rel_train = np.arange(0, fin_t - ini_t + 1, PASO_RMSE_TRAIN)
        if cal is not None and str(cal.get("modo", "final")) == "apartar":
            bloques_corte = _bloques_hp(ventana, h)
            en_bloque = np.zeros(len(ventana.index), dtype=bool)
            for b_ini, b_fin in bloques_corte.rangos:
                en_bloque[b_ini : b_fin + 1] = True
            rel_train = rel_train[~en_bloque[ini_t + rel_train]]
        pred_train = predecir_filas_hp(
            ventana, red, a_ap, b_ap, h, m, ini_t, fin_t, rel_train
        )
        target_train = np.asarray(ventana.target, dtype=float)[ini_t : fin_t + 1]
        rmse_train = _rmse_medio(target_train[rel_train], pred_train)
        hp_corte.append(
            {
                "ventana": ventana.nombre,
                "tramo": eval_tramo,
                "semilla": int(semilla),
                "combo": combo_id(combo) if combo is not None else None,
                "corte": int(corte),
                "rmse_train": rmse_train,
                "rmse_eval": rmse_eval,
                "n_train": int(len(rel_train)),
                "n_eval": int(fin_e - ini_e + 1),
                "recortes": int(getattr(dinamica, "recortes", 0)),
                "rho_ridge": float(getattr(dinamica, "rho_ridge", float("nan"))),
            }
        )
    reconstruccion = None
    if es_fija:
        eval_tramo = tramo if tramo in ventana.tramos else "train"
        ini_r, fin_r = ventana.tramos[eval_tramo]
        reconstruccion, _ = aedmd._reconstruccion(
            ventana, red, h, m, ini_r, fin_r
        )
    return {
        "predicciones": predicciones,
        "linealidad": filas_lin,
        "error": filas_err,
        "modos": _filas_modos_hp(ventana, semilla, combo, corte, str(corte), dinamica),
        "A_ridge": a_r,
        "B_ridge": b_r,
        "lambda_max": float(dinamica.lambda_max()),
        "hp_corte": hp_corte,
        "reconstruccion": reconstruccion,
        "calibracion": cal_doc,
        "bloques": bloques_out,
    }


# --- Una ventana, un combo y una semilla (design 4 y 5) ------------------------
# Precalentado por (ventana, semilla, aumentado, decoder): lo comparten los combos.
_CACHE_PRE: dict = {}


def limpiar_cache_pre() -> None:
    """Vacia el cache del precalentado (tests y cambios de ventana)."""
    _CACHE_PRE.clear()


def _calibracion_llave(cal: dict | None):
    """Huella hashable de `params.calibracion` para caches y comparaciones."""
    if not cal:
        return None
    return (
        str(cal.get("modo", "final")),
        float(cal.get("alpha", 0.02)),
        bool(cal.get("control", False)),
    )


def _llave_pre(ventana, config: dict, seed: int) -> tuple:
    return (
        ventana.nombre,
        int(seed),
        bool(config.get("aumentado", False)),
        str(config.get("decoder", "mlp")),
        int(config["h"]),
        int(config["m"]),
        int(config.get("d", D_HP)),
        tuple(int(c) for c in (config.get("capas") or (512, 256))),
        float(config.get("dropout", 0.0)),
        float(config.get("weight_decay", 0.0)),
        _calibracion_llave(config.get("calibracion")),
    )


def _precalentado(ventana, config: dict, seed: int) -> dict:
    """AE beta 0 de `E0_HP` epocas y ridge, una vez por (ventana, semilla)."""
    llave = _llave_pre(ventana, config, seed)
    if llave in _CACHE_PRE:
        return _CACHE_PRE[llave]
    h, m = int(config["h"]), int(config["m"])
    pares = _pares_sin_bloques(ventana, h, m, config.get("calibracion"))
    if len(pares) == 0:
        raise ValueError("sin pares para ajustar")
    red, curva = calentar_hp(pares, ventana, config, seed)
    pre = iniciar_hp(red, pares, config)
    pre["pares"] = pares
    pre["curva_pre"] = curva
    _CACHE_PRE[llave] = pre
    return pre


def ajustar_hp(
    ventana,
    config: dict,
    combo: dict,
    seed: int = 0,
    cortes=CORTES,
    tramo: str = "valid",
    con_redes: bool = False,
    bloques_salida=None,
) -> dict:
    """Una ventana, un combo y una semilla hasta `max(cortes)` (design 5).

    El precalentado sale del cache por (ventana, semilla) y `@pre` se comparte
    entre combos. Cada corte se evalua con `evaluar_corte`; con `con_redes` el
    corte guarda ademas la red y la dinamica copiadas (para `serializar_red`).
    Devuelve los cortes, el historial, los modos de inicio y la curva del
    precalentado.
    """
    import copy

    config = dict(config)
    pre = _precalentado(ventana, config, seed)
    pares = pre["pares"]
    modal = pre["modal"]
    red = copy.deepcopy(pre["red"])
    if str(config.get("dinamica", "modal")) == "ridge_epoca":
        dinamica = DinamicaRidge(
            int(np.asarray(pre["A_r"]).shape[0]),
            A_init=pre["A_r"],
            B_init=pre["B_r"],
            con_aumentado=bool(config.get("aumentado", False)),
        )
    else:
        dinamica = _dinamica_de_modo(config, modal, pre["B_r"], combo["param_r"])
    w_lin = float(combo["w_lin_factor"]) * float(config.get("w_lin_base", 1.0))
    modos_inicio = _filas_modos_hp(ventana, seed, combo, 0, "inicio", dinamica)
    evaluaciones: dict[int, dict] = {}
    bloques = None
    cal = config.get("calibracion")
    if cal is not None and str(cal.get("modo", "final")) == "final":
        bloques = _bloques_hp(ventana, int(config["h"]))

    def en_corte(epoca, red_corte, din_corte, cal_epoca=None):
        evaluacion = evaluar_corte(
            ventana,
            red_corte,
            din_corte,
            pre,
            pares,
            config,
            tramo=tramo,
            semilla=seed,
            combo=combo,
            corte=int(epoca),
            bloques=bloques,
            bloques_salida=bloques_salida,
            cal_epoca=cal_epoca,
        )
        if con_redes:
            evaluacion["red"] = red_corte
            evaluacion["dinamica"] = din_corte
        evaluaciones[int(epoca)] = evaluacion

    ajuste = fit_hp(
        red,
        dinamica,
        pares,
        ventana,
        config,
        max(int(c) for c in cortes),
        seed,
        w_lin=w_lin,
        cortes=cortes,
        en_corte=en_corte,
    )
    return {
        "semilla": int(seed),
        "combo": dict(combo),
        "config": config,
        "tramo": tramo,
        "w_lin": w_lin,
        "cortes": evaluaciones,
        "historial": ajuste["historial"],
        "curva_pre": pre["curva_pre"],
        "modos_inicio": modos_inicio,
        "lambda_max": ajuste["lambda_max"],
        "A_ridge": pre["A_r"],
        "B_ridge": pre["B_r"],
    }


# --- Busqueda y eleccion (design 7) --------------------------------------------
def _cortes(cortes) -> tuple[int, ...]:
    """Cortes ordenados y sin repetir (`CORTES` si no se piden otros)."""
    return tuple(sorted(int(c) for c in (CORTES if cortes is None else cortes)))


def _fila_curva(ventana, semilla: int, combo: dict, ajuste: dict) -> dict:
    """Una fila de `hp_curvas`: perdidas por epoca y curva del precalentado."""
    return {
        "ventana": ventana.nombre,
        "semilla": int(semilla),
        "combo": combo_id(combo),
        "historial": ajuste["historial"],
        "curva_pre": ajuste["curva_pre"],
    }


def _media_rmse_pond(ventana, pred, tramo: str, filas=None) -> float | None:
    """`rmse_pond` medio de las 6 series de un tramo (filas comunes si se piden)."""
    ini, fin = ventana.tramos[tramo]
    target = ventana.target[ini : fin + 1]
    valores = pred
    if filas is not None:
        target = target[filas]
        valores = pred[filas]
    metricas = [
        metrics.rmse_pond(target[:, s], valores[:, s], ventana.umbrales[s])
        for s in range(target.shape[1])
    ]
    finitos = [float(valor) for valor in metricas if np.isfinite(valor)]
    return float(np.mean(finitos)) if finitos else None


def _rmse_medio(target, pred) -> float | None:
    """Media de las 6 series de `metrics.rmse` (sin pesos) en µg/m³ (design 6)."""
    target = np.asarray(target, dtype=float)
    valores = np.asarray(pred, dtype=float)
    metricas = []
    for s in range(target.shape[1]):
        ok = np.isfinite(target[:, s]) & np.isfinite(valores[:, s])
        if not ok.any():
            metricas.append(float("nan"))
            continue
        metricas.append(metrics.rmse(target[ok, s], valores[ok, s]))
    finitos = [float(valor) for valor in metricas if np.isfinite(valor)]
    return float(np.mean(finitos)) if finitos else None


def _media_rmse(ventana, pred, tramo: str, filas=None) -> float | None:
    """Media de las 6 series de `metrics.rmse` (sin pesos) en µg/m³ (design 6)."""
    ini, fin = ventana.tramos[tramo]
    target = np.asarray(ventana.target, dtype=float)[ini : fin + 1]
    valores = np.asarray(pred, dtype=float)
    if filas is not None:
        target = target[filas]
        valores = valores[filas]
    return _rmse_medio(target, valores)


def _ensamble(valores: list) -> np.ndarray | None:
    """Media sobre las semillas; NaN en las filas donde falta alguna (design 4)."""
    arrays = [None if valor is None else np.asarray(valor, dtype=float) for valor in valores]
    validos = [array for array in arrays if array is not None]
    if not validos:
        return None
    base = validos[0]
    pila = []
    for array in arrays:
        if array is None or array.shape != base.shape:
            pila.append(np.full_like(base, np.nan))
        else:
            pila.append(array)
    return np.mean(np.stack(pila, axis=0), axis=0)


def _cal_doc(config: dict) -> dict | None:
    """Documento base de `calibracion.json` o `None` sin `params.calibracion`.

    Con `modo = 'apartar'` no se calibra ni se escribe `calibracion.json`
    (design 1).
    """
    if config.get("calibracion") is None:
        return None
    from . import calibracion

    cal = config["calibracion"]
    if str(cal.get("modo", "final")) == "apartar":
        return None
    return {
        "modo": str(cal.get("modo", "final")),
        "alpha": float(cal.get("alpha", calibracion.ALPHA)),
        "control": bool(cal.get("control", False)),
        "filas": [],
        "bloques": {},
    }


def _anotar_bloques(doc, ventana, h: int) -> None:
    """Registra en `doc["bloques"]` el registro de bloques de la ventana."""
    if doc is None:
        return
    if ventana.nombre not in doc["bloques"]:
        doc["bloques"][ventana.nombre] = _bloques_hp(ventana, h).registro


def _concat_bloques(filas) -> "object":
    """Concatena las tablas de predicciones de bloques (o vacia con columnas)."""
    import pandas as pd

    from . import calibracion

    if not filas:
        return pd.DataFrame(columns=list(calibracion.COLUMNAS_BLOQUES))
    return pd.concat(filas, ignore_index=True)


def _anotar_calibracion(
    doc,
    ventana_nombre: str,
    semilla: int,
    combo_nombre,
    corte,
    datos: dict | None,
) -> None:
    """Agrega una fila por serie con `a`, `b` y `n` de un corte (design 5 y 9)."""
    if doc is None or not datos:
        return
    from .config import ALL_SERIES

    for s, slug in enumerate(ALL_SERIES):
        if s >= len(datos.get("a", [])):
            break
        fila = {
            "ventana": str(ventana_nombre),
            "semilla": int(semilla),
            "combo": None if combo_nombre is None else str(combo_nombre),
            "corte": None if corte is None else int(corte),
            "serie": slug,
            "a": float(datos["a"][s]),
            "b": float(datos["b"][s]),
            "n": int(datos.get("n", [0] * (s + 1))[s]),
        }
        if "c" in datos:
            fila["c"] = float(datos["c"][s])
        if "epoca" in datos:
            fila["epoca"] = int(datos["epoca"])
        doc["filas"].append(fila)


def _resumen_cal(cals: list[dict]) -> dict | None:
    """Mediana de `a`, `b`, `c`, `n` y `epoca` de las calibraciones de un corte."""
    if not cals:
        return None
    n_series = len(cals[0]["a"])

    def mediana(clave: str) -> list[float]:
        return [
            float(np.median([x[clave][s] for x in cals])) for s in range(n_series)
        ]

    return {
        "a": mediana("a"),
        "b": mediana("b"),
        "c": mediana("c"),
        "n": [int(round(float(np.median([x["n"][s] for x in cals])))) for s in range(n_series)],
        "epoca": int(round(float(np.median([x.get("epoca", 0) for x in cals])))),
    }


def search_hp(
    ventanas: list,
    ventana_test,
    config: dict,
    combos=None,
    cortes=None,
    seed: int = 0,
    tolerancia: float = 0.02,
    semillas=None,
    redes=None,
    sin_eleccion: bool = False,
) -> dict:
    """Busqueda (design 4 y 7): combos x (12 ventanas + test), N semillas, 4 cortes.

    Cada combo corre una vez por ventana y semilla hasta el ultimo corte; los
    candidatos son los pares (combo, corte) y su prediccion es la media sobre
    las semillas (`np.mean`; una fila sin todas las semillas queda en NaN y sale
    por las filas comunes). Las filas de `configs` traen el `rmse_pond` medio de
    las 12 ventanas en filas comunes, el F1 del `ICAP_zona` acumulado, las
    metricas por semilla y las de test (solo descripcion: el test no entra en
    `dmdc.choose_elegida`). Devuelve la elegida, las filas, las predicciones de
    la elegida (12 + test, aprendida, ridge y pre), las predicciones de todos los
    candidatos (por semilla y ensamble) y las tablas de diagnostico.
    """
    combos = [dict(c) for c in (COMBOS_HP if combos is None else combos)]
    cortes = _cortes(cortes)
    semillas = [int(seed)] if semillas is None else [int(s) for s in semillas]
    quiere_redes = redes is not None
    redes_final = isinstance(redes, str)
    if redes_final and redes != "final":
        raise ValueError(f"redes: valor desconocido {redes!r}")
    cortes_redes = (cortes[-1],) if redes_final else cortes
    ventanas_redes: set[str] = set()
    semillas_redes: set[int] = set()
    conocidas = {v.nombre for v in list(ventanas) + [ventana_test]}
    if quiere_redes:
        if redes_final:
            # Flujo `fija` (design 7): todas las ventanas y semillas, solo el
            # corte final. Una red por ventana, combo y semilla.
            ventanas_redes = set(conocidas)
            semillas_redes = set(semillas)
        else:
            ventanas_redes = {str(v) for v in (redes.get("ventanas") or [])}
            semillas_redes = {int(s) for s in (redes.get("semillas") or [])}
            for nombre in sorted(ventanas_redes - conocidas):
                raise ValueError(f"redes_busqueda: ventana desconocida: {nombre!r}")
    redes_guardadas: dict[str, bytes] = {}
    cal_doc = _cal_doc(config)
    cal_epoca = cal_doc is not None and cal_doc["modo"] == "epoca"
    bloques_pred: list | None = (
        [] if (cal_doc is not None and cal_doc["modo"] == "final") else None
    )
    extra_bloques = (
        {} if bloques_pred is None else {"bloques_salida": bloques_pred}
    )
    h = int(config["h"])
    cals_cand: dict[tuple[str, int], list[dict]] = {}

    def guardar_redes(ventana, nombre_combo: str, semilla: int, ajuste: dict) -> None:
        """Serializa en el acto las redes de los cortes y las quita del ajuste."""
        for corte in cortes_redes:
            evaluacion = ajuste["cortes"][int(corte)]
            red = evaluacion.pop("red", None)
            dinamica = evaluacion.pop("dinamica", None)
            if red is None or dinamica is None:
                continue
            meta = {
                "ventana": ventana.nombre,
                "semilla": int(semilla),
                "corte": int(corte),
                "combo": nombre_combo,
                "aumentado": bool(config.get("aumentado", False)),
                "decoder": str(config.get("decoder", "mlp")),
                "d": int(config.get("d", D_HP)),
                "h": int(config["h"]),
                "m": int(config["m"]),
            }
            cal_corte = evaluacion.get("calibracion")
            if cal_corte:
                meta["a"] = list(cal_corte["a"])
                meta["b"] = list(cal_corte["b"])
                if "c" in cal_corte:
                    meta["c"] = list(cal_corte["c"])
                if "epoca" in cal_corte:
                    meta["epoca"] = int(cal_corte["epoca"])
            nombre = nombre_red_busqueda(
                ventana.nombre, nombre_combo, semilla, corte
            )
            redes_guardadas[nombre] = serializar_red(red, dinamica, None, meta)

    bloques_cand: dict[tuple[str, str, int], dict] = {}
    recon_cand: dict[tuple[str, str, int], dict] = {}

    def acumular_bloques(ventana, nombre_combo: str, por_corte: dict) -> None:
        """Guarda las predicciones de bloques por semilla y ensamble (design 5)."""
        for corte in cortes:
            datos = [por_corte.get((int(corte), int(s))) for s in semillas]
            if not datos or any(d is None for d in datos):
                continue
            bloques_cand[(ventana.nombre, nombre_combo, int(corte))] = {
                "pos": np.asarray(datos[0]["pos"], dtype=int),
                "por_semilla": {
                    int(s): np.asarray(d["pred"], dtype=float)
                    for s, d in zip(semillas, datos)
                },
                "ensamble": _ensamble([d["pred"] for d in datos]),
            }

    def acumular_reconstruccion(ventana, nombre_combo: str, por_corte: dict) -> None:
        """Guarda la reconstruccion por semilla y ensamble (design 7)."""
        for corte in cortes:
            datos = [por_corte.get((int(corte), int(s))) for s in semillas]
            if not datos or any(d is None for d in datos):
                continue
            recon_cand[(ventana.nombre, nombre_combo, int(corte))] = {
                "por_semilla": {
                    int(s): np.asarray(d, dtype=float)
                    for s, d in zip(semillas, datos)
                },
                "ensamble": _ensamble(datos),
            }

    n_cortes = len(cortes)
    total = len(combos) * n_cortes
    valores: list[list[float]] = [[] for _ in range(total)]
    conteos = [[0, 0, 0, 0] for _ in range(total)]  # tp, fp, fn, tn
    valores_sem = {s: [[] for _ in range(total)] for s in semillas}
    conteos_sem = {s: [[0, 0, 0, 0] for _ in range(total)] for s in semillas}
    candidatos: dict = {}
    pre: dict = {}
    pre_semillas: dict = {}
    curvas: list[dict] = []
    linealidad: list[dict] = []
    error: list[dict] = []
    modos: list[dict] = []
    hp_corte: list[dict] = []
    redes_esperadas = (
        len(ventanas_redes)
        * len(semillas_redes)
        * len(combos)
        * len(cortes_redes)
        if quiere_redes
        else None
    )

    def indice(ci: int, corte: int) -> int:
        return ci * n_cortes + cortes.index(int(corte))

    for ventana in ventanas:
        _anotar_bloques(cal_doc, ventana, h)
        preds: list = [None] * total
        preds_sem = {s: [None] * total for s in semillas}
        for ci, combo in enumerate(combos):
            nombre_combo = combo_id(combo)
            por_semilla: dict[tuple[int, int], dict] = {}
            bloques_combo: dict[tuple[int, int], dict] = {}
            recon_combo: dict[tuple[int, int], np.ndarray] = {}
            for s in semillas:
                guardar = (
                    quiere_redes
                    and ventana.nombre in ventanas_redes
                    and int(s) in semillas_redes
                )
                ajuste = ajustar_hp(
                    ventana,
                    config,
                    combo,
                    seed=s,
                    cortes=cortes,
                    tramo="valid",
                    con_redes=guardar,
                    **extra_bloques,
                )
                curvas.append(_fila_curva(ventana, s, combo, ajuste))
                modos += ajuste["modos_inicio"]
                for corte in cortes:
                    evaluacion = ajuste["cortes"][corte]
                    linealidad += evaluacion["linealidad"]
                    error += evaluacion["error"]
                    modos += evaluacion["modos"]
                    hp_corte += evaluacion.get("hp_corte") or []
                    if sin_eleccion and evaluacion.get("bloques") is not None:
                        bloques_combo[(int(corte), int(s))] = evaluacion["bloques"]
                    if sin_eleccion and evaluacion.get("reconstruccion") is not None:
                        recon_combo[(int(corte), int(s))] = evaluacion["reconstruccion"]
                    _anotar_calibracion(
                        cal_doc,
                        ventana.nombre,
                        s,
                        nombre_combo,
                        corte,
                        evaluacion.get("calibracion"),
                    )
                    if cal_epoca and evaluacion.get("calibracion"):
                        cals_cand.setdefault((nombre_combo, int(corte)), []).append(
                            evaluacion["calibracion"]
                        )
                    predicciones = evaluacion["predicciones"]
                    aprendida = predicciones["aprendida"].get("valid")
                    dato = {
                        "aprendida": aprendida,
                        "ridge": predicciones["ridge"].get("valid"),
                    }
                    sin = predicciones.get("sin_calibrar", {}).get("valid")
                    if sin is not None:
                        dato["sin_calibrar"] = sin
                    por_semilla[(int(corte), int(s))] = dato
                    preds_sem[s][indice(ci, corte)] = aprendida
                    if (ventana.nombre, s) not in pre_semillas:
                        valores_pre = predicciones["pre"].get("valid")
                        pre_semillas[(ventana.nombre, s)] = valores_pre
                        if ventana.nombre not in pre:
                            pre[ventana.nombre] = valores_pre
                if guardar:
                    guardar_redes(ventana, nombre_combo, s, ajuste)
            if sin_eleccion:
                acumular_bloques(ventana, nombre_combo, bloques_combo)
                acumular_reconstruccion(ventana, nombre_combo, recon_combo)
            for corte in cortes:
                i = indice(ci, corte)
                dato_sem = {
                    s: por_semilla[(int(corte), s)] for s in semillas
                }
                ens_aprendida = _ensamble(
                    [dato_sem[s]["aprendida"] for s in semillas]
                )
                candidato = {
                    "aprendida": ens_aprendida,
                    "ridge": _ensamble([dato_sem[s]["ridge"] for s in semillas]),
                    "por_semilla": dato_sem,
                }
                ens_sin = _ensamble(
                    [dato_sem[s].get("sin_calibrar") for s in semillas]
                )
                if ens_sin is not None:
                    candidato["sin_calibrar"] = ens_sin
                candidatos[(ventana.nombre, nombre_combo, corte)] = candidato
                preds[i] = ens_aprendida
        filas = dmd.common_rows(preds)
        if filas.size and filas.any():
            for i, pred in enumerate(preds):
                if pred is None:
                    continue
                valor = _media_rmse_pond(ventana, pred, "valid", filas=filas)
                if valor is not None:
                    valores[i].append(valor)
                tp, fp, fn, tn, _dias = dmdc._icap_counts(
                    ventana, pred, "valid", filas=filas
                )
                conteos[i][0] += tp
                conteos[i][1] += fp
                conteos[i][2] += fn
                conteos[i][3] += tn
        for s in semillas:
            filas_s = dmd.common_rows(preds_sem[s])
            if not filas_s.size or not filas_s.any():
                continue
            for i, pred in enumerate(preds_sem[s]):
                if pred is None:
                    continue
                valor = _media_rmse_pond(ventana, pred, "valid", filas=filas_s)
                if valor is not None:
                    valores_sem[s][i].append(valor)
                tp, fp, fn, tn, _dias = dmdc._icap_counts(
                    ventana, pred, "valid", filas=filas_s
                )
                conteos_sem[s][i][0] += tp
                conteos_sem[s][i][1] += fp
                conteos_sem[s][i][2] += fn
                conteos_sem[s][i][3] += tn

    test_metricas: dict[int, dict] = {}
    _anotar_bloques(cal_doc, ventana_test, h)
    for ci, combo in enumerate(combos):
        nombre_combo = combo_id(combo)
        por_semilla: dict[tuple[int, int], dict] = {}
        bloques_combo: dict[tuple[int, int], dict] = {}
        recon_combo: dict[tuple[int, int], np.ndarray] = {}
        for s in semillas:
            guardar = (
                quiere_redes
                and ventana_test.nombre in ventanas_redes
                and int(s) in semillas_redes
            )
            ajuste = ajustar_hp(
                ventana_test,
                config,
                combo,
                seed=s,
                cortes=cortes,
                tramo="test",
                con_redes=guardar,
                **extra_bloques,
            )
            curvas.append(_fila_curva(ventana_test, s, combo, ajuste))
            modos += ajuste["modos_inicio"]
            for corte in cortes:
                evaluacion = ajuste["cortes"][corte]
                linealidad += evaluacion["linealidad"]
                error += evaluacion["error"]
                modos += evaluacion["modos"]
                hp_corte += evaluacion.get("hp_corte") or []
                if sin_eleccion and evaluacion.get("bloques") is not None:
                    bloques_combo[(int(corte), int(s))] = evaluacion["bloques"]
                if sin_eleccion and evaluacion.get("reconstruccion") is not None:
                    recon_combo[(int(corte), int(s))] = evaluacion["reconstruccion"]
                _anotar_calibracion(
                    cal_doc,
                    ventana_test.nombre,
                    s,
                    nombre_combo,
                    corte,
                    evaluacion.get("calibracion"),
                )
                predicciones = evaluacion["predicciones"]
                dato = {
                    "aprendida": predicciones["aprendida"].get("test"),
                    "ridge": predicciones["ridge"].get("test"),
                }
                sin = predicciones.get("sin_calibrar", {}).get("test")
                if sin is not None:
                    dato["sin_calibrar"] = sin
                por_semilla[(int(corte), int(s))] = dato
                if (ventana_test.nombre, s) not in pre_semillas:
                    valores_pre = predicciones["pre"].get("test")
                    pre_semillas[(ventana_test.nombre, s)] = valores_pre
                    if ventana_test.nombre not in pre:
                        pre[ventana_test.nombre] = valores_pre
            if guardar:
                guardar_redes(ventana_test, nombre_combo, s, ajuste)
        if sin_eleccion:
            acumular_bloques(ventana_test, nombre_combo, bloques_combo)
            acumular_reconstruccion(ventana_test, nombre_combo, recon_combo)
        for corte in cortes:
            i = indice(ci, corte)
            dato_sem = {s: por_semilla[(int(corte), s)] for s in semillas}
            ens_aprendida = _ensamble(
                [dato_sem[s]["aprendida"] for s in semillas]
            )
            candidato = {
                "aprendida": ens_aprendida,
                "ridge": _ensamble([dato_sem[s]["ridge"] for s in semillas]),
                "por_semilla": dato_sem,
            }
            ens_sin = _ensamble(
                [dato_sem[s].get("sin_calibrar") for s in semillas]
            )
            if ens_sin is not None:
                candidato["sin_calibrar"] = ens_sin
            candidatos[(ventana_test.nombre, nombre_combo, corte)] = candidato
            if ens_aprendida is None:
                test_metricas[i] = {"rmse_pond": None, "f1": None}
            else:
                test_metricas[i] = dmdc._tramo_metrics(
                    ventana_test, ens_aprendida, "test"
                )

    rows: list[dict] = []
    for ci, combo in enumerate(combos):
        for corte in cortes:
            i = indice(ci, corte)
            tp, fp, fn, tn = conteos[i]
            vals = valores[i]
            datos_test = test_metricas.get(i, {})
            por_semilla = []
            for s in semillas:
                tp_s, fp_s, fn_s, tn_s = conteos_sem[s][i]
                vals_s = valores_sem[s][i]
                por_semilla.append(
                    {
                        "semilla": int(s),
                        "puntaje": float(np.mean(vals_s)) if vals_s else None,
                        "f1": dmdc._f1_from_counts(tp_s, fp_s, fn_s),
                        "tp": tp_s,
                        "fp": fp_s,
                        "fn": fn_s,
                        "dias": tp_s + fp_s + fn_s + tn_s,
                    }
                )
            fila_row = {
                "combo": dict(combo),
                "w_lin_factor": float(combo["w_lin_factor"]),
                "param_r": str(combo["param_r"]),
                "corte": int(corte),
                "puntaje": float(np.mean(vals)) if vals else None,
                "celdas": len(vals),
                "f1": dmdc._f1_from_counts(tp, fp, fn),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "dias": tp + fp + fn + tn,
                "test_rmse_pond": datos_test.get("rmse_pond"),
                "test_f1": datos_test.get("f1"),
                "semillas": [int(s) for s in semillas],
                "por_semilla": por_semilla,
                "en_tolerancia": False,
                "elegida": False,
            }
            if cal_epoca:
                resumen = _resumen_cal(cals_cand.get((combo_id(combo), int(corte)), []))
                if resumen is not None:
                    fila_row.update(resumen)
            rows.append(fila_row)
    if sin_eleccion:
        # Flujo `fija` (design 3): sin eleccion; la convencion de archivos es
        # el primer combo y el ultimo corte.
        elegida = {
            "w_lin_factor": float(combos[0]["w_lin_factor"]),
            "param_r": str(combos[0]["param_r"]),
            "corte": int(cortes[-1]),
        }
    else:
        elegido_i = dmdc.choose_elegida(rows, tolerancia)
        rows[elegido_i]["elegida"] = True
        elegida = {
            "w_lin_factor": rows[elegido_i]["w_lin_factor"],
            "param_r": rows[elegido_i]["param_r"],
            "corte": rows[elegido_i]["corte"],
        }
    predicciones_elegida: dict[str, dict] = {"aprendida": {}, "ridge": {}, "pre": {}}
    for ventana in list(ventanas) + [ventana_test]:
        dato = candidatos.get((ventana.nombre, combo_id(elegida), elegida["corte"]))
        if dato is not None:
            for variante in ("aprendida", "ridge"):
                if dato.get(variante) is not None:
                    predicciones_elegida[variante][ventana.nombre] = dato[variante]
        if pre.get(ventana.nombre) is not None:
            predicciones_elegida["pre"][ventana.nombre] = pre[ventana.nombre]
    return {
        "elegida": elegida,
        "rows": rows,
        "predicciones": predicciones_elegida,
        "candidatos": candidatos,
        "pre": pre,
        "pre_semillas": pre_semillas,
        "semillas": [int(s) for s in semillas],
        "curvas": curvas,
        "linealidad": linealidad,
        "error": error,
        "modos": modos,
        "hp_corte": (
            hp_corte
            if (
                str(config.get("dinamica", "modal")) == "ridge_epoca"
                or sin_eleccion
            )
            else None
        ),
        "redes": redes_guardadas if quiere_redes else None,
        "redes_esperadas": redes_esperadas,
        "sin_eleccion": bool(sin_eleccion),
        "bloques_pred": bloques_cand if sin_eleccion else None,
        "reconstruccion": recon_cand if sin_eleccion else None,
        "calibracion": cal_doc,
        "bloques_predicciones": (
            None if bloques_pred is None else _concat_bloques(bloques_pred)
        ),
    }


# --- Reajuste con la elegida (design 8) ----------------------------------------
def repass_hp(
    ventanas: list,
    ventana_test,
    config: dict,
    elegida: dict,
    seed: int = 0,
    semillas: int = 3,
    cortes=None,
) -> dict:
    """Reajuste (design 8): la elegida en las 36 valid y el test con 3 semillas.

    Las valid entrenan hasta `elegida["corte"]` (`E`) y el test hasta 60 con los
    4 cortes; el ensamble es la media de las semillas en `E`. Sin reutilizar la
    busqueda. Guarda una red por (ventana, semilla, corte): valid solo en `E` y
    test en los 4 cortes (120 archivos), con `<ventana>_s<semilla>_c<corte>.pt`.
    Devuelve `arrays[variante][(ventana, tramo)]`, `redes` por nombre de archivo,
    las predicciones del test por corte y por semilla, y las tablas de
    diagnostico.
    """
    combo = {
        "w_lin_factor": int(elegida["w_lin_factor"]),
        "param_r": str(elegida["param_r"]),
    }
    E = int(elegida["corte"])
    cortes = _cortes(cortes)
    if E not in cortes:
        cortes = tuple(sorted(set(cortes) | {E}))
    arrays: dict[str, dict[tuple[str, str], np.ndarray]] = {
        variante: {} for variante in ("aprendida", "ridge", "pre")
    }
    redes: dict[str, bytes] = {}
    test_cortes: dict[int, dict] = {}
    test_por_semilla: dict[tuple[int, int], np.ndarray] = {}
    curvas: list[dict] = []
    linealidad: list[dict] = []
    error: list[dict] = []
    modos: list[dict] = []
    cal_doc = _cal_doc(config)
    bloques_pred: list | None = (
        [] if (cal_doc is not None and cal_doc["modo"] == "final") else None
    )
    extra_bloques = (
        {} if bloques_pred is None else {"bloques_salida": bloques_pred}
    )
    h = int(config["h"])

    for ventana in list(ventanas) + [ventana_test]:
        _anotar_bloques(cal_doc, ventana, h)
        tramo = "test" if "test" in ventana.tramos else "valid"
        pedidos = tuple(cortes) if tramo == "test" else (E,)
        resultados: list[dict] = []
        for k in range(int(semillas)):
            semilla = int(seed) + k
            ajuste = ajustar_hp(
                ventana,
                config,
                combo,
                seed=semilla,
                cortes=pedidos,
                tramo=tramo,
                con_redes=True,
                **extra_bloques,
            )
            curvas.append(_fila_curva(ventana, semilla, combo, ajuste))
            modos += ajuste["modos_inicio"]
            for corte in pedidos:
                evaluacion = ajuste["cortes"][corte]
                linealidad += evaluacion["linealidad"]
                error += evaluacion["error"]
                modos += evaluacion["modos"]
                _anotar_calibracion(
                    cal_doc,
                    ventana.nombre,
                    semilla,
                    combo_id(combo),
                    corte,
                    evaluacion.get("calibracion"),
                )
                red = evaluacion.get("red")
                dinamica = evaluacion.get("dinamica")
                if red is None or dinamica is None:
                    continue
                meta = {
                    "ventana": ventana.nombre,
                    "semilla": semilla,
                    "corte": int(corte),
                    "combo": combo_id(combo),
                    "aumentado": bool(config.get("aumentado", False)),
                    "decoder": str(config.get("decoder", "mlp")),
                    "d": int(config.get("d", D_HP)),
                    "h": int(config["h"]),
                    "m": int(config["m"]),
                }
                cal_corte = evaluacion.get("calibracion")
                if cal_corte:
                    meta["a"] = list(cal_corte["a"])
                    meta["b"] = list(cal_corte["b"])
                    if "c" in cal_corte:
                        meta["c"] = list(cal_corte["c"])
                    if "epoca" in cal_corte:
                        meta["epoca"] = int(cal_corte["epoca"])
                redes[nombre_red(ventana.nombre, semilla, corte)] = serializar_red(
                    red, dinamica, None, meta
                )
            resultados.append(ajuste)
        for variante in ("aprendida", "ridge", "pre"):
            for nombre_tramo in ("train", tramo):
                valores = [
                    r["cortes"][E]["predicciones"][variante].get(nombre_tramo)
                    for r in resultados
                ]
                valores = [
                    np.asarray(valor, dtype=float)
                    for valor in valores
                    if valor is not None and len(valor)
                ]
                if valores:
                    arrays[variante][(ventana.nombre, nombre_tramo)] = np.mean(
                        valores, axis=0
                    )
        if tramo != "test":
            continue
        for corte in cortes:
            por_variante: dict[str, np.ndarray] = {}
            for variante in ("aprendida", "ridge", "sin_calibrar"):
                valores = [
                    r["cortes"][corte]["predicciones"]
                    .get(variante, {})
                    .get("test")
                    for r in resultados
                ]
                valores = [
                    np.asarray(valor, dtype=float)
                    for valor in valores
                    if valor is not None and len(valor)
                ]
                if valores:
                    por_variante[variante] = np.mean(valores, axis=0)
            test_cortes[int(corte)] = por_variante
        for r in resultados:
            pred = r["cortes"][E]["predicciones"]["aprendida"].get("test")
            if pred is not None:
                test_por_semilla[(int(r["semilla"]), E)] = pred

    return {
        "arrays": arrays,
        "redes": redes,
        "test_cortes": test_cortes,
        "test_por_semilla": test_por_semilla,
        "curvas": curvas,
        "linealidad": linealidad,
        "error": error,
        "modos": modos,
        "calibracion": cal_doc,
        "bloques_predicciones": (
            None if bloques_pred is None else _concat_bloques(bloques_pred)
        ),
    }


# --- Redes guardadas (design 9) -------------------------------------------------
def nombre_red(ventana: str, semilla: int, corte: int) -> str:
    """Nombre del archivo de red: `<ventana>_s<semilla>_c<corte>.pt`."""
    return f"{ventana}_s{int(semilla)}_c{int(corte)}.pt"


def nombre_red_busqueda(ventana: str, combo: str, semilla: int, corte: int) -> str:
    """Nombre del archivo de red de la busqueda: `<ventana>_<combo>_s<semilla>_c<corte>.pt`."""
    return f"{ventana}_{combo}_s{int(semilla)}_c{int(corte)}.pt"


def serializar_red(red, dinamica, V=None, meta: dict | None = None) -> bytes:
    """Bytes de `torch.save` con la red, la dinamica, `V` y `meta` (design 9)."""
    import io

    import torch

    if V is None:
        V = getattr(red, "V", None)
    if V is not None:
        V = torch.as_tensor(np.asarray(V, dtype=float), dtype=torch.float32)
    meta = dict(meta or {})
    meta["capas"] = list(getattr(red, "capas", [512, 256]))
    meta["dropout"] = float(getattr(red, "dropout", 0.0))
    if isinstance(dinamica, DinamicaRidge):
        doc_dinamica = {
            "tipo": "ridge_epoca",
            "d": int(dinamica.d),
            "con_aumentado": bool(dinamica.con_aumentado),
            "A": dinamica.A.detach().cpu(),
            "B": None if dinamica.B is None else dinamica.B.detach().cpu(),
        }
    else:
        doc_dinamica = {
            "tipo": "modal",
            "d": int(dinamica.d),
            "n2": int(dinamica.n2),
            "n1": int(dinamica.n1),
            "param_r": str(dinamica.param_r),
            "con_aumentado": bool(dinamica.con_aumentado),
            "p": None if dinamica.p is None else dinamica.p.detach().cpu(),
            "s": None if dinamica.s is None else dinamica.s.detach().cpu(),
            "theta": dinamica.theta.detach().cpu(),
            "B": dinamica.B.detach().cpu(),
            "P": dinamica.P.detach().cpu().double(),
        }
    doc = {
        "net": {nombre: valor.detach().cpu() for nombre, valor in red.state_dict().items()},
        "dinamica": doc_dinamica,
        "V": V,
        "meta": meta,
    }
    buffer = io.BytesIO()
    torch.save(doc, buffer)
    return buffer.getvalue()


def _dinamica_desde_doc(doc: dict):
    """Arma `DinamicaRidge` o `DinamicaHP` segun `tipo` del archivo (design 7)."""
    import torch

    if doc.get("tipo") == "ridge_epoca":
        a = doc["A"]
        b = doc.get("B")
        a_np = a.detach().cpu().numpy() if torch.is_tensor(a) else a
        b_np = None
        if b is not None:
            b_np = b.detach().cpu().numpy() if torch.is_tensor(b) else b
        return DinamicaRidge(
            int(doc["d"]),
            A_init=a_np,
            B_init=b_np,
            con_aumentado=bool(doc.get("con_aumentado", False)),
        )
    dinamica = DinamicaHP(
        int(doc["d"]),
        n2=int(doc["n2"]),
        n1=int(doc["n1"]),
        param_r=doc["param_r"],
        con_aumentado=bool(doc["con_aumentado"]),
        P_init=doc["P"],
        B_init=doc["B"],
    )
    with torch.no_grad():
        if dinamica.p is not None:
            dinamica.p.copy_(doc["p"])
        if dinamica.s is not None:
            dinamica.s.copy_(doc["s"])
        dinamica.theta.copy_(doc["theta"])
        dinamica.B.copy_(doc["B"])
        if dinamica.con_aumentado:
            dinamica.P.copy_(doc["P"].double())
        else:
            dinamica.P = doc["P"].double()
    return dinamica


def cargar_red(datos) -> dict:
    """Red y dinamica armadas desde los bytes de `serializar_red` (design 9).

    Devuelve `red`, `dinamica`, `V` (o `None`) y `meta`; `datos` puede ser los
    bytes o un archivo abierto.
    """
    import io

    import torch

    fuente = io.BytesIO(datos) if isinstance(datos, (bytes, bytearray)) else datos
    doc = torch.load(fuente, map_location="cpu", weights_only=False)
    meta = dict(doc.get("meta") or {})
    v = doc.get("V")
    v_np = None if v is None else v.cpu().numpy().astype(float)
    red = build_net_hp(
        meta.get("decoder", "mlp"),
        int(meta["h"]),
        int(meta["m"]),
        d=int(meta["d"]),
        aumentado=bool(meta.get("aumentado", False)),
        V=v_np,
        capas=meta.get("capas"),
        dropout=float(meta.get("dropout", 0.0)),
    )
    red.load_state_dict(doc["net"])
    red.eval()
    return {
        "red": red,
        "dinamica": _dinamica_desde_doc(doc["dinamica"]),
        "V": v_np,
        "meta": meta,
    }


# --- Salidas obligatorias (design 11) ------------------------------------------
# Archivos de `zona/` de una campana `koopman_hp`, relativos a la campana.
SALIDAS_ZONA: tuple[str, ...] = (
    "zona/hp_curvas.json",
    "zona/hp_linealidad.parquet",
    "zona/hp_error.parquet",
    "zona/hp_modos.parquet",
    "zona/hp_predicciones.parquet",
    "zona/configs.json",
    "zona/params.json",
)
# Salidas de `zona/` del flujo `fija` (design 9).
SALIDAS_ZONA_FIJA: tuple[str, ...] = (
    "zona/hp_curvas.json",
    "zona/hp_linealidad.parquet",
    "zona/hp_modos.parquet",
    "zona/hp_predicciones.parquet",
    "zona/hp_corte.parquet",
    "zona/hp_reconstruccion.parquet",
    "zona/bloques.json",
    "zona/configs.json",
    "zona/params.json",
)
# Predicciones obligatorias de cada carpeta de serie.
SALIDAS_SERIE: tuple[str, ...] = (
    "predictions.parquet",
    "predictions_ridge.parquet",
    "predictions_pre.parquet",
)
# Predicciones obligatorias de cada carpeta de serie en `fija` (design 9).
SALIDAS_SERIE_FIJA: tuple[str, ...] = (
    "predictions.parquet",
    "predictions_x5.parquet",
    "metrics.json",
)
# Salidas de `zona/` del flujo `fija` del AE (design 9).
SALIDAS_ZONA_FIJA_AE: tuple[str, ...] = (
    "zona/operadores.npz",
    "zona/hp_predicciones.parquet",
    "zona/hp_linealidad.parquet",
    "zona/hp_corte.parquet",
    "zona/hp_reconstruccion.parquet",
    "zona/hp_curvas.json",
    "zona/bloques.json",
    "zona/configs.json",
    "zona/params.json",
)
# Predicciones obligatorias de cada carpeta de serie en `fija` del AE (design 9).
SALIDAS_SERIE_FIJA_AE: tuple[str, ...] = (
    "predictions.parquet",
    "metrics.json",
)
# Redes del reajuste: 37 ventanas x 3 semillas en el corte elegido y el test en
# los otros 3 cortes (design 9).
REDES_ESPERADAS = 120
# Redes de `fija`: 37 ventanas x 3 semillas x 2 combos (design 7).
REDES_FIJA = 222
# Redes de `fija` del AE: 37 ventanas x 3 semillas (design 6).
REDES_FIJA_AE = 111
FASES_SALIDAS: tuple[str, ...] = ("busqueda", "reajuste", "fija")


def _claves(fuente, prefijo: str = "") -> list[str]:
    """Rutas relativas a la campana de `fuente` (Store, carpeta o dict)."""
    if isinstance(fuente, dict):
        return sorted(str(clave) for clave in fuente)
    if hasattr(fuente, "list"):
        claves = fuente.list(prefijo)
        return [clave[len(prefijo):] if str(clave).startswith(prefijo) else clave for clave in claves]
    raiz = Path(fuente)
    if not raiz.is_dir():
        return []
    return sorted(
        path.relative_to(raiz).as_posix() for path in raiz.rglob("*") if path.is_file()
    )


def _bytes(fuente, ruta: str, prefijo: str = "") -> bytes | None:
    """Contenido de `ruta` (o su tamano si `fuente` es un dict de tamanos)."""
    if isinstance(fuente, dict):
        return fuente.get(ruta)
    if hasattr(fuente, "get"):
        return fuente.get(f"{prefijo}{ruta}")
    path = Path(fuente) / ruta
    return path.read_bytes() if path.is_file() else None


def _json_vacio(ruta: str, datos: bytes) -> bool:
    """`{}` o, en `hp_curvas.json`, sin curvas (design 11)."""
    try:
        doc = json.loads(datos.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not doc:
        return True
    if ruta.endswith("hp_curvas.json"):
        curvas = doc.get("curvas") if isinstance(doc, dict) else None
        return not curvas
    return False


def _parquet_vacio(datos: bytes) -> bool:
    """Un parquet de 0 filas cuenta como vacio (design 11)."""
    import io

    import pandas as pd

    try:
        return len(pd.read_parquet(io.BytesIO(datos))) == 0
    except Exception:  # noqa: BLE001 - ilegible no es "vacio"
        return False


def _requeridos(
    fase: str,
    dinamica: str = "modal",
    ridge_epoca: bool = False,
    calibracion: bool = False,
    w_lin_base: bool = False,
    modelo: str = "koopman_hp",
) -> list[str]:
    """Salidas obligatorias de una fase, relativas a la campana (design 11)."""
    from .config import ALL_SERIES

    if fase == "fija":
        if modelo == "ae_dmd":
            requeridos = list(SALIDAS_ZONA_FIJA_AE)
            for slug in ALL_SERIES:
                requeridos += [
                    f"{slug}/{nombre}" for nombre in SALIDAS_SERIE_FIJA_AE
                ]
            return requeridos
        requeridos = list(SALIDAS_ZONA_FIJA)
        if w_lin_base:
            requeridos.append("zona/w_lin_base.json")
        for slug in ALL_SERIES:
            requeridos += [f"{slug}/{nombre}" for nombre in SALIDAS_SERIE_FIJA]
        return requeridos
    requeridos = list(SALIDAS_ZONA)
    if ridge_epoca:
        dinamica = "ridge_epoca"
    if dinamica == "ridge_epoca":
        requeridos.append("zona/hp_corte.parquet")
    if calibracion:
        requeridos.append("zona/calibracion.json")
    for slug in ALL_SERIES:
        requeridos += [f"{slug}/{nombre}" for nombre in SALIDAS_SERIE]
    return requeridos


def verificar_salidas(
    fuente,
    fase: str,
    prefijo: str = "",
    redes_esperadas=None,
    dinamica: str = "modal",
    ridge_epoca: bool = False,
    calibracion: bool = False,
    w_lin_base: bool = False,
    modelo: str = "koopman_hp",
) -> dict:
    """Salidas obligatorias de `fase` que faltan o estan vacias (design 11).

    `fuente` es un `Store`, una carpeta o un dict `{ruta: bytes}` con rutas
    relativas a la campana; en un `Store`, `prefijo` antepone
    `training/<campana>/`. Un parquet vacio es el de 0 filas; un JSON vacio es
    `{}` o, en `hp_curvas.json`, sin curvas. En el reajuste, `redes/` debe traer
    `REDES_ESPERADAS` archivos `.pt` (o los que diga `redes_esperadas`, para las
    salidas reducidas de la prueba). En la busqueda, `redes/` solo se exige si
    se pasa `redes_esperadas`. Con `fija` exige las salidas del flujo `fija`
    (`SALIDAS_ZONA_FIJA`, `SALIDAS_SERIE_FIJA`), `REDES_FIJA` redes y, con
    `w_lin_base`, `zona/w_lin_base.json`; con `modelo = "ae_dmd"` usa las
    salidas del AE (`SALIDAS_ZONA_FIJA_AE`, `SALIDAS_SERIE_FIJA_AE`) y
    `REDES_FIJA_AE` redes. Con `dinamica = "ridge_epoca"` exige ademas
    `zona/hp_corte.parquet`. Con `calibracion` exige `zona/calibracion.json`.
    Devuelve `{faltan: [...], vacios: [...]}`.
    """
    if fase not in FASES_SALIDAS:
        raise ValueError(f"fase desconocida: {fase!r}")
    if ridge_epoca:
        dinamica = "ridge_epoca"
    claves = set(_claves(fuente, prefijo))
    requeridos = _requeridos(
        fase,
        dinamica,
        calibracion=calibracion,
        w_lin_base=w_lin_base,
        modelo=modelo,
    )
    faltan = [ruta for ruta in requeridos if ruta not in claves]
    vacios: list[str] = []
    for ruta in requeridos:
        if ruta in faltan:
            continue
        datos = _bytes(fuente, ruta, prefijo)
        if datos is None:
            continue
        if not datos:
            vacios.append(ruta)
        elif ruta.endswith(".json") and _json_vacio(ruta, datos):
            vacios.append(ruta)
        elif ruta.endswith(".parquet") and _parquet_vacio(datos):
            vacios.append(ruta)
    if fase in ("reajuste", "fija") or redes_esperadas is not None:
        redes = [
            clave
            for clave in claves
            if str(clave).startswith("zona/redes/") and str(clave).endswith(".pt")
        ]
        if redes_esperadas is not None:
            esperadas = int(redes_esperadas)
        elif fase == "fija":
            esperadas = REDES_FIJA_AE if modelo == "ae_dmd" else REDES_FIJA
        else:
            esperadas = REDES_ESPERADAS
        if len(redes) != esperadas:
            faltan.append(
                f"zona/redes/ ({esperadas} archivos .pt; hay {len(redes)})"
            )
    return {"faltan": faltan, "vacios": vacios}


# --- Modelo `zona` (design 10) --------------------------------------------------
def _config_hp(params: dict, d: int | None = None) -> dict:
    """Config interna del modelo desde `params` validados (design 1 y 10)."""
    return {
        "h": int(params["h"]),
        "m": int(params["m"]),
        "d": int(params.get("d", D_HP) if d is None else d),
        "decoder": str(params.get("decoder", "mlp")),
        "aumentado": bool(params.get("aumentado", False)),
        "w_lin_base": float(params.get("w_lin_base", 1.0)),
        "ponderar": bool(params.get("ponderar", True)),
        "l_lin": str(params.get("l_lin", "z2")),
        "dinamica": str(params.get("dinamica", "modal")),
        "fase": params.get("fase"),
        "seed": int(params.get("seed", 0)),
        "capas": list(params.get("capas", [512, 256])),
        "dropout": float(params.get("dropout", 0.0)),
        "weight_decay": float(params.get("weight_decay", 0.0)),
        "cortes": list(params.get("cortes", CORTES)),
        "redes_busqueda": params.get("redes_busqueda"),
        "calibracion": params.get("calibracion"),
    }


def _arreglos_ventanas(predicciones: dict, ventanas) -> dict:
    """`{(ventana, tramo): arreglo}` desde las predicciones de una variante."""
    arrays: dict[tuple[str, str], np.ndarray] = {}
    for ventana in ventanas:
        valores = predicciones.get(ventana.nombre)
        if valores is None:
            continue
        tramo = "test" if "test" in ventana.tramos else "valid"
        if tramo in ventana.tramos:
            arrays[(ventana.nombre, tramo)] = np.asarray(valores, dtype=float)
    return arrays


def _por_serie(arrays: dict, ventanas, slugs) -> dict[str, dict]:
    """Predicciones por serie y `(ventana, tramo)` desde los arreglos del modelo."""
    import pandas as pd

    out: dict[str, dict[tuple[str, str], pd.Series]] = {slug: {} for slug in slugs}
    for ventana in ventanas:
        for tramo, (ini, fin) in ventana.tramos.items():
            if tramo == "ref":
                continue
            valores = arrays.get((ventana.nombre, tramo))
            if valores is None:
                continue
            index = ventana.index[ini : fin + 1]
            for i, slug in enumerate(slugs):
                out[slug][(ventana.nombre, tramo)] = pd.Series(
                    np.asarray(valores, dtype=float)[:, i], index=index, name="y_pred"
                )
    return out


def _filas_hp_predicciones(
    ventana,
    tramo: str,
    semilla,
    combo,
    corte,
    variante: str,
    valores,
    slugs,
    stamps=None,
):
    """Filas por hora de `hp_predicciones` con una columna por serie (design 10)."""
    import pandas as pd

    if stamps is None:
        ini, fin = ventana.tramos[tramo]
        stamps = ventana.index[ini : fin + 1]
    doc = pd.DataFrame({"timestamp": stamps})
    valores = np.asarray(valores, dtype=float)
    for i, slug in enumerate(slugs):
        doc[slug] = valores[:, i]
    for nombre, valor in (
        ("ventana", ventana.nombre),
        ("tramo", tramo),
        ("semilla", semilla),
        ("combo", combo),
        ("corte", corte),
        ("variante", variante),
    ):
        doc.insert(0, nombre, valor)
    return doc


def _concatenar(filas: list):
    """Concatena filas de `hp_predicciones`; vacio si no hay ninguna."""
    import pandas as pd

    return pd.concat(filas, ignore_index=True) if filas else pd.DataFrame()


def _archivos_hp(predicciones, diagnostico: dict) -> dict:
    """Archivos de `zona/` de la busqueda o del reajuste (design 10)."""
    import pandas as pd

    archivos = {
        "hp_curvas": {"curvas": diagnostico["curvas"]},
        "hp_linealidad": pd.DataFrame(diagnostico["linealidad"]),
        "hp_error": pd.DataFrame(diagnostico["error"]),
        "hp_modos": pd.DataFrame(diagnostico["modos"]),
        "hp_predicciones": predicciones,
    }
    if diagnostico.get("redes") is not None:
        archivos.update(
            {f"redes/{nombre}": datos for nombre, datos in diagnostico["redes"].items()}
        )
    if diagnostico.get("hp_corte") is not None:
        archivos["hp_corte"] = pd.DataFrame(diagnostico["hp_corte"])
    return archivos


def _filas_busqueda(resultado: dict, ventanas_pred, slugs):
    """Filas de `hp_predicciones` de la busqueda: semillas, ensamble y `@pre`.

    Cada candidato trae una fila por semilla (`semilla` = s) y la del ensamble
    (`semilla` = -1) para `aprendida` y `ridge`; `@pre` se guarda una vez por
    ventana y semilla (design 5).
    """
    filas = []
    pre_semillas = resultado.get("pre_semillas") or {}
    semillas = [int(s) for s in (resultado.get("semillas") or [])]
    for ventana in ventanas_pred:
        tramo = "test" if "test" in ventana.tramos else "valid"
        for (nombre, combo, corte), dato in resultado["candidatos"].items():
            if nombre != ventana.nombre:
                continue
            por_semilla = dato.get("por_semilla") or {}
            for s in sorted(int(clave) for clave in por_semilla):
                for variante in ("aprendida", "ridge", "sin_calibrar"):
                    valores = por_semilla.get(s, {}).get(variante)
                    if valores is None:
                        valores = por_semilla.get(str(s), {}).get(variante)
                    if valores is not None:
                        filas.append(
                            _filas_hp_predicciones(
                                ventana, tramo, s, combo, int(corte),
                                variante, valores, slugs,
                            )
                        )
            for variante in ("aprendida", "ridge", "sin_calibrar"):
                valores = dato.get(variante)
                if valores is not None:
                    filas.append(
                        _filas_hp_predicciones(
                            ventana, tramo, -1, combo, int(corte),
                            variante, valores, slugs,
                        )
                    )
        for s in semillas:
            valores_pre = pre_semillas.get((ventana.nombre, s))
            if valores_pre is not None:
                filas.append(
                    _filas_hp_predicciones(
                        ventana, tramo, s, None, None, "pre", valores_pre, slugs
                    )
                )
    return _concatenar(filas)


def _filas_reajuste(resultado: dict, ventana_test, elegida: dict, slugs):
    """Filas de `hp_predicciones` del reajuste: el test en los 4 cortes (design 8)."""
    combo = combo_id(
        {
            "w_lin_factor": int(elegida["w_lin_factor"]),
            "param_r": str(elegida["param_r"]),
        }
    )
    filas = []
    for corte in sorted(resultado["test_cortes"]):
        for variante in ("aprendida", "ridge", "sin_calibrar"):
            valores = resultado["test_cortes"][corte].get(variante)
            if valores is not None:
                filas.append(
                    _filas_hp_predicciones(
                        ventana_test, "test", None, combo, int(corte),
                        variante, valores, slugs,
                    )
                )
    return _concatenar(filas)


def _filas_fija(resultado: dict, ventanas_pred, slugs):
    """Filas de `hp_predicciones` del flujo `fija` (design 5).

    Variante `aprendida`, sin calibrar: tramos `valid` (o `test` en la ventana
    test) y `bloques`, por combo y corte, con una fila por semilla y otra del
    ensamble (`semilla` = -1).
    """
    filas = []
    bloques = resultado.get("bloques_pred") or {}
    for ventana in ventanas_pred:
        tramo = "test" if "test" in ventana.tramos else "valid"
        for (nombre, combo, corte), dato in resultado["candidatos"].items():
            if nombre != ventana.nombre:
                continue
            por_semilla = dato.get("por_semilla") or {}
            for s in sorted(int(c) for c in por_semilla):
                valores = (por_semilla.get(s) or por_semilla.get(str(s)) or {}).get(
                    "aprendida"
                )
                if valores is not None:
                    filas.append(
                        _filas_hp_predicciones(
                            ventana, tramo, s, combo, int(corte), "aprendida",
                            valores, slugs,
                        )
                    )
            valores = dato.get("aprendida")
            if valores is not None:
                filas.append(
                    _filas_hp_predicciones(
                        ventana, tramo, -1, combo, int(corte), "aprendida",
                        valores, slugs,
                    )
                )
            bloq = bloques.get((ventana.nombre, combo, int(corte)))
            if bloq is None:
                continue
            stamps = ventana.index[np.asarray(bloq["pos"], dtype=int)]
            for s in sorted(int(c) for c in bloq["por_semilla"]):
                valores_b = bloq["por_semilla"].get(s)
                if valores_b is None:
                    valores_b = bloq["por_semilla"].get(str(s))
                if valores_b is not None:
                    filas.append(
                        _filas_hp_predicciones(
                            ventana, "bloques", s, combo, int(corte),
                            "aprendida", valores_b, slugs, stamps=stamps,
                        )
                    )
            if bloq.get("ensamble") is not None:
                filas.append(
                    _filas_hp_predicciones(
                        ventana, "bloques", -1, combo, int(corte), "aprendida",
                        bloq["ensamble"], slugs, stamps=stamps,
                    )
                )
    return _concatenar(filas)


def _doc_bloques_hp(ventanas, h: int) -> dict:
    """Documento de `zona/bloques.json` (design 1) con el cache de bloques."""
    return {
        "h": int(h),
        "ventanas": {
            ventana.nombre: _bloques_hp(ventana, h).registro
            for ventana in ventanas
        },
    }


def _filas_reconstruccion(resultado: dict, ventanas_pred, slugs):
    """Filas de `hp_reconstruccion` del flujo `fija` (design 7).

    Reconstruccion del instante `t` en µg/m³ en el tramo de evaluacion (`valid`
    o `test`), por combo, corte, semilla y ensamble (`semilla` = -1), con una
    sola variante (`aprendida`).
    """
    filas = []
    recons = resultado.get("reconstruccion") or {}
    for ventana in ventanas_pred:
        tramo = "test" if "test" in ventana.tramos else "valid"
        for (nombre, combo, corte), dato in recons.items():
            if nombre != ventana.nombre:
                continue
            por_semilla = dato.get("por_semilla") or {}
            for s in sorted(int(c) for c in por_semilla):
                valores = por_semilla.get(s)
                if valores is None:
                    valores = por_semilla.get(str(s))
                if valores is not None:
                    filas.append(
                        _filas_hp_predicciones(
                            ventana, tramo, s, combo, int(corte), "aprendida",
                            valores, slugs,
                        )
                    )
            if dato.get("ensamble") is not None:
                filas.append(
                    _filas_hp_predicciones(
                        ventana, tramo, -1, combo, int(corte), "aprendida",
                        dato["ensamble"], slugs,
                    )
                )
    return _concatenar(filas)


# --- Prueba corta (design 12 y 13) ---------------------------------------------
# Una corrida completa de la prueba (design 12).
EPOCAS_PRUEBA_HP = 60
# Los 2 combos de la prueba: (x1, sigmoide) y (x20, exp) (design 12).
COMBOS_PRUEBA_HP: tuple[dict, ...] = (
    {"w_lin_factor": 1, "param_r": "sigmoide"},
    {"w_lin_factor": 20, "param_r": "exp"},
)
# Semillas del reajuste reducido de la prueba (design 12).
SEMILLAS_PRUEBA_HP = 2
# Umbrales de parada de la prueba (design 13).
COTA_MAX_HORAS = 10.0
COND_P_MAX = 1e8
LAMBDA_MAX_HP = 1.0
RED_TOL = 1e-5
V_FIJA_TOL = 1e-6


def _json_bytes(doc) -> bytes:
    """Bytes UTF-8 de un documento JSON (la prueba los escribe en memoria)."""
    return json.dumps(doc).encode("utf-8")


def _parquet_bytes(doc) -> bytes:
    """Bytes de un parquet de 0 o mas filas."""
    import io

    buffer = io.BytesIO()
    doc.to_parquet(buffer)
    return buffer.getvalue()


def _dinamica_de_modo(config: dict, modal: dict, B_r, param_r: str) -> "DinamicaHP":
    """`DinamicaHP` de un modo del precalentado (design 4), sin absorber `P`."""
    return DinamicaHP(
        int(np.asarray(modal["P"]).shape[0]),
        n2=modal["n2"],
        n1=modal["n1"],
        param_r=param_r,
        con_aumentado=bool(config.get("aumentado", False)),
        P_init=modal["P"],
        B_init=B_r,
        r_init=modal["r"],
        theta_init=modal["theta"],
    )


def _tiempos_hp(ventana, config: dict, seed: int, combo: dict) -> dict:
    """Segundos medidos con las funciones reales (design 12).

    `pre` es un precalentado completo (`E0_HP` epocas), `pre_epoca` su parte por
    epoca, `ent` los segundos por epoca de entrenamiento, `corte` los de una
    evaluacion de corte y `v` los de la SVD de `V_r` (0 sin aumentado). El
    precalentado queda en el cache para el flujo reducido.
    """
    import copy
    import time

    h, m = int(config["h"]), int(config["m"])
    pares = dmdc.train_pairs(ventana, h, m=m)
    if len(pares) == 0:
        raise ValueError("prueba: sin pares para los tiempos")
    t_v = 0.0
    if config.get("aumentado"):
        inicio = time.perf_counter()
        v_proyeccion(pares)
        t_v = time.perf_counter() - inicio
    inicio = time.perf_counter()
    pre = _precalentado(ventana, config, seed)
    t_pre = time.perf_counter() - inicio
    red = copy.deepcopy(pre["red"])
    dinamica = _dinamica_de_modo(config, pre["modal"], pre["B_r"], combo["param_r"])
    inicio = time.perf_counter()
    fit_hp(
        red, dinamica, pares, ventana, config, 2, seed,
        w_lin=float(config.get("w_lin_base", 1.0)), cortes=(),
    )
    t_ent = (time.perf_counter() - inicio) / 2.0
    inicio = time.perf_counter()
    evaluar_corte(
        ventana, red, dinamica, pre, pares, config,
        tramo="valid", semilla=seed, combo=combo, corte=1,
    )
    t_corte = time.perf_counter() - inicio
    return {
        "pre": float(t_pre),
        "pre_epoca": float(t_pre) / max(int(E0_HP), 1),
        "ent": float(t_ent),
        "corte": float(t_corte),
        "v": float(t_v),
    }


def _bytes_series(arrays: dict, ventanas, slugs) -> dict[str, bytes]:
    """Un parquet no vacio por serie y variante (verificacion de salidas)."""
    import pandas as pd

    out: dict[str, bytes] = {}
    for variante, sufijo in (("aprendida", ""), ("ridge", "_ridge"), ("pre", "_pre")):
        por_serie = _por_serie(arrays.get(variante, {}), ventanas, slugs)
        for slug in slugs:
            series = por_serie.get(slug) or {}
            if series:
                doc = pd.concat(list(series.values()), axis=0).rename("y_pred")
                doc = doc.to_frame()
            else:
                doc = pd.DataFrame({"y_pred": []})
            out[f"{slug}/predictions{sufijo}.parquet"] = _parquet_bytes(doc)
    return out


def _salidas_prueba(
    fase: str,
    resultado: dict,
    ventanas_pred,
    ventana_test,
    elegida: dict,
    slugs,
    semilla: int,
) -> dict[str, bytes]:
    """Salidas de una fase reducida en memoria, para `verificar_salidas`."""
    import pandas as pd

    if fase == "busqueda":
        arrays = {
            variante: _arreglos_ventanas(resultado["predicciones"][variante], ventanas_pred)
            for variante in ("aprendida", "ridge", "pre")
        }
        predicciones = _filas_busqueda(resultado, ventanas_pred, slugs)
        configs = resultado["rows"]
        redes: dict[str, bytes] = {}
    elif fase == "reajuste":
        arrays = {variante: resultado["arrays"][variante] for variante in ("aprendida", "ridge", "pre")}
        predicciones = _filas_reajuste(resultado, ventana_test, elegida, slugs)
        configs = [
            {
                "combo": {
                    "w_lin_factor": int(elegida["w_lin_factor"]),
                    "param_r": str(elegida["param_r"]),
                },
                "w_lin_factor": int(elegida["w_lin_factor"]),
                "param_r": str(elegida["param_r"]),
                "corte": int(elegida["corte"]),
                "elegida": True,
            }
        ]
        redes = dict(resultado.get("redes") or {})
    else:
        raise ValueError(f"fase desconocida: {fase!r}")
    salidas = {
        "zona/hp_curvas.json": _json_bytes({"curvas": resultado["curvas"]}),
        "zona/hp_linealidad.parquet": _parquet_bytes(
            pd.DataFrame(resultado["linealidad"])
        ),
        "zona/hp_error.parquet": _parquet_bytes(pd.DataFrame(resultado["error"])),
        "zona/hp_modos.parquet": _parquet_bytes(pd.DataFrame(resultado["modos"])),
        "zona/hp_predicciones.parquet": _parquet_bytes(predicciones),
        "zona/configs.json": _json_bytes({"elegida": elegida, "configs": configs}),
        "zona/params.json": _json_bytes(
            {"koopman_hp": {"prueba": True, "fase": fase}}
        ),
    }
    salidas.update(_bytes_series(arrays, ventanas_pred, slugs))
    for nombre, datos in redes.items():
        salidas[f"zona/redes/{nombre}"] = datos
    return salidas


def _resumen_modos(filas: list[dict]) -> tuple[float | None, dict[int, float]]:
    """`r` maximo y `cond(P)` por corte de las filas de modos."""
    valores = [
        float(f["r"]) for f in filas if f.get("r") is not None and np.isfinite(f["r"])
    ]
    cond: dict[int, float] = {}
    for fila in filas:
        valor = fila.get("cond_P")
        if valor is None or not np.isfinite(valor):
            continue
        corte = int(fila["corte"])
        cond[corte] = max(cond.get(corte, float(valor)), float(valor))
    return (max(valores) if valores else None), cond


def _dif_max(a, b) -> float | None:
    """Maxima diferencia absoluta entre dos predicciones; `None` si no calzan."""
    if a is None or b is None:
        return None
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.shape != b.shape or not a.size:
        return None
    ok = np.isfinite(a) & np.isfinite(b)
    if not ok.any():
        return None
    return float(np.max(np.abs(a[ok] - b[ok])))


def _dif_v_fija(cargado: dict, ventana, h: int, m: int) -> float | None:
    """`z[:, :64]` frente a `V_r^T x` en una red cargada; `None` sin aumentado."""
    import torch

    v = cargado.get("V")
    if v is None:
        return None
    tramo = "test" if "test" in ventana.tramos else "valid"
    ini, fin = ventana.tramos[tramo]
    lo = aedmd._lo(ventana, h, m, ini)
    if lo > fin:
        return None
    filas = min(fin, lo + 200)
    states = dmdc.states_in(ventana, h, lo, filas, m)
    x = np.nan_to_num(np.asarray(states, dtype=float))
    if not x.size:
        return None
    with torch.no_grad():
        x_t = torch.tensor(x, dtype=torch.float32)
        z = cargado["red"].encode(x_t).numpy().astype(float)
        fijo = (x_t @ cargado["red"].V).numpy().astype(float)
    if not z.size:
        return None
    dif = np.abs(z[:, :D_V] - fijo)
    return float(np.nanmax(dif)) if dif.size else None


def cota_horas_hp(
    tiempos: dict,
    fase: str,
    n_combos: int = 6,
    n_semillas: int = 1,
    epocas: int | None = None,
    n_cortes: int | None = None,
    calibracion: bool = False,
    n_ventanas: int = 13,
    n_w_lin_base: int = 0,
) -> float:
    """Cota en horas de una fase (D60, D61, D64, design 10), `E = 60` por defecto.

    `tiempos` trae segundos de un precalentado completo (`pre`), por epoca de
    entrenamiento (`ent`), por corte (`corte`), de la SVD de `V_r` (`v`) y, con
    calibracion, de la prediccion de bloques por corte (`bloques`, design 5).
    Busqueda: `n_ventanas n_sem pre + n_combos n_ventanas n_sem (epocas ent +
    n_cortes corte) + n_ventanas n_sem v` (con los defaults da `13 pre +
    78 (60 ent + 4 corte) + 13 v`); cada medicion de `w_lin_base`
    (`n_w_lin_base`) suma una pasada por epoca (`ent`). `fija` usa la misma
    formula con las ventanas que se le pasen (`37` en las campanas, design 10).
    Reajuste: `111 (pre + epocas ent + corte) + 9 corte + 37 v`. Con
    `calibracion = true` el tiempo de cada corte suma `bloques` (prediccion de
    bloques y variante extra).
    """
    pre = float(tiempos.get("pre", 0.0))
    ent = float(tiempos.get("ent", 0.0))
    corte = float(tiempos.get("corte", 0.0))
    if calibracion:
        corte += float(tiempos.get("bloques", 0.0))
    v = float(tiempos.get("v", 0.0))
    n_epocas = EPOCAS_PRUEBA_HP if epocas is None else int(epocas)
    k_cortes = 4 if n_cortes is None else int(n_cortes)
    epocas_f = float(n_epocas)
    if fase in ("busqueda", "fija"):
        ventanas = float(n_ventanas) * float(n_semillas)
        corridas = float(n_ventanas) * float(n_combos) * float(n_semillas)
        segundos = (
            ventanas * pre
            + corridas * (epocas_f * ent + float(k_cortes) * corte)
            + ventanas * v
            + float(n_w_lin_base) * ent
        )
    elif fase == "reajuste":
        segundos = (
            111.0 * (pre + epocas_f * ent + corte) + 9.0 * corte + 37.0 * v
        )
    else:
        raise ValueError(f"fase desconocida: {fase!r}")
    return segundos / 3600.0


def _no_finitos(valor) -> int:
    """Cuenta los flotantes no finitos de un documento (design 13)."""
    if isinstance(valor, dict):
        return sum(_no_finitos(v) for v in valor.values())
    if isinstance(valor, (list, tuple)):
        return sum(_no_finitos(v) for v in valor)
    if isinstance(valor, bool) or valor is None or isinstance(valor, (str, bytes)):
        return 0
    if isinstance(valor, (int, np.integer)):
        return 0
    if isinstance(valor, (float, np.floating)):
        return 0 if np.isfinite(valor) else 1
    return 0


def _chequeo(nombre: str, valor, umbral, parada: bool) -> dict:
    """Un chequeo de la prueba (design 13)."""
    return {
        "nombre": nombre,
        "valor": valor,
        "umbral": umbral,
        "parada": bool(parada),
    }


def _mayor(valores) -> tuple[float | None, list[float]]:
    """Maximo de los valores no nulos y la lista de los usados."""
    usados = [float(v) for v in valores if v is not None]
    if not usados:
        return None, []
    return float(np.max(usados)), usados


def chequear_prueba_hp(doc: dict) -> list[dict]:
    """Chequeos de parada e informativos de la prueba corta (design 13).

    Paradas: salidas faltantes o vacias, inf/NaN, `|lambda|` >= 1, `cond(P)` no
    finito o > 1e8, red que no reproduce su corte (> 1e-5), `z[:, :64]` distinto
    de `V_r^T x` (> 1e-6) y cota de una fase > 10 h. Informativos: `r` maximo y
    semilla 0 de la busqueda frente al reajuste (tolerancia 1e-4).
    """
    casos = doc.get("casos") or {}
    chequeos: list[dict] = []

    faltan: dict[str, list] = {}
    vacios: dict[str, list] = {}
    for nombre, caso in casos.items():
        for fase, verificacion in (caso.get("verificacion") or {}).items():
            verificacion = verificacion or {}
            if verificacion.get("faltan"):
                faltan[f"{nombre}:{fase}"] = list(verificacion["faltan"])
            if verificacion.get("vacios"):
                vacios[f"{nombre}:{fase}"] = list(verificacion["vacios"])
    chequeos.append(
        _chequeo(
            "salidas",
            {"faltan": faltan, "vacios": vacios},
            None,
            bool(faltan or vacios),
        )
    )

    no_finitos = _no_finitos(casos)
    chequeos.append(_chequeo("nan", no_finitos, 0, no_finitos > 0))

    valor_lambda, lambdas = _mayor(
        [caso.get("lambda_max") for caso in casos.values()]
    )
    chequeos.append(
        _chequeo(
            "lambda",
            valor_lambda,
            LAMBDA_MAX_HP,
            any(not np.isfinite(v) or v >= LAMBDA_MAX_HP for v in lambdas),
        )
    )

    conds: list[float] = []
    for caso in casos.values():
        for por_corte in (caso.get("cond_P") or {}).values():
            for valor in (por_corte or {}).values():
                if valor is not None:
                    conds.append(float(valor))
    valor_cond = float(np.max(conds)) if conds else None
    chequeos.append(
        _chequeo(
            "cond_P",
            valor_cond,
            COND_P_MAX,
            any(not np.isfinite(v) or v > COND_P_MAX for v in conds),
        )
    )

    valor_red, redes = _mayor(
        [caso.get("red_reproduce") for caso in casos.values()]
    )
    chequeos.append(
        _chequeo(
            "red_reproduce",
            valor_red,
            RED_TOL,
            any(not np.isfinite(v) or v > RED_TOL for v in redes),
        )
    )

    valor_v, fijas = _mayor([caso.get("v_fija") for caso in casos.values()])
    chequeos.append(
        _chequeo(
            "v_fija",
            valor_v,
            V_FIJA_TOL,
            any(not np.isfinite(v) or v > V_FIJA_TOL for v in fijas),
        )
    )

    for fase, nombre in (
        ("busqueda", "cota_busqueda"),
        ("reajuste", "cota_reajuste"),
    ):
        valor, cotas = _mayor(
            [(caso.get("cota") or {}).get(fase) for caso in casos.values()]
        )
        chequeos.append(
            _chequeo(
                nombre,
                valor,
                COTA_MAX_HORAS,
                any(not np.isfinite(v) or v > COTA_MAX_HORAS for v in cotas),
            )
        )

    valor_r, _rs = _mayor([caso.get("r") for caso in casos.values()])
    chequeos.append(_chequeo("r", valor_r, None, False))
    valor_semilla, _semillas = _mayor(
        [caso.get("semilla0") for caso in casos.values()]
    )
    chequeos.append(_chequeo("semilla0", valor_semilla, 1e-4, False))
    return chequeos


def _model_prueba_hp(
    ventanas: list,
    ventana_test,
    params: dict,
    escritor=None,
    epocas: int | None = None,
    d: int | None = None,
    combos=None,
    cortes=None,
    semillas: int | None = None,
) -> dict:
    """Prueba corta del modelo (design 12): los 4 (aumentado, decoder).

    Por caso mide `w_lin_base` (mediana de las ventanas y curva de `L_rec` del
    precalentado), corre las dos fases reducidas (1 ventana + test, 2 combos, 1
    semilla; reajuste con 2 semillas) y verifica las salidas y la reproduccion de
    una red, con los tiempos de cada etapa. `escritor(doc)` se llama tras cada
    etapa (en AWS reescribe `zona/prueba.json`).
    """
    from .config import ALL_SERIES

    h, m = int(params["h"]), int(params["m"])
    seed = int(params.get("seed", 0))
    n_epocas = EPOCAS_PRUEBA_HP if epocas is None else int(epocas)
    d_caso = D_HP if d is None else int(d)
    combos = [dict(c) for c in (COMBOS_PRUEBA_HP if combos is None else combos)]
    cortes = _cortes(CORTES if cortes is None else cortes)
    n_semillas = SEMILLAS_PRUEBA_HP if semillas is None else int(semillas)
    slugs = list(ALL_SERIES)
    doc: dict = {
        "prueba": True,
        "epocas": int(n_epocas),
        "cortes": [int(c) for c in cortes],
        "semillas": {"busqueda": 1, "reajuste": int(n_semillas)},
        "ventanas": [ventana.nombre for ventana in ventanas],
        "test": ventana_test.nombre,
        "combos": combos,
        "casos": {},
        "chequeos": [],
    }

    def publicar() -> None:
        doc["chequeos"] = chequear_prueba_hp(doc)
        if escritor is not None:
            escritor(doc)

    publicar()
    for aumentado, decoder in (
        (False, "mlp"),
        (True, "mlp"),
        (False, "lineal"),
        (True, "lineal"),
    ):
        nombre = f"{decoder}{'_aug' if aumentado else ''}"
        config = _config_hp(
            {**params, "aumentado": aumentado, "decoder": decoder}, d=d_caso
        )
        caso: dict = {
            "aumentado": bool(aumentado),
            "decoder": decoder,
            "d": int(d_caso),
            "w_lin_base": None,
            "w_lin_ventanas": {},
            "curva_pre": [],
            "tiempos": {},
            "cota": {},
            "verificacion": {},
            "redes": 0,
            "lambda_max": None,
            "cond_P": {},
            "r": None,
            "red_reproduce": None,
            "v_fija": None,
            "semilla0": None,
        }
        doc["casos"][nombre] = caso
        limpiar_cache_v()
        limpiar_cache_pre()
        caso["tiempos"] = _tiempos_hp(ventanas[0], config, seed, combos[0])
        curvas = []
        valores = []
        for ventana in ventanas:
            pre = _precalentado(ventana, config, seed)
            valor = medir_w_lin_hp(
                pre["red"], pre["A_r"], pre["B_r"], pre["pares"], ventana, config
            )
            valido = None if valor is None or not np.isfinite(valor) else float(valor)
            caso["w_lin_ventanas"][ventana.nombre] = valido
            if valido is not None:
                valores.append(valido)
            curvas.append(pre["curva_pre"])
        caso["curva_pre"] = koopman._curva_media(curvas, "rec")
        if not valores:
            publicar()
            raise ValueError(f"prueba: sin w_lin_base para {nombre}")
        caso["w_lin_base"] = float(np.median(valores))
        publicar()

        config = {**config, "w_lin_base": float(caso["w_lin_base"])}
        ventanas_pred = [ventanas[0], ventana_test]
        busqueda = search_hp(
            [ventanas[0]],
            ventana_test,
            config,
            combos=combos,
            cortes=cortes,
            seed=seed,
        )
        elegida = dict(busqueda["elegida"])
        caso["verificacion"]["busqueda"] = verificar_salidas(
            _salidas_prueba(
                "busqueda", busqueda, ventanas_pred, ventana_test, elegida, slugs, seed
            ),
            "busqueda",
        )
        r_busqueda, cond_busqueda = _resumen_modos(busqueda["modos"])
        caso["cond_P"]["busqueda"] = cond_busqueda
        publicar()

        repaso = repass_hp(
            [ventanas[0]],
            ventana_test,
            config,
            elegida,
            seed=seed,
            semillas=n_semillas,
            cortes=cortes,
        )
        caso["redes"] = len(repaso["redes"])
        caso["verificacion"]["reajuste"] = verificar_salidas(
            _salidas_prueba(
                "reajuste", repaso, ventanas_pred, ventana_test, elegida, slugs, seed
            ),
            "reajuste",
            redes_esperadas=len(repaso["redes"]),
        )
        r_reajuste, cond_reajuste = _resumen_modos(repaso["modos"])
        caso["cond_P"]["reajuste"] = cond_reajuste
        valores_r = [v for v in (r_busqueda, r_reajuste) if v is not None]
        caso["r"] = max(valores_r) if valores_r else None
        caso["lambda_max"] = caso["r"]

        E = int(elegida["corte"])
        archivo = nombre_red(ventana_test.nombre, seed, E)
        if archivo in repaso["redes"]:
            cargado = cargar_red(repaso["redes"][archivo])
            a_cargada, b_cargada = _matriz_y_b(cargado["dinamica"], ventana_test)
            ini, fin = ventana_test.tramos["test"]
            pred = aedmd.predict_range_ae(
                ventana_test, cargado["red"], a_cargada, b_cargada, h, m, ini, fin
            )
            caso["red_reproduce"] = _dif_max(
                pred, repaso["test_por_semilla"].get((seed, E))
            )
            caso["v_fija"] = _dif_v_fija(cargado, ventana_test, h, m)
        dato = busqueda["candidatos"].get(
            (ventana_test.nombre, combo_id(elegida), E)
        )
        caso["semilla0"] = _dif_max(
            None if dato is None else dato.get("aprendida"),
            repaso["test_por_semilla"].get((seed, E)),
        )
        caso["cota"] = {
            "busqueda": float(cota_horas_hp(caso["tiempos"], "busqueda")),
            "reajuste": float(cota_horas_hp(caso["tiempos"], "reajuste")),
        }
        publicar()
    return doc


def model(frame, params: dict, escritor=None):
    """Run multiserie `zona` de `koopman_hp` (design 10).

    `fase = "busqueda"`: `search_hp` con los 6 combos en las 12 ventanas y el
    test, y la elegida (aprendida, `@ridge` y `@pre`) en sus predicciones. Con
    `fase = "reajuste"`: `repass_hp` con la elegida en las 36 valid y el test,
    con las redes de los cortes en `zona/redes/`. Devuelve `(predicciones,
    diagnostic)` con `variantes`, `archivos`, `configs`, `elegida` y `extra`;
    `verificar` dice la fase con que `zona.run` chequea las salidas.
    """
    import time

    from . import partition
    from .zona_frame import ventana_data

    h, m = int(params["h"]), int(params["m"])
    if params.get("prueba"):
        ventanas = [ventana_data(frame, nombre) for nombre in VENTANAS_PRUEBA_HP]
        ventana_test = ventana_data(frame, partition.TEST_WINDOW)
        doc = _model_prueba_hp(
            ventanas, ventana_test, params, escritor=escritor
        )
        extra = {
            "entradas": list(params["entradas"]),
            "dim_estado": dmdc.state_dim(ventanas[0], h, m),
            "meteo": list(frame.meteo_series),
            "control": [] if frame.calendario is None else list(frame.calendario.columns),
            "koopman_hp": {
                "prueba": True,
                "epocas": int(EPOCAS_PRUEBA_HP),
                "cortes": list(CORTES),
                "casos": sorted(doc["casos"]),
                "w_lin_base": {
                    nombre: caso.get("w_lin_base")
                    for nombre, caso in doc["casos"].items()
                },
                "tiempos": {
                    nombre: caso.get("tiempos")
                    for nombre, caso in doc["casos"].items()
                },
                "cota": {
                    nombre: caso.get("cota")
                    for nombre, caso in doc["casos"].items()
                },
            },
        }
        diagnostic = {
            "elegida": {},
            "configs": [],
            "variantes": {},
            "archivos": {},
            "extra": extra,
        }
        return {slug: {} for slug in frame.slugs}, diagnostic

    config = _config_hp(params)
    nombres = [*partition.windows(), partition.TEST_WINDOW]
    todas = [ventana_data(frame, nombre) for nombre in nombres]
    test_ventana = todas[-1]
    fase = str(params["fase"])
    inicio = time.perf_counter()
    w_lin_base_doc = None

    factores = list(params.get("factores_w_lin", FACTORES_W_LIN))
    params_r = list(params.get("params_r", PARAMS_R))
    semillas_busqueda = [
        int(s)
        for s in (
            params.get("semillas_busqueda")
            or [int(params.get("seed", 0))]
        )
    ]
    if fase == "busqueda":
        buscadas = set(aedmd.ventanas_busqueda(int(params["paso_ventanas"])))
        ventanas = [v for v in todas[:-1] if v.nombre in buscadas]
        resultado = search_hp(
            ventanas,
            test_ventana,
            config,
            combos=combos(factores, params_r),
            cortes=config.get("cortes"),
            seed=int(params.get("seed", 0)),
            tolerancia=float(params.get("tolerancia", 0.02)),
            semillas=semillas_busqueda,
            redes=config.get("redes_busqueda"),
        )
        elegida = resultado["elegida"]
        ventanas_pred = ventanas + [test_ventana]
        arrays = {
            variante: _arreglos_ventanas(resultado["predicciones"][variante], ventanas_pred)
            for variante in ("aprendida", "ridge", "pre")
        }
        configs = resultado["rows"]
        semilla = int(params.get("seed", 0))
        redes = resultado.get("redes")
        diagnostico = {**resultado, "redes": redes}
        if redes is not None:
            esperadas = resultado.get("redes_esperadas")
            diagnostico["redes_esperadas"] = (
                len(redes) if esperadas is None else int(esperadas)
            )
        hp_predicciones = _filas_busqueda(resultado, ventanas_pred, frame.slugs)
    elif fase == "reajuste":
        ventanas_pred = todas
        resultado = repass_hp(
            todas[:-1],
            test_ventana,
            config,
            params["elegida"],
            seed=int(params.get("seed", 0)),
            semillas=int(params.get("semillas", 3)),
        )
        elegida = dict(params["elegida"])
        arrays = {
            variante: resultado["arrays"][variante]
            for variante in ("aprendida", "ridge", "pre")
        }
        configs = [
            {
                "combo": {
                    "w_lin_factor": int(elegida["w_lin_factor"]),
                    "param_r": str(elegida["param_r"]),
                },
                "w_lin_factor": int(elegida["w_lin_factor"]),
                "param_r": str(elegida["param_r"]),
                "corte": int(elegida["corte"]),
                "elegida": True,
            }
        ]
        diagnostico = dict(resultado)
        hp_predicciones = _filas_reajuste(
            resultado, test_ventana, elegida, frame.slugs
        )
    elif fase == "fija":
        # Flujo `fija` (design 3): 36 valid + test sin reemplazo, combos x
        # semillas x cortes, sin eleccion; la convencion de archivos es el
        # primer combo y el ultimo corte.
        valor_w_lin, w_lin_base_doc = _w_lin_base_fija(params, todas, config)
        if valor_w_lin is not None:
            config["w_lin_base"] = valor_w_lin
        ventanas_pred = todas
        combos_fija = combos(factores, params_r)
        resultado = search_hp(
            todas[:-1],
            test_ventana,
            config,
            combos=combos_fija,
            cortes=config.get("cortes"),
            seed=int(params.get("seed", 0)),
            semillas=semillas_busqueda,
            redes="final",
            sin_eleccion=True,
        )
        elegida = resultado["elegida"]
        arrays = {
            variante: _arreglos_ventanas(
                resultado["predicciones"][variante], ventanas_pred
            )
            for variante in ("aprendida", "ridge", "pre")
        }
        configs = resultado["rows"]
        diagnostico = dict(resultado)
        diagnostico["redes_esperadas"] = resultado.get("redes_esperadas")
        hp_predicciones = _filas_fija(resultado, ventanas_pred, frame.slugs)
        variantes_fija: dict = {}
        combo_x5 = next(
            (c for c in combos_fija if float(c["w_lin_factor"]) == 5.0), None
        )
        if combo_x5 is not None:
            id_x5 = combo_id(combo_x5)
            corte_final = int(elegida["corte"])
            arrays_x5: dict[tuple[str, str], np.ndarray] = {}
            for ventana in ventanas_pred:
                dato = resultado["candidatos"].get(
                    (ventana.nombre, id_x5, corte_final)
                )
                if dato is None or dato.get("aprendida") is None:
                    continue
                tramo = "test" if "test" in ventana.tramos else "valid"
                arrays_x5[(ventana.nombre, tramo)] = np.asarray(
                    dato["aprendida"], dtype=float
                )
            variantes_fija = {
                "x5": _por_serie(arrays_x5, ventanas_pred, frame.slugs)
            }
    else:
        raise ValueError(f"fase desconocida: {fase!r}")

    archivos = _archivos_hp(hp_predicciones, diagnostico)
    if fase == "fija":
        archivos["hp_reconstruccion"] = _filas_reconstruccion(
            resultado, ventanas_pred, frame.slugs
        )
        archivos["bloques"] = _doc_bloques_hp(todas, h)
    if w_lin_base_doc is not None:
        archivos["w_lin_base"] = w_lin_base_doc
    if resultado.get("calibracion") is not None:
        archivos["calibracion"] = resultado["calibracion"]
    if resultado.get("bloques_predicciones") is not None:
        archivos["bloques_predicciones"] = resultado["bloques_predicciones"]
    tiempos = {f"{fase}_s": float(time.perf_counter() - inicio)}
    extra = {
        "entradas": list(params["entradas"]),
        "dim_estado": dmdc.state_dim(todas[0], h, m),
        "meteo": list(frame.meteo_series),
        "control": [] if frame.calendario is None else list(frame.calendario.columns),
        "koopman_hp": {
            "fase": fase,
            "aumentado": bool(params.get("aumentado", False)),
            "decoder": str(params.get("decoder", "mlp")),
            "w_lin_base": float(config.get("w_lin_base", 1.0)),
            "ponderar": bool(config["ponderar"]),
            "factores": factores,
            "factores_w_lin": factores,
            "params_r": params_r,
            "semillas_busqueda": (
                semillas_busqueda if fase in ("busqueda", "fija") else None
            ),
            "E0": E0_HP,
            "cortes": list(config.get("cortes", CORTES)),
            "K": list(K_PASOS),
            "d": int(config["d"]),
            "l_lin": str(config.get("l_lin", "z2")),
            "dinamica": str(config.get("dinamica", "modal")),
            "capas": list(config.get("capas", [512, 256])),
            "dropout": float(config.get("dropout", 0.0)),
            "weight_decay": float(config.get("weight_decay", 0.0)),
            "redes_busqueda": config.get("redes_busqueda"),
            "tiempos": tiempos,
        },
    }
    if "meteo" in params["entradas"]:
        extra["imputacion"] = {
            "metodo": "vecina",
            "causal": True,
            "fit": "train de cada ventana",
        }
    variantes = (
        variantes_fija
        if fase == "fija"
        else {
            "ridge": _por_serie(arrays["ridge"], ventanas_pred, frame.slugs),
            "pre": _por_serie(arrays["pre"], ventanas_pred, frame.slugs),
        }
    )
    diagnostic = {
        "configs": configs,
        "elegida": elegida,
        "variantes": variantes,
        "archivos": archivos,
        "extra": extra,
        "verificar": fase,
        "dinamica": str(config.get("dinamica", "modal")),
    }
    if fase == "fija":
        diagnostic["sin_eleccion"] = True
        diagnostic["w_lin_base_medido"] = w_lin_base_doc is not None
        diagnostic["redes_esperadas"] = resultado.get("redes_esperadas")
    return _por_serie(arrays["aprendida"], ventanas_pred, frame.slugs), diagnostic
