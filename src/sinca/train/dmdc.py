"""DMDc del run `zona`: entradas en el estado y control en el rollout (D38).

Estado aumentado `x_t = [MP 6*h ; meteo s*24]`: el bloque de MP es el de 009
(instante `t` primero) y la meteo va con sus 24 retardos. El control `c_t` es el
calendario en z-score. Los pares `(x_t, c_t, x_{t+1})` salen del `train` de la
ventana con ambos estados finitos; el peso `w` usa solo las 6 series de MP (D29).

Ajuste: una SVD de `X1` por `(ventana, h)` y, por `r` y `epsilon`, el ridge
conjunto `[A~ B~]` con `lambda = epsilon * sigma_1^2`. Rollout: `P` y las 24
matrices `Q_j` por configuracion y ventana.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import dmd, partition

if TYPE_CHECKING:  # sin import en runtime: evita el ciclo config -> dmd -> zona_frame
    from .zona_frame import Ventana

# Rollout: la prediccion promedia los 24 valores siguientes a `t`.
STEPS = dmd.STEPS

# Retardos de la meteo en el estado.
METEO_DELAYS = 24

# Ajustes con bootstrap por bloques (spec `modos`, design 7).
BOOT_WINDOWS: tuple[str, ...] = dmd.BOOT_WINDOWS

# Espacio de busqueda: 3 * 3 * 3 = 27 configuraciones (design 6).
DELAYS: tuple[int, ...] = (48, 72, 96)
RANKS: tuple[int, ...] = (64, 128, 256)
RIDGE: dict[str, float] = {
    "ridge-1e-2": 1e-2,
    "ridge-1e-3": 1e-3,
    "ridge-1e-4": 1e-4,
}
CONTROLS: tuple[str, ...] = tuple(RIDGE)


# --- Estados y pares (design 4) ---------------------------------------------
@dataclass
class Pares:
    """Pares de ajuste de una ventana: estados, control, peso y posicion de `t+1`."""

    x0: np.ndarray
    c: np.ndarray
    x1: np.ndarray
    w: np.ndarray
    pos: np.ndarray

    def __len__(self) -> int:
        return int(len(self.pos))


def state_dim(ventana: "Ventana", h: int) -> int:
    """Dimension del estado aumentado: `6*h` mas `24` por serie de meteo."""
    meteo = 0 if ventana.meteo is None else METEO_DELAYS * ventana.meteo.shape[1]
    return int(h * len(ventana.media) + meteo)


def states_in(
    ventana: "Ventana", h: int, ini: int, fin: int
) -> np.ndarray:
    """Estados aumentados de las posiciones `[ini, fin]` (posiciones absolutas).

    El bloque de MP es el de `dmd.states_in`; la meteo usa `METEO_DELAYS`
    retardos. Ambos bloques quedan alineados por posicion.
    """
    states = dmd.states_in(ventana.z, h, ini, fin)
    if ventana.meteo is not None:
        states = np.hstack(
            [states, dmd.states_in(ventana.meteo, METEO_DELAYS, ini, fin)]
        )
    return states


def _empty_pairs(dim: int, control: int) -> Pares:
    return Pares(
        x0=np.empty((0, dim)),
        c=np.empty((0, control)),
        x1=np.empty((0, dim)),
        w=np.empty(0),
        pos=np.empty(0, dtype=int),
    )


def pairs_in(
    ventana: "Ventana",
    h: int,
    ini: int,
    fin: int,
    pesos: bool = False,
) -> Pares:
    """Pares `(x_t, c_t, x_{t+1})` con ambos estados finitos y `t+1` en `[ini, fin]`.

    `c_t` es el control de la posicion `t`. El peso usa solo las 6 series de MP
    en `t+1` (D29); la meteo no pesa.
    """
    meteo_lo = METEO_DELAYS - 1 if ventana.meteo is not None else 0
    lo = max(h - 1, meteo_lo, ini - 1)
    dim = state_dim(ventana, h)
    control = 0 if ventana.c is None else ventana.c.shape[1]
    if fin - 1 < lo:
        return _empty_pairs(dim, control)

    estados = states_in(ventana, h, lo, fin)
    x0, x1 = estados[:-1], estados[1:]
    t = np.arange(lo, fin)
    ok = np.isfinite(x0).all(axis=1) & np.isfinite(x1).all(axis=1)
    x0, x1, t = x0[ok], x1[ok], t[ok]
    pos = t + 1
    c = (
        ventana.c[t]
        if ventana.c is not None
        else np.empty((len(t), 0), dtype=float)
    )
    w = (
        dmd.episode_weights(ventana.raw[pos], ventana.umbrales)
        if pesos
        else np.ones(len(pos), dtype=float)
    )
    return Pares(x0=x0, c=c, x1=x1, w=w, pos=pos)


def train_pairs(ventana: "Ventana", h: int, pesos: bool = False) -> Pares:
    """Pares de ajuste del `train` de la ventana: `t+1` no pasa su fin (corte)."""
    ini, fin = ventana.tramos["train"]
    return pairs_in(ventana, h, ini, fin, pesos=pesos)


# --- Ajuste con control y ridge conjunto (design 4) --------------------------
@dataclass
class Factorizacion:
    """SVD de `X1` ponderado, compartida por todos los `r` y controles."""

    U: np.ndarray
    s: np.ndarray
    Vt: np.ndarray
    dim: int
    x0: np.ndarray
    x1: np.ndarray
    c: np.ndarray

    @property
    def rank(self) -> int:
        return int(len(self.s))


def factorize(pares: Pares, pesos: bool = False) -> Factorizacion:
    """SVD de `X1` con las filas escaladas por `sqrt(w)` y las matrices guardadas."""
    if len(pares) == 0:
        raise ValueError("sin pares para ajustar")
    raiz = np.sqrt(pares.w)[:, None] if pesos else np.ones((len(pares), 1))
    x0 = pares.x0 * raiz
    x1 = pares.x1 * raiz
    c = pares.c * raiz
    U, s, Vt = np.linalg.svd(x0, full_matrices=False)
    tol = s[0] * max(x0.shape) * np.finfo(float).eps if s.size else 0.0
    keep = s > tol
    return Factorizacion(
        U=U[:, keep],
        s=s[keep],
        Vt=Vt[keep],
        dim=int(x0.shape[1]),
        x0=x0,
        x1=x1,
        c=c,
    )


def basis(factor: Factorizacion, r: int) -> np.ndarray:
    """Base reducida `V_r` (dim x r), con tope en la dimension y el rango."""
    r_ef = min(r, factor.dim, factor.rank)
    return factor.Vt.T[:, :r_ef]


def operator(
    factor: Factorizacion,
    r: int,
    control: str,
) -> tuple[np.ndarray, np.ndarray | None]:
    """`(A~, B~)` del ridge conjunto; `B~` solo con control.

    `lambda = epsilon * sigma_1^2` con `sigma_1` de `X1` ponderado. Se resuelve
    la matriz normal de `[X~1 | C]`.
    """
    if control not in RIDGE:
        raise ValueError(f"control desconocido: {control!r}")
    v = basis(factor, r)
    x1 = factor.x0 @ v
    x2 = factor.x1 @ v
    omega = x1 if factor.c.size == 0 else np.hstack([x1, factor.c])
    lam = RIDGE[control] * (float(factor.s[0]) ** 2 if factor.s.size else 0.0)
    gram = omega.T @ omega + lam * np.eye(omega.shape[1])
    g = np.linalg.solve(gram, omega.T @ x2).T
    if factor.c.size == 0:
        return g, None
    return g[:, : v.shape[1]], g[:, v.shape[1] :]


# --- Rollout (design 5, D28) -------------------------------------------------
def geometric_sum(A: np.ndarray, m: int) -> np.ndarray:
    """`S_m = I + A + ... + A^(m-1)` (m terminos)."""
    A = np.asarray(A, dtype=float)
    total = np.zeros_like(A)
    potencia = np.eye(A.shape[0])
    for _ in range(m):
        total += potencia
        potencia = potencia @ A
    return total


def rollout_regressors(
    A: np.ndarray, B: np.ndarray | None, steps: int = STEPS
) -> tuple[np.ndarray, list[np.ndarray] | None]:
    """`P = (1/steps) * sum_{k=1}^{steps} A^k` y las `steps` matrices `Q_j`.

    `Q_j = (1/steps) * S_(steps-j) * B`, con `S_m = sum_{i<m} A^i`; sin control
    no hay `Q_j`.
    """
    A = np.asarray(A, dtype=float)
    P = dmd.operator_sum(A, steps) / steps
    if B is None:
        return P, None
    B = np.asarray(B, dtype=float)
    return P, [geometric_sum(A, steps - j) @ B / steps for j in range(steps)]


def predict(
    states: np.ndarray,
    observado: np.ndarray,
    control: np.ndarray | None,
    A: np.ndarray,
    B: np.ndarray | None,
    V: np.ndarray,
    media: np.ndarray,
    desv: np.ndarray,
    steps: int = STEPS,
) -> np.ndarray:
    """Prediccion en ug/m3 por fila, `(n, series)`; NaN si la fila no es usable.

    `control` cubre las mismas filas que `states` mas `steps-1` horas al final
    (row `i+j` es `c_{t+j}`). La regla estricta de D28 se aplica solo a las 6
    series de MP: la meteo puede ir interpolada en cualquier posicion.
    """
    states = np.asarray(states, dtype=float)
    A = np.asarray(A, dtype=float)
    V = np.asarray(V, dtype=float)
    media = np.asarray(media, dtype=float)
    desv = np.asarray(desv, dtype=float)
    n_series = len(media)

    P, Q = rollout_regressors(A, B, steps)
    red = (states @ V) @ P.T
    if Q is not None:
        control = np.asarray(control, dtype=float)
        for j, Qj in enumerate(Q):
            red += control[j : j + len(states)] @ Qj.T
    z = red @ V[:n_series].T
    out = z * desv + media

    mask = np.isfinite(states).all(axis=1) & np.asarray(observado, dtype=bool).all(
        axis=1
    )
    out[~mask] = np.nan
    return out


def predict_range(
    ventana: "Ventana",
    A: np.ndarray,
    B: np.ndarray | None,
    V: np.ndarray,
    h: int,
    ini: int,
    fin: int,
) -> np.ndarray:
    """Prediccion `(horas, series)` de las posiciones `[ini, fin]` de la grilla.

    Las posiciones sin estado aumentado completo o con la fila `t` de MP
    interpolada quedan en NaN.
    """
    n = fin - ini + 1
    out = np.full((max(n, 0), len(ventana.media)), np.nan)
    if n <= 0:
        return out
    meteo_lo = METEO_DELAYS - 1 if ventana.meteo is not None else 0
    lo = max(ini, h - 1, meteo_lo)
    if lo > fin:
        return out
    states = states_in(ventana, h, lo, fin)
    control = (
        None if ventana.c is None else ventana.c[lo : fin + 1 + STEPS - 1]
    )
    out[lo - ini :] = predict(
        states,
        ventana.observado[lo : fin + 1],
        control,
        A,
        B,
        V,
        ventana.media,
        ventana.desv,
    )
    return out
