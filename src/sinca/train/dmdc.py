"""DMDc del run `zona`: entradas en el estado y control en el rollout (D38).

Estado aumentado `x_t = [MP 6*h ; meteo s*m]`: el bloque de MP es el de 009
(instante `t` primero) y la meteo va con sus `m` retardos (24 por defecto). El
control `c_t` es el calendario en z-score. Los pares `(x_t, c_t, x_{t+1})`
salen del `train` de la ventana con ambos estados finitos; el peso `w` usa solo
las 6 series de MP (D29).

Ajuste: una SVD de `X1` por `(ventana, h, m)` y, por `r` y `epsilon`, el ridge
conjunto `[A~ B~]` con `lambda = epsilon * sigma_1^2`. Rollout: `P` y las 24
matrices `Q_j` por configuracion y ventana.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from . import dmd, logt, metrics, modos, partition

if TYPE_CHECKING:  # sin import en runtime: evita el ciclo config -> dmd -> zona_frame
    from .zona_frame import Ventana

# Rollout: la prediccion promedia los 24 valores siguientes a `t`.
STEPS = dmd.STEPS

# Retardos de la meteo en el estado (por defecto; `espacio` ampliado acepta 48).
METEO_DELAYS = 24

# Ajustes con bootstrap por bloques (spec `modos`, design 7).
BOOT_WINDOWS: tuple[str, ...] = dmd.BOOT_WINDOWS

# Espacio de busqueda `base`: 3 * 3 * 3 = 27 configuraciones (design 6 de 011).
DELAYS: tuple[int, ...] = (48, 72, 96)
RANKS: tuple[int, ...] = (64, 128, 256)
RIDGE: dict[str, float] = {
    "ridge-1e-2": 1e-2,
    "ridge-1e-3": 1e-3,
    "ridge-1e-4": 1e-4,
    "ridge-1e-5": 1e-5,
}
CONTROLS: tuple[str, ...] = ("ridge-1e-2", "ridge-1e-3", "ridge-1e-4")

# Espacio `ampliado` (design 1): `h` x `m` x `r` x ridge = 4 * 2 * 3 * 3 = 72.
ESPACIOS: tuple[str, ...] = ("base", "ampliado")
DELAYS_AMPLIADO: tuple[int, ...] = (24, 48, 96, 144)
METEO_DELAYS_AMPLIADO: tuple[int, ...] = (24, 48)
RANKS_AMPLIADO: tuple[int | str, ...] = (256, 384, "completo")
CONTROLS_AMPLIADO: tuple[str, ...] = ("ridge-1e-3", "ridge-1e-4", "ridge-1e-5")

# Series del estado: 6 de MP y 5 de meteo fijas (D42); definen `dim` para deduplicar.
SERIES_MP = 6
SERIES_METEO = 5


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


def _meteo_delays(m: int | None) -> int:
    """Retardos de meteo efectivos: `m` o `METEO_DELAYS` (leido en cada llamada)."""
    return METEO_DELAYS if m is None else int(m)


def state_dim(ventana: "Ventana", h: int, m: int | None = None) -> int:
    """Dimension del estado aumentado: `6*h` mas `m` por serie de meteo."""
    m = _meteo_delays(m)
    meteo = 0 if ventana.meteo is None else m * ventana.meteo.shape[1]
    return int(h * len(ventana.media) + meteo)


def states_in(
    ventana: "Ventana", h: int, ini: int, fin: int, m: int | None = None
) -> np.ndarray:
    """Estados aumentados de las posiciones `[ini, fin]` (posiciones absolutas).

    El bloque de MP es el de `dmd.states_in`; la meteo usa `m` retardos. Ambos
    bloques quedan alineados por posicion.
    """
    m = _meteo_delays(m)
    states = dmd.states_in(ventana.z, h, ini, fin)
    if ventana.meteo is not None:
        states = np.hstack([states, dmd.states_in(ventana.meteo, m, ini, fin)])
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
    m: int | None = None,
) -> Pares:
    """Pares `(x_t, c_t, x_{t+1})` con ambos estados finitos y `t+1` en `[ini, fin]`.

    `c_t` es el control de la posicion `t`. El peso usa solo las 6 series de MP
    en `t+1` (D29); la meteo no pesa. `lo = max(h-1, m-1, ini-1)`.
    """
    m = _meteo_delays(m)
    meteo_lo = m - 1 if ventana.meteo is not None else 0
    lo = max(h - 1, meteo_lo, ini - 1)
    dim = state_dim(ventana, h, m)
    control = 0 if ventana.c is None else ventana.c.shape[1]
    if fin - 1 < lo:
        return _empty_pairs(dim, control)

    estados = states_in(ventana, h, lo, fin, m)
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


def train_pairs(
    ventana: "Ventana", h: int, pesos: bool = False, m: int | None = None
) -> Pares:
    """Pares de ajuste del `train` de la ventana: `t+1` no pasa su fin (corte)."""
    ini, fin = ventana.tramos["train"]
    return pairs_in(ventana, h, ini, fin, pesos=pesos, m=m)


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
    no hay `Q_j`. Las potencias se calculan una vez (`O(steps)` productos).
    """
    A = np.asarray(A, dtype=float)
    P = dmd.operator_sum(A, steps) / steps
    if B is None:
        return P, None
    B = np.asarray(B, dtype=float)
    potencias = [np.eye(A.shape[0])]
    for _ in range(steps - 1):
        potencias.append(potencias[-1] @ A)
    sumas: list[np.ndarray] = []
    total = np.zeros_like(A)
    for potencia in potencias:
        total = total + potencia
        sumas.append(total.copy())
    return P, [sumas[steps - 1 - j] @ B / steps for j in range(steps)]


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


def predict_pasos(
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
    """Pasos `(filas, steps, series)` desnormalizados, sin correccion.

    `x[i, k-1, s]` es el paso `k` del rollout reducido (`V A^k x_i`), en la
    escala de la ventana (log1p en modo log). La fila sin estado completo o con
    la fila `t` de MP interpolada queda en NaN, igual que `predict`. Exige
    control `None` (design 1: `log1p` va con meteo sola).
    """
    if control is not None or B is not None:
        raise ValueError("predict_pasos no admite control")
    states = np.asarray(states, dtype=float)
    A = np.asarray(A, dtype=float)
    V = np.asarray(V, dtype=float)
    media = np.asarray(media, dtype=float)
    desv = np.asarray(desv, dtype=float)
    n_series = len(media)

    latente = states @ V
    out = np.empty((len(states), steps, n_series), dtype=float)
    for k in range(steps):
        latente = latente @ A.T
        out[:, k, :] = (latente @ V[:n_series].T) * desv + media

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
    m: int | None = None,
) -> np.ndarray:
    """Prediccion `(horas, series)` de las posiciones `[ini, fin]` de la grilla.

    Las posiciones sin estado aumentado completo o con la fila `t` de MP
    interpolada quedan en NaN. `lo = max(ini, h-1, m-1)` con meteo. Con
    `transformacion = "log1p"` devuelve la salida **sin correccion** (design 5):
    pasos en log y `logt.finalizar`.
    """
    m = _meteo_delays(m)
    n = fin - ini + 1
    out = np.full((max(n, 0), len(ventana.media)), np.nan)
    if n <= 0:
        return out
    meteo_lo = m - 1 if ventana.meteo is not None else 0
    lo = max(ini, h - 1, meteo_lo)
    if lo > fin:
        return out
    states = states_in(ventana, h, lo, fin, m)
    control = (
        None if ventana.c is None else ventana.c[lo : fin + 1 + STEPS - 1]
    )
    if ventana.transformacion == "log1p":
        out[lo - ini :] = logt.finalizar(
            predict_pasos(
                states,
                ventana.observado[lo : fin + 1],
                control,
                A,
                B,
                V,
                ventana.media,
                ventana.desv,
            ),
            ventana.tope,
        )
        return out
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


# --- Busqueda y seleccion (design 6) -----------------------------------------
def _r_efectivo(r: int | str, dim: int) -> int:
    """`r` efectivo para deduplicar: `min(r, dim)`; `completo` = `dim`."""
    return dim if r == "completo" else min(int(r), dim)


def configs(espacio: str = "base") -> list[dict]:
    """Las 27 de 011 (`base`) o las 72 ampliadas, en orden fijo.

    En `ampliado` el orden es `h`, `m`, `r`, ridge; la clave
    `(h, m, min(r, dim), ridge)` repetida se calcula una vez y la copia lleva
    `duplicada_de` (indice de la original). `dim = 6*h + 5*m`.
    """
    if espacio == "base":
        return [
            {"h": h, "r": r, "control": control}
            for h in DELAYS
            for r in RANKS
            for control in CONTROLS
        ]
    if espacio != "ampliado":
        raise ValueError(f"espacio desconocido: {espacio!r}")

    vistos: dict[tuple[int, int, int, str], int] = {}
    out: list[dict] = []
    for h in DELAYS_AMPLIADO:
        for m in METEO_DELAYS_AMPLIADO:
            dim = SERIES_MP * h + SERIES_METEO * m
            for r in RANKS_AMPLIADO:
                r_ef = _r_efectivo(r, dim)
                for control in CONTROLS_AMPLIADO:
                    clave = (h, m, r_ef, control)
                    config = {"h": h, "m": m, "r": r, "control": control}
                    config["duplicada_de"] = vistos.get(clave)
                    if clave not in vistos:
                        vistos[clave] = len(out)
                    out.append(config)
    return out


CONFIGS: list[dict] = configs()


def fit_ventana(
    ventana: "Ventana", h: int, pesos: bool = False, m: int | None = None
) -> Factorizacion | None:
    """SVD y matrices guardadas de una ventana, `h` y `m`; `None` sin pares."""
    pares = train_pairs(ventana, h, pesos=pesos, m=m)
    if not len(pares):
        return None
    return factorize(pares, pesos=pesos)


def _r_num(factor: Factorizacion, r: int | str) -> int:
    """`r` numerico de la config: `completo` usa la dimension del estado."""
    return factor.dim if r == "completo" else int(r)


def _operadores(
    factor: Factorizacion, config: dict
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """`A~`, `B~` y la base `V_r` de una configuracion."""
    r = _r_num(factor, config["r"])
    A, B = operator(factor, r, config["control"])
    return A, B, basis(factor, r)


def _clave_factor(config: dict) -> tuple[int, int]:
    """Clave de factorizacion de una config: `(h, m)`."""
    return int(config["h"]), _meteo_delays(config.get("m"))


def valid_predictions(
    ventana: "Ventana",
    configs: list[dict],
    factores: dict[tuple[int, int], Factorizacion | None],
) -> list[np.ndarray | None]:
    """Prediccion de cada configuracion en `valid`; `None` si no hay ajuste."""
    ini, fin = ventana.tramos["valid"]
    out: list[np.ndarray | None] = []
    for config in configs:
        factor = factores[_clave_factor(config)]
        if factor is None:
            out.append(None)
            continue
        A, B, V = _operadores(factor, config)
        out.append(
            predict_range(
                ventana, A, B, V, config["h"], ini, fin, m=config.get("m")
            )
        )
    return out


def score_valid(
    ventana: "Ventana",
    factor: Factorizacion,
    config: dict,
    filas: np.ndarray | None = None,
) -> list[float]:
    """`rmse_pond` por serie en el tramo `valid`; NaN si la celda no tiene filas.

    `filas` restringe la evaluacion (las comunes de la ventana en la busqueda).
    """
    ini, fin = ventana.tramos["valid"]
    A, B, V = _operadores(factor, config)
    pred = predict_range(
        ventana, A, B, V, config["h"], ini, fin, m=config.get("m")
    )
    target = ventana.target[ini : fin + 1]
    if filas is not None:
        pred = pred[filas]
        target = target[filas]
    return [
        metrics.rmse_pond(target[:, i], pred[:, i], ventana.umbrales[i])
        for i in range(target.shape[1])
    ]


def select_config(
    ventanas: list["Ventana"],
    configs: list[dict] | None = None,
    pesos: bool = False,
) -> tuple[dict, list[dict]]:
    """Configuracion de menor media de `rmse_pond` en las `valid`, y el detalle.

    Una sola configuracion para las 6 series; las 27 de cada ventana se puntuan
    en sus filas comunes (prediccion finita en todas). Una celda sin filas no
    entra. Empate: la primera en el orden `h`, `r`, control.
    """
    configs = list(CONFIGS if configs is None else configs)
    valores: list[list[float]] = [[] for _ in configs]
    for ventana in ventanas:
        claves = {_clave_factor(c) for c in configs}
        factores = {
            clave: fit_ventana(ventana, clave[0], pesos=pesos, m=clave[1])
            for clave in claves
        }
        preds = valid_predictions(ventana, configs, factores)
        filas = dmd.common_rows(preds)
        if not filas.size or not filas.any():
            continue
        ini, fin = ventana.tramos["valid"]
        target = ventana.target[ini : fin + 1][filas]
        for i, pred in enumerate(preds):
            if pred is None:
                continue
            for valor in [
                metrics.rmse_pond(target[:, s], pred[filas][:, s], ventana.umbrales[s])
                for s in range(target.shape[1])
            ]:
                if not np.isnan(valor):
                    valores[i].append(float(valor))

    rows: list[dict] = [
        {
            "config": dict(config),
            "puntaje": float(np.mean(vals)) if vals else None,
            "celdas": len(vals),
            "elegida": False,
        }
        for config, vals in zip(configs, valores)
    ]
    elegida: dict | None = None
    for row in rows:
        if row["puntaje"] is None:
            continue
        if elegida is None or row["puntaje"] < elegida["puntaje"]:
            elegida = row
    if elegida is None:
        raise ValueError("ninguna configuracion tiene filas evaluables en valid")
    elegida["elegida"] = True
    return dict(elegida["config"]), rows


# --- F1 por configuracion y seleccion ampliada (design 3, 4 y 5) -------------
def _r_efectivo_nominal(config: dict) -> int:
    """`min(r, dim)` de la config, sin mirar el rango de cada ajuste."""
    dim = SERIES_MP * int(config["h"]) + SERIES_METEO * _meteo_delays(config.get("m"))
    r = _r_num_config(config)
    return min(r, dim)


def _r_num_config(config: dict) -> int:
    """`r` numerico de la config: `completo` usa `dim` (sin factorizacion)."""
    dim = SERIES_MP * int(config["h"]) + SERIES_METEO * _meteo_delays(config.get("m"))
    return dim if config["r"] == "completo" else int(config["r"])


def _f1_from_counts(tp: int, fp: int, fn: int) -> float | None:
    """`2*tp / (2*tp + fp + fn)`; `None` si el denominador es 0."""
    denom = 2 * tp + fp + fn
    return None if denom == 0 else float(2 * tp / denom)


def _icap_counts(
    ventana: "Ventana",
    pred: np.ndarray,
    tramo: str,
    filas: np.ndarray | None = None,
) -> tuple[int, int, int, int, int]:
    """`(tp, fp, fn, tn, dias)` del `ICAP_zona` de un tramo.

    Arma el `per_serie` de las 6 series con las filas pedidas (las comunes de la
    ventana en la busqueda) y usa `aggregate.zone_frame` y `episode_counts`.
    Las importa aca adentro: `aggregate` importa `config`, que importa `dmdc`.
    """
    from . import aggregate
    from .config import ALL_SERIES, SERIES

    ini, fin = ventana.tramos[tramo]
    y_true = ventana.target[ini : fin + 1]
    stamps = ventana.index[ini : fin + 1]
    if filas is not None:
        y_true = y_true[filas]
        stamps = stamps[filas]
        pred = pred[filas]
    per_serie: dict[str, tuple[pd.DataFrame, str]] = {}
    for i, slug in enumerate(ALL_SERIES):
        frame = pd.DataFrame(
            {
                "ventana": ventana.nombre,
                "tramo": tramo,
                "timestamp": stamps,
                "y_true": y_true[:, i],
                "y_pred": pred[:, i],
            }
        )
        per_serie[slug] = (frame, SERIES[slug][1])
    zonas = aggregate.zone_frame(per_serie)
    tp, fp, fn, tn = aggregate.episode_counts(zonas)
    return tp, fp, fn, tn, tp + fp + fn + tn


def en_tolerancia(puntaje: float | None, minimo: float | None, tolerancia: float = 0.02) -> bool:
    """`puntaje <= (1 + tolerancia) * minimo`; `False` sin puntaje."""
    if puntaje is None or minimo is None:
        return False
    return bool(puntaje <= (1.0 + tolerancia) * minimo)


def choose_elegida(rows: list[dict], tolerancia: float = 0.02) -> int:
    """Indice de la elegida: mayor F1 dentro de la tolerancia de `puntaje`.

    Marca `en_tolerancia` en todas las filas. Empate de F1: menor `puntaje` y
    luego orden fijo; si ninguna tiene F1 definido, menor `puntaje`.
    """
    validos = [i for i, row in enumerate(rows) if row.get("puntaje") is not None]
    if not validos:
        raise ValueError("ninguna configuracion tiene filas evaluables en valid")
    minimo = min(rows[i]["puntaje"] for i in validos)
    for row in rows:
        row["en_tolerancia"] = en_tolerancia(row.get("puntaje"), minimo, tolerancia)
    dentro = [i for i in validos if rows[i]["en_tolerancia"]]
    con_f1 = [i for i in dentro if rows[i].get("f1") is not None]
    if con_f1:
        return min(con_f1, key=lambda i: (-rows[i]["f1"], rows[i]["puntaje"], i))
    return min(dentro, key=lambda i: (rows[i]["puntaje"], i))


def selection_summary(rows: list[dict], tolerancia: float = 0.02) -> dict:
    """Documento `seleccion` de `zona/params.json` (design 5)."""
    validos = [row for row in rows if row.get("puntaje") is not None]
    mejor = min(validos, key=lambda row: row["puntaje"])
    elegida = next(row for row in rows if row["elegida"])
    return {
        "criterio": "f1_en_tolerancia",
        "tolerancia": tolerancia,
        "mejor_rmse": dict(mejor["config"]),
        "n_en_tolerancia": sum(1 for row in rows if row.get("en_tolerancia")),
        "dias": int(elegida.get("dias") or 0),
    }


def search_ampliado(
    ventanas: list["Ventana"],
    configs: list[dict],
    pesos: bool = False,
    tolerancia: float = 0.02,
) -> tuple[dict, list[dict], dict]:
    """Busqueda `ampliado` por ventana: F1 y `rmse_pond` de las 72 (design 3).

    Factoriza una vez por `(h, m)`, ajusta y predice sus configs unicas, libera
    la factorizacion y copia las duplicadas (`duplicada_de`). Con las filas
    comunes de la ventana acumula el `rmse_pond` por serie y el tp/fp/fn del
    `ICAP_zona`; el F1 sale de la suma sobre las 36 `valid`.
    """
    configs = list(configs)
    total = len(configs)
    valores: list[list[float]] = [[] for _ in range(total)]
    conteos = [[0, 0, 0, 0] for _ in range(total)]  # tp, fp, fn, tn
    r_efectivos: list[int | None] = [None] * total

    for ventana in ventanas:
        claves: list[tuple[int, int]] = []
        for config in configs:
            clave = _clave_factor(config)
            if clave not in claves:
                claves.append(clave)
        preds: list[np.ndarray | None] = [None] * total
        for clave in claves:
            factor = fit_ventana(ventana, clave[0], pesos=pesos, m=clave[1])
            if factor is not None:
                ini, fin = ventana.tramos["valid"]
                for i, config in enumerate(configs):
                    if _clave_factor(config) != clave:
                        continue
                    if config.get("duplicada_de") is not None:
                        continue
                    A, B, V = _operadores(factor, config)
                    preds[i] = predict_range(
                        ventana, A, B, V, config["h"], ini, fin, m=config.get("m")
                    )
                    cap = min(_r_num(factor, config["r"]), factor.dim, factor.rank)
                    r_efectivos[i] = (
                        cap if r_efectivos[i] is None else min(r_efectivos[i], cap)
                    )
            del factor
        for i, config in enumerate(configs):
            dup = config.get("duplicada_de")
            if dup is not None:
                preds[i] = preds[dup]

        filas = dmd.common_rows(preds)
        if not filas.size or not filas.any():
            continue
        ini, fin = ventana.tramos["valid"]
        target = ventana.target[ini : fin + 1][filas]
        for i, pred in enumerate(preds):
            if pred is None:
                continue
            for s in range(target.shape[1]):
                valor = metrics.rmse_pond(
                    target[:, s], pred[filas][:, s], ventana.umbrales[s]
                )
                if not np.isnan(valor):
                    valores[i].append(float(valor))
            tp, fp, fn, tn, _dias = _icap_counts(ventana, pred, "valid", filas=filas)
            conteos[i][0] += tp
            conteos[i][1] += fp
            conteos[i][2] += fn
            conteos[i][3] += tn

    rows: list[dict] = []
    for i, config in enumerate(configs):
        dup = config.get("duplicada_de")
        if dup is not None:
            orig = rows[dup]
            rows.append(
                {
                    "config": dict(config),
                    "puntaje": orig["puntaje"],
                    "celdas": orig["celdas"],
                    "f1": orig["f1"],
                    "tp": orig["tp"],
                    "fp": orig["fp"],
                    "fn": orig["fn"],
                    "dias": orig["dias"],
                    "r_efectivo": orig["r_efectivo"],
                    "duplicada_de": dup,
                    "en_tolerancia": False,
                    "elegida": False,
                }
            )
            continue
        tp, fp, fn, tn = conteos[i]
        vals = valores[i]
        rows.append(
            {
                "config": dict(config),
                "puntaje": float(np.mean(vals)) if vals else None,
                "celdas": len(vals),
                "f1": _f1_from_counts(tp, fp, fn),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "dias": tp + fp + fn + tn,
                "r_efectivo": (
                    r_efectivos[i]
                    if r_efectivos[i] is not None
                    else _r_efectivo_nominal(config)
                ),
                "duplicada_de": None,
                "en_tolerancia": False,
                "elegida": False,
            }
        )

    indice = choose_elegida(rows, tolerancia)
    rows[indice]["elegida"] = True
    elegida = dict(rows[indice]["config"])
    return elegida, rows, selection_summary(rows, tolerancia)


# --- Control de test (design 6) ----------------------------------------------
def _tramo_metrics(ventana: "Ventana", pred: np.ndarray, tramo: str) -> dict:
    """`rmse_pond` medio de las 6 series y F1 del `ICAP_zona` de un tramo."""
    ini, fin = ventana.tramos[tramo]
    target = ventana.target[ini : fin + 1]
    valores = [
        metrics.rmse_pond(target[:, s], pred[:, s], ventana.umbrales[s])
        for s in range(target.shape[1])
    ]
    definidos = [valor for valor in valores if not np.isnan(valor)]
    rmse_pond = float(np.mean(definidos)) if definidos else None
    tp, fp, fn, _tn, dias = _icap_counts(ventana, pred, tramo)
    return {
        "rmse_pond": rmse_pond,
        "f1": _f1_from_counts(tp, fp, fn),
        "dias": dias,
    }


def control_test(
    ventana_test: "Ventana",
    elegida: dict,
    mejor: dict,
    test_pred: np.ndarray,
    pesos: bool = False,
) -> dict:
    """Metricas de test de la elegida y de la mejor por `puntaje` (design 6).

    La elegida usa las predicciones de `test` ya hechas; la mejor por `puntaje`
    se ajusta una vez mas solo si es otra configuracion. No guarda predicciones.
    """
    elegida_metrics = _tramo_metrics(ventana_test, test_pred, "test")
    if dict(mejor) == dict(elegida):
        mejor_metrics = dict(elegida_metrics)
    else:
        factor = fit_ventana(
            ventana_test, mejor["h"], pesos=pesos, m=mejor.get("m")
        )
        if factor is None:
            mejor_metrics = {"rmse_pond": None, "f1": None, "dias": 0}
        else:
            A, B, V = _operadores(factor, mejor)
            ini, fin = ventana_test.tramos["test"]
            pred = predict_range(
                ventana_test, A, B, V, mejor["h"], ini, fin, m=mejor.get("m")
            )
            mejor_metrics = _tramo_metrics(ventana_test, pred, "test")
    return {
        "mejor_rmse": {"config": dict(mejor), **mejor_metrics},
        "elegida": {"config": dict(elegida), **elegida_metrics},
    }


# --- Repaso y modelo (design 6) ----------------------------------------------
def window_fits(
    ventanas: list["Ventana"], config: dict, pesos: bool = False
) -> dict[str, tuple[np.ndarray, np.ndarray | None, np.ndarray] | None]:
    """`A~`, `B~` y la base de cada ventana; `None` si el train no tiene pares."""
    out: dict[str, tuple[np.ndarray, np.ndarray | None, np.ndarray] | None] = {}
    for ventana in ventanas:
        factor = fit_ventana(
            ventana, config["h"], pesos=pesos, m=config.get("m")
        )
        out[ventana.nombre] = None if factor is None else _operadores(factor, config)
    return out


def _rango_pasos(
    ventana: "Ventana",
    fit: tuple[np.ndarray, np.ndarray | None, np.ndarray],
    config: dict,
    ini: int,
    fin: int,
) -> tuple[np.ndarray | None, int]:
    """`x` de los pasos de `[lo, fin]` y `lo`; `(None, lo)` si no hay filas."""
    h = int(config["h"])
    m = _meteo_delays(config.get("m"))
    meteo_lo = m - 1 if ventana.meteo is not None else 0
    lo = max(ini, h - 1, meteo_lo)
    if lo > fin:
        return None, lo
    A, B, V = fit
    control = None if ventana.c is None else ventana.c[lo : fin + 1 + STEPS - 1]
    return (
        predict_pasos(
            states_in(ventana, h, lo, fin, m),
            ventana.observado[lo : fin + 1],
            control,
            A,
            B,
            V,
            ventana.media,
            ventana.desv,
        ),
        lo,
    )


def _final_tramo(
    ventana: "Ventana",
    x: np.ndarray | None,
    lo: int,
    ini: int,
    fin: int,
    sigma2: np.ndarray | None = None,
) -> np.ndarray:
    """Salida del tramo en ug/m3 desde los pasos `x`, rellenando el borde."""
    out = np.full((max(fin - ini + 1, 0), len(ventana.media)), np.nan)
    if x is not None:
        out[lo - ini :] = logt.finalizar(x, ventana.tope, sigma2)
    return out


def repass(
    ventanas: list["Ventana"],
    config: dict,
    pesos: bool = False,
    fits: dict[str, tuple[np.ndarray, np.ndarray | None, np.ndarray] | None]
    | None = None,
    slugs: tuple[str, ...] | None = None,
) -> tuple[
    dict[tuple[str, str], np.ndarray],
    dict[tuple[str, str], np.ndarray] | None,
    dict | None,
]:
    """Predicciones de cada ventana con la configuracion elegida.

    Predice `train` y el tramo de validacion de la ventana (`valid` o `test`);
    `ref` lo recorta el runner del bloque `test`. Devuelve
    `(principal, alternativa, log)`: en modo log, `principal` es la salida sin
    correccion, `alternativa` la que suma `sigma2 / 2` y `log` el documento de
    `zona/log.json` (design 4, 5 y 7); sin transformacion, los dos ultimos son
    `None`.
    """
    fits = window_fits(ventanas, config, pesos) if fits is None else fits
    log = bool(ventanas) and ventanas[0].transformacion == "log1p"
    n_series = len(ventanas[0].media) if ventanas else 0
    if log and slugs is None:
        from .config import ALL_SERIES

        slugs = ALL_SERIES
    principal: dict[tuple[str, str], np.ndarray] = {}
    alternativa: dict[tuple[str, str], np.ndarray] | None = {} if log else None
    log_doc: dict | None = None
    if log:
        log_doc = {
            "transformacion": "log1p",
            "sigma2": {},
            "n": {},
            "sin_corregir": [],
            "tope": {},
            "recortes": {},
        }

    for ventana in ventanas:
        tramos = [
            (tramo, rango)
            for tramo, rango in ventana.tramos.items()
            if tramo != "ref"
        ]
        fit = fits.get(ventana.nombre)
        if not log:
            for tramo, (ini, fin) in tramos:
                if fit is None:
                    principal[(ventana.nombre, tramo)] = np.full(
                        (fin - ini + 1, len(ventana.media)), np.nan
                    )
                    continue
                A, B, V = fit
                principal[(ventana.nombre, tramo)] = predict_range(
                    ventana, A, B, V, config["h"], ini, fin, m=config.get("m")
                )
            continue

        ini_train, fin_train = ventana.tramos["train"]
        if fit is None:
            sigma2 = np.zeros((STEPS, n_series))
            n = np.zeros((STEPS, n_series), dtype=int)
            sin = [(k, s) for k in range(1, STEPS + 1) for s in range(n_series)]
            x_train, lo_train = None, max(ini_train, int(config["h"]) - 1)
        else:
            x_train, lo_train = _rango_pasos(
                ventana, fit, config, ini_train, fin_train
            )
            if x_train is None:
                sigma2 = np.zeros((STEPS, n_series))
                n = np.zeros((STEPS, n_series), dtype=int)
                sin = [
                    (k, s)
                    for k in range(1, STEPS + 1)
                    for s in range(n_series)
                ]
            else:
                sigma2, n, sin = logt.sigma2_residuos(
                    x_train,
                    ventana.raw,
                    ventana.observado,
                    ini_train,
                    fin_train,
                    lo_train,
                )
        for tramo, (ini, fin) in tramos:
            if fit is None:
                for destino in (principal, alternativa):
                    destino[(ventana.nombre, tramo)] = np.full(
                        (fin - ini + 1, len(ventana.media)), np.nan
                    )
                pasos = recortados = np.zeros(n_series, dtype=int)
            else:
                if tramo == "train":
                    x, lo = x_train, lo_train
                else:
                    x, lo = _rango_pasos(ventana, fit, config, ini, fin)
                principal[(ventana.nombre, tramo)] = _final_tramo(
                    ventana, x, lo, ini, fin
                )
                alternativa[(ventana.nombre, tramo)] = _final_tramo(
                    ventana, x, lo, ini, fin, sigma2
                )
                pasos, recortados = (
                    (np.zeros(n_series, dtype=int),) * 2
                    if x is None
                    else logt.recortes(x, ventana.tope, sigma2)
                )
            log_doc["recortes"].setdefault(ventana.nombre, {})[tramo] = {
                slugs[s]: {
                    "pasos": int(pasos[s]),
                    "recortados": int(recortados[s]),
                }
                for s in range(n_series)
            }
        log_doc["sigma2"][ventana.nombre] = {
            slugs[s]: sigma2[:, s].tolist() for s in range(n_series)
        }
        log_doc["n"][ventana.nombre] = {
            slugs[s]: n[:, s].tolist() for s in range(n_series)
        }
        log_doc["sin_corregir"] += [[ventana.nombre, slugs[s], k] for k, s in sin]
        log_doc["tope"][ventana.nombre] = {
            slugs[s]: float(ventana.tope[s]) for s in range(n_series)
        }
    return principal, alternativa, log_doc


def _series_predict(
    arrays: dict[tuple[str, str], np.ndarray],
    ventanas: list["Ventana"],
    slugs: tuple[str, ...],
) -> dict[str, dict[tuple[str, str], pd.Series]]:
    """Predicciones por serie de `arrays`, con la grilla de cada tramo."""
    out: dict[str, dict[tuple[str, str], pd.Series]] = {slug: {} for slug in slugs}
    for ventana in ventanas:
        for tramo in [t for t in ventana.tramos if t != "ref"]:
            ini, fin = ventana.tramos[tramo]
            index = ventana.index[ini : fin + 1]
            valores = arrays[(ventana.nombre, tramo)]
            for i, slug in enumerate(slugs):
                out[slug][(ventana.nombre, tramo)] = pd.Series(
                    valores[:, i], index=index, name="y_pred"
                )
    return out


# --- Modos, temporada y operadores (design 7) --------------------------------
def modes_replica(
    ventanas: list["Ventana"],
    fits: dict[str, tuple[np.ndarray, np.ndarray | None, np.ndarray] | None],
    config: dict,
    slugs: tuple[str, ...],
    semilla: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Modos de la replica 0, energia por temporada y operadores por ventana."""
    filas_modos: list[pd.DataFrame] = []
    filas_temporada: list[pd.DataFrame] = []
    operadores: dict[str, np.ndarray] = {}
    for ventana in ventanas:
        fit = fits.get(ventana.nombre)
        if fit is None or fit[0].shape[0] == 0:
            continue
        A, B, V = fit
        lambdas, vectores = np.linalg.eig(A)
        filas_modos.append(
            modos.mode_rows(
                ventana.nombre,
                lambdas,
                V @ vectores,
                slugs,
                familia=modos.FAMILIA,
                semilla=semilla,
                replica=0,
            )
        )
        pares = train_pairs(ventana, config["h"], m=config.get("m"))
        horario = ventana.index[pares.pos - 1]
        amplitud = modos.amplitudes(vectores, pares.x0 @ V)
        filas_temporada.append(
            modos.season_rows(
                ventana.nombre,
                lambdas,
                amplitud,
                modos.gec_flags(horario),
                familia=modos.FAMILIA,
                semilla=semilla,
                replica=0,
            )
        )
        operadores[f"{ventana.nombre}_K"] = A
        operadores[f"{ventana.nombre}_U"] = V
        operadores[f"{ventana.nombre}_media"] = np.asarray(ventana.media)
        operadores[f"{ventana.nombre}_desv"] = np.asarray(ventana.desv)
        if B is not None:
            operadores[f"{ventana.nombre}_B"] = B
            operadores[f"{ventana.nombre}_cmedia"] = np.asarray(ventana.c_media)
            operadores[f"{ventana.nombre}_cdesv"] = np.asarray(ventana.c_desv)
    modos_rows = (
        pd.concat(filas_modos, ignore_index=True)
        if filas_modos
        else modos.empty_mode_rows(slugs)
    )
    temporada = (
        pd.concat(filas_temporada, ignore_index=True)
        if filas_temporada
        else modos.empty_season_rows()
    )
    return modos_rows, temporada, operadores


def bootstrap_modes(
    ventanas: list["Ventana"],
    config: dict,
    pesos: bool,
    n_boot: int,
    boot_seed: int,
    slugs: tuple[str, ...],
    semilla: int = 0,
) -> pd.DataFrame:
    """Modos de las replicas bootstrap de `2023-01`, `2025-01` y `test`.

    Solo con la configuracion elegida: cada replica remuestrea los bloques de
    pares del `train` (con su `c`) y reajusta. Los operadores no se guardan.
    """
    if n_boot <= 0:
        return modos.empty_mode_rows(slugs)
    filas: list[pd.DataFrame] = []
    for ventana in ventanas:
        if ventana.nombre not in BOOT_WINDOWS:
            continue
        pares = train_pairs(ventana, config["h"], pesos=pesos, m=config.get("m"))
        if not len(pares):
            continue
        for replica, indices in enumerate(
            modos.bootstrap_indices(pares.pos, n_boot, boot_seed), start=1
        ):
            factor = factorize(
                Pares(
                    x0=pares.x0[indices],
                    c=pares.c[indices],
                    x1=pares.x1[indices],
                    w=pares.w[indices],
                    pos=pares.pos[indices],
                ),
                pesos=pesos,
            )
            r = _r_num(factor, config["r"])
            A, _ = operator(factor, r, config["control"])
            if A.shape[0] == 0:
                continue
            lambdas, vectores = np.linalg.eig(A)
            filas.append(
                modos.mode_rows(
                    ventana.nombre,
                    lambdas,
                    basis(factor, r) @ vectores,
                    slugs,
                    familia=modos.FAMILIA,
                    semilla=semilla,
                    replica=replica,
                )
            )
    return (
        pd.concat(filas, ignore_index=True)
        if filas
        else modos.empty_mode_rows(slugs)
    )


def _calibrar(
    ventanas: list["Ventana"],
    arrays: dict[tuple[str, str], np.ndarray],
    cal: dict,
    slugs: tuple[str, ...],
) -> tuple[
    dict[tuple[str, str], np.ndarray],
    dict[tuple[str, str], np.ndarray],
    dict,
]:
    """Calibra la salida por ventana con todo el `train` (design 4 y 9).

    `a` y `b` salen de la prediccion del tramo `train` de `arrays` y el
    `target` de la ventana; devuelve `(calibradas, sin_calibrar, documento)`.
    """
    from . import calibracion

    alpha = float(cal.get("alpha", calibracion.ALPHA))
    pares: dict[str, list[tuple[float, float]]] = {}
    filas: list[dict] = []
    for ventana in ventanas:
        ini, fin = ventana.tramos["train"]
        pred = arrays[(ventana.nombre, "train")]
        target = np.asarray(ventana.target[ini : fin + 1], dtype=float)
        n_series = target.shape[1]
        por_serie: list[tuple[float, float]] = []
        for s in range(n_series):
            yhat = pred[:, s]
            y = target[:, s]
            a, b = calibracion.ajustar(y, yhat, ventana.umbrales[s], alpha)
            por_serie.append((a, b))
            filas.append(
                {
                    "ventana": ventana.nombre,
                    "serie": slugs[s] if s < len(slugs) else str(s),
                    "a": a,
                    "b": b,
                    "n": int(np.sum(np.isfinite(y) & np.isfinite(yhat))),
                }
            )
        pares[ventana.nombre] = por_serie

    calibradas: dict[tuple[str, str], np.ndarray] = {}
    for (nombre, tramo), valores in arrays.items():
        out = np.empty_like(valores, dtype=float)
        for s, (a, b) in enumerate(pares[nombre]):
            out[:, s] = calibracion.aplicar(valores[:, s], a, b)
        calibradas[(nombre, tramo)] = out
    doc = {
        "modo": str(cal.get("modo", "final")),
        "alpha": alpha,
        "control": bool(cal.get("control", False)),
        "filas": filas,
    }
    return calibradas, dict(arrays), doc


def model(
    frame, params: dict
) -> tuple[dict[str, dict[tuple[str, str], pd.Series]], dict]:
    """Run multiserie `zona` de `dmd_entradas`: busqueda, repaso y predicciones.

    Importa `zona_frame` dentro de la funcion: `config` importa este modulo y
    `zona_frame` importa `config`.
    """
    from .zona_frame import ventana_data

    nombres = [*partition.windows(), partition.TEST_WINDOW]
    transformacion = str(params.get("transformacion", "ninguna"))
    ventanas = [
        ventana_data(frame, nombre, transformacion=transformacion)
        for nombre in nombres
    ]
    pesos = bool(params.get("pesos", False))
    semilla = int(params.get("seed", 0))
    n_boot = int(params.get("n_boot", 0))
    entradas = list(params.get("entradas", []))
    espacio = str(params.get("espacio", "base"))

    # La busqueda elige una sola configuracion con las 36 ventanas `valid`.
    # `base` usa `CONFIGS` (permite reducirlo en tests); `ampliado` lo genera y
    # suma F1 y el control de test.
    seleccion: dict | None = None
    if espacio == "base":
        elegida, rows = select_config(
            ventanas[:-1], configs=CONFIGS, pesos=pesos
        )
    else:
        elegida, rows, seleccion = search_ampliado(
            ventanas[:-1], configs(espacio), pesos=pesos
        )
    fits = window_fits(ventanas, elegida, pesos=pesos)
    arrays, alternativa, log_doc = repass(
        ventanas, elegida, pesos=pesos, fits=fits, slugs=frame.slugs
    )
    calibracion_doc: dict | None = None
    cal = params.get("calibracion")
    if cal is not None:
        arrays, alternativa, calibracion_doc = _calibrar(
            ventanas, arrays, cal, frame.slugs
        )

    control: dict | None = None
    if seleccion is not None:
        mejor = min(
            (row for row in rows if row.get("puntaje") is not None),
            key=lambda row: row["puntaje"],
        )["config"]
        test_ventana = ventanas[-1]
        control = control_test(
            test_ventana,
            elegida,
            mejor,
            arrays[(test_ventana.nombre, "test")],
            pesos=pesos,
        )
    modos_rows, temporada, operadores = modes_replica(
        ventanas, fits, elegida, frame.slugs, semilla=semilla
    )
    test_ventana = ventanas[-1]
    meteo_test = None
    if test_ventana.meteo is not None:
        meteo_test = pd.DataFrame(
            test_ventana.meteo,
            index=test_ventana.index,
            columns=list(frame.meteo_series),
        )
        operadores["test_meteo_media"] = np.asarray(test_ventana.meteo_media)
        operadores["test_meteo_desv"] = np.asarray(test_ventana.meteo_desv)
    bootstrap = bootstrap_modes(
        ventanas,
        elegida,
        pesos,
        n_boot,
        int(params.get("boot_seed", 0)),
        frame.slugs,
        semilla=semilla,
    )
    if len(bootstrap):
        modos_rows = pd.concat([modos_rows, bootstrap], ignore_index=True)

    predicciones: dict[str, dict[tuple[str, str], pd.Series]] = _series_predict(
        arrays, ventanas, frame.slugs
    )

    extra = {
        "entradas": entradas,
        "dim_estado": state_dim(
            ventanas[0], elegida["h"], elegida.get("m")
        ),
        "meteo": list(frame.meteo_series),
        "control": [] if frame.calendario is None else list(frame.calendario.columns),
    }
    if "meteo" in entradas:
        extra["imputacion"] = {
            "metodo": "vecina",
            "causal": True,
            "fit": "train de cada ventana",
        }
    if seleccion is not None:
        extra["espacio"] = espacio
        extra["retardos_meteo"] = _meteo_delays(elegida.get("m"))
        extra["seleccion"] = seleccion
    diagnostic = {
        "configs": rows,
        "elegida": elegida,
        "pesos": pesos,
        "n_boot": n_boot,
        "boot_seed": int(params.get("boot_seed", 0)),
        "modos": modos_rows,
        "temporada": temporada,
        "operadores": operadores,
        "extra": extra,
    }
    if meteo_test is not None:
        diagnostic["meteo_test"] = meteo_test
    if control is not None:
        diagnostic["control_test"] = control
    if alternativa is not None:
        diagnostic["alternativa"] = _series_predict(
            alternativa, ventanas, frame.slugs
        )
    if log_doc is not None:
        diagnostic["log"] = log_doc
    if calibracion_doc is not None:
        diagnostic["archivos"] = {"calibracion": calibracion_doc}
    return predicciones, diagnostic
