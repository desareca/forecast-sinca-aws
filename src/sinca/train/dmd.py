"""DMD para el run multiserie `zona` (design 4, D28).

Matematica del Dynamic Mode Decomposition sobre las 6 series de MP:

- estados con retardos: `x_t` apila las 6 series normalizadas en `t, t-1,
  ..., t-h+1` (dimension `6*h`), con el bloque del instante `t` primero;
- pares `(x_t, x_{t+1})` del `train` con ambos estados finitos, y su peso
  opcional `w = max_s (1 + max(0, c_s(t+1) - umbral_s))` en ug/m3;
- una SVD por `(ventana, h)` y, para cada `r` y control, el operador reducido
  `K~ = M[:r,:r] * diag(s/(s^2+lambda))`, con `M = U^T X2 V` y
  `lambda = epsilon * sigma_1^2` en `ridge` (`0` en `exacto` y `recorte`);
- rollout de 24 pasos en el espacio reducido, que promedia las potencias de
  `K~` y se desnormaliza con la media y la desviacion de la ventana.

Los pares de ajuste aceptan interpolados en cualquier posicion del estado. El
estado inicial del rollout es mas estricto (D28): la fila `t` debe estar
observada en las 6 series y el estado completo finito.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from . import metrics, modos, partition

if TYPE_CHECKING:  # sin import en runtime: evita el ciclo config -> dmd -> zona_frame
    from .zona_frame import Ventana

# Rollout: la prediccion promedia los 24 valores siguientes a `t`.
STEPS = 24

# Ajustes con bootstrap por bloques (spec `modos`, design 7).
BOOT_WINDOWS: tuple[str, ...] = ("2023-01", "2025-01", partition.TEST_WINDOW)

# Espacio de busqueda: 3 * 4 * 4 = 48 configuraciones (design 5).
DELAYS: tuple[int, ...] = (24, 48, 72)
RANKS: tuple[int, ...] = (16, 32, 64, 128)
RIDGE: dict[str, float] = {
    "exacto": 0.0,
    "recorte": 0.0,
    "ridge-1e-4": 1e-4,
    "ridge-1e-2": 1e-2,
}
CONTROLS: tuple[str, ...] = tuple(RIDGE)


# --- Estados y pares (design 4) ---------------------------------------------
@dataclass
class Pares:
    """Pares de ajuste de una ventana: estados, peso y posicion de `t+1`."""

    x0: np.ndarray
    x1: np.ndarray
    w: np.ndarray
    pos: np.ndarray

    def __len__(self) -> int:
        return int(len(self.pos))


def umbrales(pollutants: list[str] | tuple[str, ...]) -> np.ndarray:
    """Umbral de episodio (ancla ICAP 100) de cada serie, en orden de columnas."""
    return np.array([metrics.icap_threshold(p) for p in pollutants], dtype=float)


def delay_states(values: np.ndarray, h: int) -> np.ndarray:
    """Estados apilados: `(n, s)` -> `(n-h+1, s*h)`.

    Cada fila es `x_t = [s_0(t), ..., s_(s-1)(t), s_0(t-1), ...]`; las ventanas
    con NaN quedan en NaN. La fila `i` corresponde a la posicion `i+h-1`.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 2:
        raise ValueError("se espera una matriz (horas, series)")
    if h < 1:
        raise ValueError("h debe ser >= 1")
    n, s = values.shape
    if n < h:
        return np.empty((0, h * s))
    # (n-h+1, s, h) -> (n-h+1, h, s) con el instante t primero.
    vista = np.lib.stride_tricks.sliding_window_view(values, h, axis=0)
    orden = np.moveaxis(vista, -1, 1)[:, ::-1, :]
    return np.ascontiguousarray(orden).reshape(n - h + 1, h * s)


def states_in(values: np.ndarray, h: int, ini: int, fin: int) -> np.ndarray:
    """Estados de las posiciones `[ini, fin]` de la grilla (posiciones absolutas)."""
    values = np.asarray(values, dtype=float)
    if ini > fin:
        return np.empty((0, h * values.shape[1]))
    if ini < h - 1:
        raise ValueError(f"la posicion {ini} no tiene estado completo con h={h}")
    return delay_states(values[ini - h + 1 : fin + 1], h)


def episode_weights(concentraciones: np.ndarray, umbral: np.ndarray) -> np.ndarray:
    """Peso de cada par: maximo sobre las series de `1 + max(0, c - umbral)`."""
    concentraciones = np.atleast_2d(np.asarray(concentraciones, dtype=float))
    exceso = np.maximum(
        0.0, concentraciones - np.asarray(umbral, dtype=float)[None, :]
    )
    return np.max(1.0 + exceso, axis=1)


def pairs_in(
    z: np.ndarray,
    raw: np.ndarray,
    h: int,
    ini: int,
    fin: int,
    umbral: np.ndarray,
    pesos: bool = False,
) -> Pares:
    """Pares `(x_t, x_{t+1})` con ambos estados finitos y `t+1` en `[ini, fin]`.

    `z` es la grilla normalizada y `raw` la concentracion en ug/m3 (para el
    peso). No mira la mascara: los interpolados cuentan como valor.
    """
    z = np.asarray(z, dtype=float)
    raw = np.asarray(raw, dtype=float)
    lo = max(h - 1, ini - 1)
    dim = h * z.shape[1]
    if fin - 1 < lo:
        vacio = np.empty((0, dim))
        return Pares(vacio, vacio, np.empty(0), np.empty(0, dtype=int))

    estados = states_in(z, h, lo, fin)
    x0, x1 = estados[:-1], estados[1:]
    t = np.arange(lo, fin)
    ok = np.isfinite(x0).all(axis=1) & np.isfinite(x1).all(axis=1)
    x0, x1, pos = x0[ok], x1[ok], t[ok] + 1
    w = (
        episode_weights(raw[pos], umbral)
        if pesos
        else np.ones(len(pos), dtype=float)
    )
    return Pares(x0=x0, x1=x1, w=w, pos=pos)


# --- Ajuste (design 4) -------------------------------------------------------
@dataclass
class Factorizacion:
    """SVD de `X1` y `M = U^T X2 V`, compartidas por todos los `r` y controles."""

    U: np.ndarray
    s: np.ndarray
    Vt: np.ndarray
    M: np.ndarray
    dim: int

    @property
    def rank(self) -> int:
        return int(len(self.s))


def factorize(x0: np.ndarray, x1: np.ndarray, w: np.ndarray | None = None) -> Factorizacion:
    """SVD de `X1` y `M = U^T X2 V`.

    Con `w`, los minimos cuadrados son ponderados: se escalan las filas (los
    pares) de ambas matrices por `sqrt(w)`, que equivale a pesar el error.
    """
    x0 = np.asarray(x0, dtype=float)
    x1 = np.asarray(x1, dtype=float)
    if x0.ndim != 2 or x0.shape != x1.shape:
        raise ValueError("x0 y x1 deben ser matrices de la misma forma")
    if len(x0) == 0:
        raise ValueError("sin pares para ajustar")
    if w is not None:
        raiz = np.sqrt(np.asarray(w, dtype=float))[:, None]
        x0 = x0 * raiz
        x1 = x1 * raiz

    U, s, Vt = np.linalg.svd(x0, full_matrices=False)
    tol = s[0] * max(x0.shape) * np.finfo(float).eps if s.size else 0.0
    keep = s > tol
    U, s, Vt = U[:, keep], s[keep], Vt[keep]
    M = U.T @ x1 @ Vt.T
    return Factorizacion(U=U, s=s, Vt=Vt, M=M, dim=int(x0.shape[1]))


def reduced_rank(factor: Factorizacion, r: int) -> int:
    """Rango efectivo: `r` con tope en la dimension del estado y en el rango."""
    return int(min(r, factor.dim, factor.rank))


def recorte(K: np.ndarray) -> np.ndarray:
    """Lleva a modulo 1 los autovalores con `|lambda| > 1`, sin cambiar el angulo."""
    valores, vectores = np.linalg.eig(K)
    modulo = np.abs(valores)
    fuera = modulo > 1.0
    if not fuera.any():
        return np.asarray(K, dtype=float)
    valores = valores.copy()
    valores[fuera] = valores[fuera] / modulo[fuera]
    reconstruido = vectores @ np.diag(valores) @ np.linalg.inv(vectores)
    return np.real(reconstruido)


def operator(factor: Factorizacion, r: int, control: str = "exacto") -> np.ndarray:
    """Operador reducido `K~` (r x r) de un `r` y control.

    Es el de la convencion de columnas del design 4: `factorize` guarda
    `M = U^T X2 V` con los pares por filas, asi que `M` va traspuesta.
    """
    if control not in RIDGE:
        raise ValueError(f"control desconocido: {control!r}")
    r_ef = reduced_rank(factor, r)
    # D29: `lambda = epsilon * sigma_1^2`; sin polvo (s vacio) no hay escala.
    lam = RIDGE[control] * (float(factor.s[0]) ** 2 if factor.s.size else 0.0)
    d = factor.s[:r_ef] / (factor.s[:r_ef] ** 2 + lam)
    K = factor.M[:r_ef, :r_ef].T * d
    return recorte(K) if control == "recorte" else K


def basis(factor: Factorizacion, r: int) -> np.ndarray:
    """Base reducida `V_r` (dim x r) de los estados de `operator(factor, r, ...)`.

    Los pares van como filas en `factorize`, asi que el subespacio de estados lo
    genera `V` (dim x r), no `U` (pares x r).
    """
    return factor.Vt.T[:, : reduced_rank(factor, r)]


# --- Rollout (design 4, D28) -------------------------------------------------
def operator_sum(K: np.ndarray, steps: int = STEPS) -> np.ndarray:
    """Suma `K + K^2 + ... + K^steps` (una vez por configuracion y ventana)."""
    K = np.asarray(K, dtype=float)
    total = np.zeros_like(K)
    potencia = np.eye(K.shape[0])
    for _ in range(steps):
        potencia = potencia @ K
        total += potencia
    return total


def state_mask(states: np.ndarray, observado: np.ndarray | None = None) -> np.ndarray:
    """Filas usables: estado finito y, si se pide, fila `t` observada en todas.

    El estado finito descarta los huecos de mas de 4 h (quedan en NaN); la
    mascara descarta las filas `t` interpoladas (regla estricta, D28).
    """
    mask = np.isfinite(np.asarray(states, dtype=float)).all(axis=1)
    if observado is not None:
        mask &= np.asarray(observado, dtype=bool).all(axis=1)
    return mask


def predict(
    K: np.ndarray,
    U: np.ndarray,
    states: np.ndarray,
    observado: np.ndarray | None,
    media: np.ndarray,
    desv: np.ndarray,
    steps: int = STEPS,
) -> np.ndarray:
    """Prediccion en ug/m3 por fila, `(n, series)`; NaN si el estado no es usable.

    `K` es el operador reducido `(r, r)` y `U` su base `U_r` `(dim, r)`. La
    prediccion en z-score es `U_r[:s] @ (suma de K^k) @ U_r^T x_t / steps`.
    """
    K = np.asarray(K, dtype=float)
    U = np.asarray(U, dtype=float)
    states = np.asarray(states, dtype=float)
    if U.ndim != 2 or U.shape[1] != K.shape[0]:
        raise ValueError("U debe ser la base reducida del operador K")
    media = np.asarray(media, dtype=float)
    desv = np.asarray(desv, dtype=float)
    n_series = len(media)
    proyeccion = states @ U
    P = U[:n_series] @ operator_sum(K, steps) / steps
    z = proyeccion @ P.T
    out = z * desv + media
    out[~state_mask(states, observado)] = np.nan
    return out


# --- Busqueda y seleccion (design 5) -----------------------------------------
def configs() -> list[dict]:
    """Las 48 configuraciones en orden fijo: `h`, `r`, control."""
    return [
        {"h": h, "r": r, "control": control}
        for h in DELAYS
        for r in RANKS
        for control in CONTROLS
    ]


CONFIGS: list[dict] = configs()


def train_pairs(ventana: "Ventana", h: int, pesos: bool = False) -> Pares:
    """Pares de ajuste del `train` de la ventana: `t+1` no pasa su fin (corte)."""
    ini, fin = ventana.tramos["train"]
    return pairs_in(ventana.z, ventana.raw, h, ini, fin, ventana.umbrales, pesos=pesos)


def fit_ventana(ventana: "Ventana", h: int, pesos: bool = False) -> Factorizacion | None:
    """SVD y `M` de una ventana y `h`; `None` si el train no tiene pares."""
    pares = train_pairs(ventana, h, pesos=pesos)
    if not len(pares):
        return None
    return factorize(pares.x0, pares.x1, pares.w if pesos else None)


def predict_range(
    ventana: "Ventana",
    K: np.ndarray,
    U: np.ndarray,
    h: int,
    ini: int,
    fin: int,
) -> np.ndarray:
    """Prediccion `(horas, series)` de las posiciones `[ini, fin]` de la grilla.

    Las posiciones sin estado completo (antes de `h-1`) quedan en NaN, igual
    que las que no cumplen la regla estricta de `t` observada.
    """
    n = fin - ini + 1
    out = np.full((max(n, 0), len(ventana.media)), np.nan)
    if n <= 0:
        return out
    lo = max(ini, h - 1)
    if lo > fin:
        return out
    estados = states_in(ventana.z, h, lo, fin)
    pred = predict(
        K, U, estados, ventana.observado[lo : fin + 1], ventana.media, ventana.desv
    )
    out[lo - ini :] = pred
    return out


def valid_predictions(
    ventana: "Ventana", configs: list[dict], factores: dict[int, "Factorizacion | None"]
) -> list[np.ndarray | None]:
    """Prediccion de cada configuracion en `valid`; `None` si no hay ajuste."""
    ini, fin = ventana.tramos["valid"]
    out: list[np.ndarray | None] = []
    for config in configs:
        factor = factores[config["h"]]
        if factor is None:
            out.append(None)
            continue
        K = operator(factor, config["r"], config["control"])
        U = basis(factor, config["r"])
        out.append(predict_range(ventana, K, U, config["h"], ini, fin))
    return out


def common_rows(preds: list[np.ndarray | None]) -> np.ndarray:
    """Filas con prediccion finita en todas las configuraciones de la ventana.

    La regla estricta de `t` observada depende de `h` (un estado mas largo topa
    mas huecos), asi que sin esto cada configuracion se puntuaria con sus
    propias filas.
    """
    validas = [pred for pred in preds if pred is not None and len(pred)]
    if not validas:
        return np.zeros(0, dtype=bool)
    return np.logical_and.reduce([np.isfinite(pred).all(axis=1) for pred in validas])


def _valid_scores(
    pred: np.ndarray, target: np.ndarray, umbrales: np.ndarray
) -> list[float]:
    """`rmse_pond` por serie; NaN si la celda no tiene filas."""
    return [
        metrics.rmse_pond(target[:, i], pred[:, i], umbrales[i])
        for i in range(target.shape[1])
    ]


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
    K = operator(factor, config["r"], config["control"])
    U = basis(factor, config["r"])
    pred = predict_range(ventana, K, U, config["h"], ini, fin)
    target = ventana.target[ini : fin + 1]
    if filas is not None:
        pred = pred[filas]
        target = target[filas]
    return _valid_scores(pred, target, ventana.umbrales)


def select_config(
    ventanas: list["Ventana"],
    configs: list[dict] | None = None,
    pesos: bool = False,
) -> tuple[dict, list[dict]]:
    """Configuracion de menor media de `rmse_pond` en las `valid`, y el detalle.

    El puntaje junta las celdas (serie, ventana) con filas evaluadas; una celda
    sin filas no entra. Todas las configuraciones de una ventana se puntuan con
    sus filas comunes (prediccion finita en las 48), para comparar sobre el
    mismo conjunto. Una sola configuracion para las 6 series; empate: la
    primera en el orden `h`, `r`, control.
    """
    configs = list(CONFIGS if configs is None else configs)
    valores: list[list[float]] = [[] for _ in configs]
    for ventana in ventanas:
        factores = {
            h: fit_ventana(ventana, h, pesos=pesos) for h in {c["h"] for c in configs}
        }
        preds = valid_predictions(ventana, configs, factores)
        filas = common_rows(preds)
        if not filas.size or not filas.any():
            continue
        ini, fin = ventana.tramos["valid"]
        target = ventana.target[ini : fin + 1][filas]
        for i, pred in enumerate(preds):
            if pred is None:
                continue
            for valor in _valid_scores(pred[filas], target, ventana.umbrales):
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


# --- Repaso y modelo (design 5 y 6) ------------------------------------------
def window_fits(
    ventanas: list["Ventana"], config: dict, pesos: bool = False
) -> dict[str, tuple[np.ndarray, np.ndarray] | None]:
    """`K~` y base reducida de cada ventana; `None` si el train no tiene pares."""
    out: dict[str, tuple[np.ndarray, np.ndarray] | None] = {}
    for ventana in ventanas:
        factor = fit_ventana(ventana, config["h"], pesos=pesos)
        if factor is None:
            out[ventana.nombre] = None
            continue
        out[ventana.nombre] = (
            operator(factor, config["r"], config["control"]),
            basis(factor, config["r"]),
        )
    return out


def repass(
    ventanas: list["Ventana"],
    config: dict,
    pesos: bool = False,
    fits: dict[str, tuple[np.ndarray, np.ndarray] | None] | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """Predicciones de cada ventana con la configuracion elegida.

    Predice `train` y el tramo de validacion de la ventana (`valid` o `test`);
    `ref` lo recorta el runner del bloque `test`.
    """
    fits = window_fits(ventanas, config, pesos) if fits is None else fits
    out: dict[tuple[str, str], np.ndarray] = {}
    for ventana in ventanas:
        tramos = [
            (tramo, rango)
            for tramo, rango in ventana.tramos.items()
            if tramo != "ref"
        ]
        par = fits.get(ventana.nombre)
        for tramo, (ini, fin) in tramos:
            if par is None:
                out[(ventana.nombre, tramo)] = np.full(
                    (fin - ini + 1, len(ventana.media)), np.nan
                )
                continue
            K, U = par
            out[(ventana.nombre, tramo)] = predict_range(
                ventana, K, U, config["h"], ini, fin
            )
    return out


# --- Modos (design 6 y 7) ------------------------------------------------------
def modes_replica(
    ventanas: list["Ventana"],
    fits: dict[str, tuple[np.ndarray, np.ndarray] | None],
    config: dict,
    slugs: tuple[str, ...],
    semilla: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Modos de la replica 0, energia por temporada y operadores por ventana."""
    filas_modos: list[pd.DataFrame] = []
    filas_temporada: list[pd.DataFrame] = []
    operadores: dict[str, np.ndarray] = {}
    for ventana in ventanas:
        par = fits.get(ventana.nombre)
        if par is None or par[0].shape[0] == 0:
            continue
        K, U = par
        lambdas, vectores = np.linalg.eig(K)
        filas_modos.append(
            modos.mode_rows(
                ventana.nombre,
                lambdas,
                U @ vectores,
                slugs,
                semilla=semilla,
                replica=0,
            )
        )
        pares = train_pairs(ventana, config["h"])
        horario = ventana.index[pares.pos - 1]
        amplitud = modos.amplitudes(vectores, pares.x0 @ U)
        filas_temporada.append(
            modos.season_rows(
                ventana.nombre,
                lambdas,
                amplitud,
                modos.gec_flags(horario),
                semilla=semilla,
                replica=0,
            )
        )
        operadores[f"{ventana.nombre}_K"] = K
        operadores[f"{ventana.nombre}_U"] = U
        operadores[f"{ventana.nombre}_media"] = np.asarray(ventana.media)
        operadores[f"{ventana.nombre}_desv"] = np.asarray(ventana.desv)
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
    pares del `train` y reajusta. Los operadores de las replicas no se guardan.
    """
    if n_boot <= 0:
        return modos.empty_mode_rows(slugs)
    filas: list[pd.DataFrame] = []
    for ventana in ventanas:
        if ventana.nombre not in BOOT_WINDOWS:
            continue
        pares = train_pairs(ventana, config["h"], pesos=pesos)
        if not len(pares):
            continue
        for replica, indices in enumerate(
            modos.bootstrap_indices(pares.pos, n_boot, boot_seed), start=1
        ):
            factor = factorize(
                pares.x0[indices],
                pares.x1[indices],
                pares.w[indices] if pesos else None,
            )
            K = operator(factor, config["r"], config["control"])
            if K.shape[0] == 0:
                continue
            lambdas, vectores = np.linalg.eig(K)
            filas.append(
                modos.mode_rows(
                    ventana.nombre,
                    lambdas,
                    basis(factor, config["r"]) @ vectores,
                    slugs,
                    semilla=semilla,
                    replica=replica,
                )
            )
    return (
        pd.concat(filas, ignore_index=True)
        if filas
        else modos.empty_mode_rows(slugs)
    )


def model(
    frame, params: dict
) -> tuple[dict[str, dict[tuple[str, str], pd.Series]], dict]:
    """Run multiserie `zona`: busqueda, repaso y predicciones por serie.

    Importa `zona_frame` dentro de la funcion: `config` importa este modulo y
    `zona_frame` importa `config`.
    """
    from .zona_frame import ventana_data

    nombres = [*partition.windows(), partition.TEST_WINDOW]
    ventanas = [ventana_data(frame, nombre) for nombre in nombres]
    pesos = bool(params.get("pesos", False))
    semilla = int(params.get("seed", 0))
    n_boot = int(params.get("n_boot", 0))

    # La busqueda elige una sola configuracion con las 36 ventanas `valid`.
    elegida, rows = select_config(ventanas[:-1], pesos=pesos)
    fits = window_fits(ventanas, elegida, pesos=pesos)
    arrays = repass(ventanas, elegida, pesos=pesos, fits=fits)
    modos_rows, temporada, operadores = modes_replica(
        ventanas, fits, elegida, frame.slugs, semilla=semilla
    )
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

    predicciones: dict[str, dict[tuple[str, str], pd.Series]] = {
        slug: {} for slug in frame.slugs
    }
    for ventana in ventanas:
        for tramo in [t for t in ventana.tramos if t != "ref"]:
            ini, fin = ventana.tramos[tramo]
            index = ventana.index[ini : fin + 1]
            valores = arrays[(ventana.nombre, tramo)]
            for i, slug in enumerate(frame.slugs):
                predicciones[slug][(ventana.nombre, tramo)] = pd.Series(
                    valores[:, i], index=index, name="y_pred"
                )

    diagnostic = {
        "configs": rows,
        "elegida": elegida,
        "pesos": pesos,
        "n_boot": n_boot,
        "boot_seed": int(params.get("boot_seed", 0)),
        "modos": modos_rows,
        "temporada": temporada,
        "operadores": operadores,
    }
    return predicciones, diagnostic
