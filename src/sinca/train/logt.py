"""Vuelta a ug/m3 de las predicciones en escala log (design 3 y 4, D51).

El modelo log rosado entrega, por fila `t` usable, los 24 pasos `x[t, k, s]`
desnormalizados en escala `log1p` (con NaN en las filas que antes daban NaN).
`finalizar` promedia **despues** del `expm1`, recorta cada paso a su `tope` y,
si se pide, suma `sigma2[k, s] / 2` antes de volver (correccion de sesgo).

`sigma2_residuos` mide la varianza (ddof = 0, centrada) de los residuos en log
del `train` de una ventana, por serie y paso, con la mascara de la prediccion.
Es dentro de muestra: no ve `valid` ni test. Las celdas con menos de
`MIN_RESIDUOS` filas quedan en 0 y se listan en `sin_corregir`.

Numpy puro: sin `pandas` ni `torch`.
"""
from __future__ import annotations

import numpy as np

# Una celda de `sigma2` con menos residuos que esto queda sin corregir.
MIN_RESIDUOS = 30


def finalizar(
    x: np.ndarray, tope: np.ndarray, sigma2: np.ndarray | None = None
) -> np.ndarray:
    """Prediccion `(filas, series)` en ug/m3 desde los pasos en log.

    `y[t, s] = mean_k expm1(min(x[t, k, s] + sigma2[k, s] / 2, tope[s]))`, con
    `sigma2 = 0` si no se pasa. El promedio es de los `expm1` de cada paso; una
    fila con algun paso no finito queda en NaN.
    """
    x = np.asarray(x, dtype=float)
    tope = np.asarray(tope, dtype=float)
    correccion = 0.0 if sigma2 is None else np.asarray(sigma2, dtype=float) / 2.0
    pasos = x + (correccion[None, :, :] if np.ndim(correccion) else correccion)
    return np.mean(np.expm1(np.minimum(pasos, tope[None, None, :])), axis=1)


def recortes(
    x: np.ndarray, tope: np.ndarray, sigma2: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Pasos finitos y pasos recortados por el tope, por serie.

    Cuenta con la salida que corresponda a `sigma2` (sin correccion si es
    `None`). Devuelve `(pasos, recortados)`, dos arreglos de largo `series`.
    """
    x = np.asarray(x, dtype=float)
    tope = np.asarray(tope, dtype=float)
    correccion = 0.0 if sigma2 is None else np.asarray(sigma2, dtype=float) / 2.0
    ajustado = x + (
        correccion[None, :, :] if np.ndim(correccion) else correccion
    )
    finitos = np.isfinite(x)
    pasos = finitos.sum(axis=(0, 1)).astype(int)
    recortados = (finitos & (ajustado > tope[None, None, :])).sum(axis=(0, 1))
    return pasos, recortados.astype(int)


def sigma2_residuos(
    x: np.ndarray,
    raw: np.ndarray,
    observado: np.ndarray,
    ini_train: int,
    fin_train: int,
    lo: int,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]:
    """Varianza de los residuos en log del `train`, por paso y serie.

    `x` `(filas, pasos, series)` cubre las posiciones `lo, lo+1, ...` de la
    grilla y `raw`/`observado` la grilla completa en ug/m3. Solo cuentan las
    filas `t` del tramo `train` (posicion `lo + i`), con `x` finito, `t + k`
    dentro del `train` y `observado[t + k, s]`. El residuo es
    `log1p(raw[t + k, s]) - x[i, k - 1, s]`.

    Devuelve `(sigma2, n, sin_corregir)`: `sigma2` `(pasos, series)` centrada y
    con ddof = 0, `n` `(pasos, series)` y las celdas `(paso, serie)` con menos
    de `MIN_RESIDUOS` filas, que quedan en 0. `paso` va de 1 a `pasos`.
    """
    x = np.asarray(x, dtype=float)
    raw = np.asarray(raw, dtype=float)
    observado = np.asarray(observado, dtype=bool)
    if x.ndim != 3:
        raise ValueError("x debe ser (filas, pasos, series)")
    filas, pasos, series = x.shape
    t = np.arange(lo, lo + filas)
    sigma2 = np.zeros((pasos, series), dtype=float)
    n = np.zeros((pasos, series), dtype=int)
    sin_corregir: list[tuple[int, int]] = []

    for k in range(1, pasos + 1):
        en_train = (t >= ini_train) & (t + k <= fin_train)
        if not en_train.any():
            continue
        idx = np.where(en_train)[0]
        objetivo = raw[t[idx] + k]
        obs = observado[t[idx] + k]
        for s in range(series):
            residuo = np.log1p(objetivo[:, s]) - x[idx, k - 1, s]
            valido = obs[:, s] & np.isfinite(residuo) & np.isfinite(objetivo[:, s])
            cuenta = int(valido.sum())
            n[k - 1, s] = cuenta
            if cuenta >= MIN_RESIDUOS:
                sigma2[k - 1, s] = float(np.var(residuo[valido], ddof=0))
            else:
                sin_corregir.append((k, s))
    return sigma2, n, sin_corregir
