"""Calibracion local de la salida `y = a + b*yhat` (D65, design 1 y 2).

Modulo puro (numpy y pandas, sin `torch`): pesos ponderados por episodio,
formula cerrada por serie, salida no negativa, actualizacion suave por epoca
y bloques de 2 semanas apartados del train cada ciclo de 14 semanas.

Los pesos usan `alpha = 0.02` (constante propia, no la de `metrics`).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Constantes de la calibracion (design 1 y 2).
ALPHA = 0.02
EPOCAS_IDENTIDAD = 3
RHO = 0.3
B_MIN = 0.5
B_MAX = 2.0

# Bloques apartados: semanas de 168 h desde el inicio del train; la semana `i`
# es bloque si `i % 14` esta en {6, 7} (2 semanas por ciclo, ~14 %).
SEMANA = 168
CICLO_SEMANAS = 14
SEMANAS_BLOQUE = (6, 7)
HORIZONTE = 24


# --- Formula de calibracion (design 1) ---------------------------------------
def pesos(y, umbral, alpha: float = ALPHA) -> np.ndarray:
    """Peso de cada fila: `1 + alpha * max(0, y - umbral)`."""
    y = np.asarray(y, dtype=float)
    return 1.0 + float(alpha) * np.maximum(0.0, y - np.asarray(umbral, dtype=float))


def ajustar(y, yhat, umbral, alpha: float = ALPHA) -> tuple[float, float]:
    """`(a, b)` de minimos cuadrados ponderados por serie (formula cerrada).

    Ignora las filas con `y` o `yhat` no finitos. Sin filas finitas, o con
    `yhat` constante, devuelve `(0, 1)`.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    yhat = np.asarray(yhat, dtype=float).reshape(-1)
    if y.shape != yhat.shape:
        raise ValueError("y y yhat deben tener el mismo largo")
    umbral = np.broadcast_to(np.asarray(umbral, dtype=float), y.shape)
    ok = np.isfinite(y) & np.isfinite(yhat)
    if not ok.any():
        return 0.0, 1.0
    y_ok = y[ok]
    yhat_ok = yhat[ok]
    w = pesos(y_ok, umbral[ok], alpha)
    suma = float(np.sum(w))
    if not np.isfinite(suma) or suma <= 0:
        return 0.0, 1.0
    yw = float(np.sum(w * y_ok) / suma)
    yhatw = float(np.sum(w * yhat_ok) / suma)
    dy = yhat_ok - yhatw
    den = float(np.sum(w * dy * dy))
    if not np.isfinite(den) or den <= 0:
        return 0.0, 1.0
    b = float(np.sum(w * dy * (y_ok - yw)) / den)
    a = yw - b * yhatw
    if not (np.isfinite(a) and np.isfinite(b)):
        return 0.0, 1.0
    return float(a), float(b)


def aplicar(yhat, a: float, b: float) -> np.ndarray:
    """Salida calibrada `max(0, a + b*yhat)` (los NaN se conservan)."""
    yhat = np.asarray(yhat, dtype=float)
    return np.maximum(0.0, float(a) + float(b) * yhat)


COLUMNAS_BLOQUES = (
    "ventana",
    "semilla",
    "serie",
    "timestamp",
    "y_true",
    "y_pred",
)


def filas_bloques_predicciones(
    ventana_nombre, semilla, timestamps, y, yhat, slugs
):
    """Filas largas de los bloques: ventana, semilla, serie, timestamp, y_true, y_pred."""
    import pandas as pd

    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    index = pd.DatetimeIndex(timestamps)
    partes = []
    for s, slug in enumerate(list(slugs)[: y.shape[1]]):
        ok = np.isfinite(y[:, s]) & np.isfinite(yhat[:, s])
        if not ok.any():
            continue
        partes.append(
            pd.DataFrame(
                {
                    "ventana": str(ventana_nombre),
                    "semilla": int(semilla),
                    "serie": str(slug),
                    "timestamp": index[ok],
                    "y_true": y[ok, s],
                    "y_pred": yhat[ok, s],
                }
            )
        )
    if not partes:
        return pd.DataFrame(columns=list(COLUMNAS_BLOQUES))
    return pd.concat(partes, ignore_index=True)


def actualizar(
    ab_vigente,
    ab_ajustado,
    epoca: int,
    n_inicial: int = EPOCAS_IDENTIDAD,
    rho: float = RHO,
    b_min: float = B_MIN,
    b_max: float = B_MAX,
) -> tuple[float, float]:
    """Actualizacion suave y acotada del par `(a, b)` por epoca.

    Las primeras `n_inicial` epocas (1..3) dejan `(0, 1)`; despues mezcla
    `x <- (1-rho)*x + rho*x_ajustado` y acota `b` a `[b_min, b_max]`.
    """
    if int(epoca) <= int(n_inicial):
        return 0.0, 1.0
    a_prev, b_prev = ab_vigente
    a_aj, b_aj = ab_ajustado
    a = (1.0 - rho) * float(a_prev) + rho * float(a_aj)
    b = (1.0 - rho) * float(b_prev) + rho * float(b_aj)
    b = min(max(b, float(b_min)), float(b_max))
    return float(a), float(b)


# --- Bloques apartados (design 2) --------------------------------------------
@dataclass
class Bloques:
    """Bloques de 2 semanas apartados del train de una ventana.

    `rangos` son `[ini, fin]` inclusivos en posiciones de la grilla.
    `entrenamiento` es la mascara por posicion base del par (`t`): `True` si el
    par puede entrar al ajuste de la red (`[t-h+1, t+24]` no cruza un bloque).
    `calibracion` es la mascara de filas de calibracion (`t` en bloque con
    estado completo). `registro` trae el % de pares de train perdidos, las
    filas de calibracion y los dias con episodio por serie en los bloques.
    """

    rangos: list[tuple[int, int]]
    entrenamiento: np.ndarray
    calibracion: np.ndarray
    registro: dict

    def mascara_pares(self, pos) -> np.ndarray:
        """Mascara sobre posiciones de par (`pos = t + 1`) sin cruzar un bloque."""
        pos = np.asarray(pos, dtype=int)
        return self.entrenamiento[pos - 1]


def bloques(ventana, h: int) -> Bloques:
    """Aparta los bloques del `train` de la ventana y arma mascaras y registro.

    `ventana` es una `zona_frame.Ventana`: el train va de `tramos["train"]`;
    las semanas son de 168 h contadas desde su inicio y se aparta la semana
    `i` si `i % 14` esta en {6, 7}. Los pares con base `t` cuyo recorrido
    `[t-h+1, t+24]` cruza un bloque quedan fuera del ajuste.
    """
    from . import config, dmdc, partition

    n = len(ventana.index)
    ini, fin = ventana.tramos["train"]
    entrenamiento = np.ones(n, dtype=bool)
    calibracion = np.zeros(n, dtype=bool)
    en_bloque = np.zeros(n, dtype=bool)
    rangos: list[tuple[int, int]] = []

    i = 0
    while ini + i * SEMANA <= fin:
        inicio = ini + i * SEMANA
        if i % CICLO_SEMANAS in SEMANAS_BLOQUE:
            final = min(ini + (i + 1) * SEMANA - 1, fin)
            if rangos and rangos[-1][1] + 1 == inicio:
                rangos[-1] = (rangos[-1][0], final)
            else:
                rangos.append((inicio, final))
        i += 1

    for b_ini, b_fin in rangos:
        en_bloque[b_ini : b_fin + 1] = True
        excl_ini = max(b_ini - HORIZONTE, 0)
        excl_fin = min(b_fin + h - 1, n - 1)
        entrenamiento[excl_ini : excl_fin + 1] = False
        cal_ini = max(b_ini, h - 1)
        if cal_ini <= b_fin:
            calibracion[cal_ini : b_fin + 1] = True

    pares = dmdc.train_pairs(ventana, h)
    base = np.asarray(pares.pos, dtype=int) - 1
    total = int(len(pares))
    perdidos = int(np.sum(~entrenamiento[base])) if total else 0
    pct = 100.0 * perdidos / total if total else 0.0

    target = np.asarray(ventana.target, dtype=float)
    umbrales = np.asarray(ventana.umbrales, dtype=float)
    slugs = list(config.ALL_SERIES)
    local = ventana.index
    if getattr(local, "tz", None) is not None:
        local = local.tz_convert(partition.TZ)
    fechas = np.asarray(pd.DatetimeIndex(local).date)
    filas_calibracion: dict[str, int] = {}
    dias_episodio: dict[str, int] = {}
    for s in range(target.shape[1]):
        nombre = slugs[s] if s < len(slugs) else str(s)
        col = target[:, s]
        filas_calibracion[nombre] = int(np.sum(calibracion & np.isfinite(col)))
        episodio = en_bloque & np.isfinite(col) & (col > umbrales[s])
        dias_episodio[nombre] = int(len(set(fechas[episodio].tolist())))

    registro = {
        "pares_train": total,
        "pares_perdidos": perdidos,
        "pares_perdidos_pct": float(pct),
        "filas_calibracion": filas_calibracion,
        "dias_episodio": dias_episodio,
    }
    return Bloques(
        rangos=rangos,
        entrenamiento=entrenamiento,
        calibracion=calibracion,
        registro=registro,
    )
