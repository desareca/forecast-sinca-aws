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
B_MIN_V241 = 1.0
B_MAX_V241 = 2.0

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


# --- V2+V4+V1 (Grupo 2, design 1 y 6) ----------------------------------------
def media_movil_24h(raw) -> np.ndarray:
    """Media movil de 24 h por serie (`rolling(24, min_periods=1)`), como V4."""
    raw = np.asarray(raw, dtype=float)
    out = np.empty_like(raw, dtype=float)
    for s in range(raw.shape[1]):
        out[:, s] = (
            pd.Series(raw[:, s]).rolling(HORIZONTE, min_periods=1).mean().to_numpy()
        )
    return out


def exceso_v241(x_t, umbral) -> np.ndarray:
    """`max(0, x_t - k)` con `x_t` no finita tomada como 0 (como V4)."""
    x = np.asarray(x_t, dtype=float)
    xv = np.where(np.isfinite(x), x, 0.0)
    return np.maximum(0.0, xv - np.asarray(umbral, dtype=float))


def _nnls_3(design: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Minimos cuadrados `theta >= 0` para 3 columnas (enumerando caras)."""
    p = design.shape[1]
    if design.shape[0] == 0:
        return np.zeros(p, dtype=float)
    mejor = np.zeros(p, dtype=float)
    mejor_sse = float(np.sum(rhs * rhs))
    for mask in range(1, 1 << p):
        cols = [j for j in range(p) if mask & (1 << j)]
        x = design[:, cols]
        try:
            sol = np.linalg.lstsq(x, rhs, rcond=None)[0]
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(sol)) or np.any(sol < -1e-9):
            continue
        sol = np.maximum(sol, 0.0)
        theta = np.zeros(p, dtype=float)
        theta[cols] = sol
        resid = design @ theta - rhs
        sse = float(np.sum(resid * resid))
        if sse < mejor_sse - 1e-15:
            mejor = theta
            mejor_sse = sse
    return mejor


def ajustar_v241(
    y,
    yhat,
    x_t,
    umbral,
    mask_gec,
    alpha: float = ALPHA,
) -> tuple[float, float, float]:
    """`(a, b, c)` de V2+V4+V1 por NNLS con `a <= 0`, `b >= 1`, `c >= 0`.

    `y_cal = yhat + g * (a + (b - 1)*yhat + c*max(0, x_t - k))`; solo las
    filas con `g = 1` (GEC) entran al ajuste. Se reparametriza
    `x = -a >= 0`, `yv = b - 1 >= 0`, `z = c >= 0`. Sin filas finitas en GEC
    devuelve identidad `(0, 1, 0)`.
    """
    y = np.asarray(y, dtype=float).reshape(-1)
    yhat = np.asarray(yhat, dtype=float).reshape(-1)
    x_t = np.asarray(x_t, dtype=float).reshape(-1)
    if not (y.shape == yhat.shape == x_t.shape):
        raise ValueError("y, yhat y x_t deben tener el mismo largo")
    umbral = np.broadcast_to(np.asarray(umbral, dtype=float), y.shape)
    mask_gec = np.broadcast_to(np.asarray(mask_gec, dtype=bool), y.shape)
    ok = np.isfinite(y) & np.isfinite(yhat) & mask_gec
    if not ok.any():
        return 0.0, 1.0, 0.0
    yk = y[ok]
    xk = yhat[ok]
    uk = umbral[ok]
    zk = exceso_v241(x_t[ok], uk)
    w = pesos(yk, uk, alpha)
    raiz = np.sqrt(w)
    # theta = (x=-a, yv=b-1, z=c); residuo = (y - yhat) - g*(-x + yv*yhat + z*z)
    design = np.column_stack([-np.ones_like(xk), xk, zk]) * raiz[:, None]
    rhs = (yk - xk) * raiz
    theta = _nnls_3(design, rhs)
    if not np.all(np.isfinite(theta)):
        return 0.0, 1.0, 0.0
    a = -float(theta[0])
    b = 1.0 + float(theta[1])
    c = float(theta[2])
    return float(min(a, 0.0)), float(max(b, 1.0)), float(max(c, 0.0))


def aplicar_v241(
    yhat,
    x_t,
    umbral,
    mask_gec,
    a: float,
    b: float,
    c: float,
) -> np.ndarray:
    """Aplica `yhat + g*(a + (b-1)*yhat + c*max(0, x_t - k))` (design 6)."""
    yhat = np.asarray(yhat, dtype=float)
    x_t = np.asarray(x_t, dtype=float)
    umbral = np.broadcast_to(np.asarray(umbral, dtype=float), yhat.shape)
    g = np.broadcast_to(np.asarray(mask_gec, dtype=bool), yhat.shape)
    z = exceso_v241(x_t, umbral)
    corr = float(a) + (float(b) - 1.0) * yhat + float(c) * z
    return yhat + np.where(g, corr, 0.0)


def actualizar_v241(
    vigente,
    ajustado,
    epoca: int,
    n_inicial: int = EPOCAS_IDENTIDAD,
    rho: float = RHO,
    b_min: float = B_MIN_V241,
    b_max: float = B_MAX_V241,
) -> tuple:
    """Actualizacion suave de `(a, b, c)` por epoca (design 7).

    Las primeras `n_inicial` epocas dejan `(0, 1, 0)`; despues mezcla
    componente a componente y conserva `a <= 0`, `b` en `[b_min, b_max]`
    (minimo 1), `c >= 0`. Acepta escalares o vectores por serie.
    """
    a_prev, b_prev, c_prev = (np.asarray(x, dtype=float) for x in vigente)
    a_aj, b_aj, c_aj = (np.asarray(x, dtype=float) for x in ajustado)
    if int(epoca) <= int(n_inicial):
        if a_prev.ndim == 0:
            return 0.0, 1.0, 0.0
        return (
            np.zeros_like(a_prev),
            np.ones_like(b_prev),
            np.zeros_like(c_prev),
        )
    a = np.minimum((1.0 - rho) * a_prev + rho * a_aj, 0.0)
    b = np.clip((1.0 - rho) * b_prev + rho * b_aj, float(b_min), float(b_max))
    c = np.maximum((1.0 - rho) * c_prev + rho * c_aj, 0.0)
    if a.ndim == 0:
        return float(a), float(b), float(c)
    return a, b, c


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
        "bloques": [
            {"inicio": local[b_ini].isoformat(), "fin": local[b_fin].isoformat()}
            for b_ini, b_fin in rangos
        ],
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


def doc_bloques(ventanas, h: int) -> dict:
    """Documento de `zona/bloques.json` (design 1): `{h, ventanas: {nombre: registro}}`.

    `ventanas` es una lista de `zona_frame.Ventana`; cada registro trae las
    fechas de sus bloques (`bloques`) y el conteo de pares y filas.
    """
    return {
        "h": int(h),
        "ventanas": {
            ventana.nombre: bloques(ventana, h).registro for ventana in ventanas
        },
    }
