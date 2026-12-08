"""Modos del DMD: bandas, modo elegido y energía (design 3-5, D34/D35).

Puro y sin streamlit. Entra `modos.parquet` (una fila por modo y ventana) y
`modos_temporada.parquet`; sale lo que grafican las páginas y la pestaña DMD.

Bandas por ángulo de `lambda` (Im >= 0, D34): período `2*pi/|angulo|`. Diario
22-26 h, semidiario 11-13 h, lento `> 72 h` o `lambda` real positivo; lo demás,
"otras". Un `lambda` real negativo (ángulo `pi`, período 2 h) es "otras". El
número de modo es un orden dentro de la banda, por `|lambda|` descendente.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ...train import modos as train_modos
from ...train import partition

DIARIO = "diario"
SEMIDIARIO = "semidiario"
LENTO = "lento"
OTRAS = "otras"
BANDAS: tuple[str, ...] = (DIARIO, SEMIDIARIO, LENTO, OTRAS)

DIARIO_RANGO = (22.0, 26.0)
SEMIDIARIO_RANGO = (11.0, 13.0)
LENTO_MIN = 72.0


# --- Bandas (design 3) --------------------------------------------------------
def periodos(lambda_re, lambda_im) -> np.ndarray:
    """`2*pi/|angulo|`; infinito en un `lambda` real positivo."""
    re = np.asarray(lambda_re, dtype=float)
    im = np.asarray(lambda_im, dtype=float)
    angulo = np.abs(np.arctan2(im, re))
    with np.errstate(divide="ignore"):
        periodo = np.where(angulo == 0.0, np.inf, 2.0 * np.pi / angulo)
    return periodo


def bandas(lambda_re, lambda_im) -> np.ndarray:
    """Banda de cada `lambda`, vectorizado."""
    periodo = periodos(lambda_re, lambda_im)
    out = np.full(periodo.shape, OTRAS, dtype=object)
    out[periodo > LENTO_MIN] = LENTO
    out[(periodo >= DIARIO_RANGO[0]) & (periodo <= DIARIO_RANGO[1])] = DIARIO
    out[(periodo >= SEMIDIARIO_RANGO[0]) & (periodo <= SEMIDIARIO_RANGO[1])] = (
        SEMIDIARIO
    )
    return out


def banda(lambda_re: float, lambda_im: float) -> str:
    """Banda de un solo `lambda`."""
    return str(bandas(np.array([lambda_re]), np.array([lambda_im]))[0])


def con_banda(frame: pd.DataFrame) -> pd.DataFrame:
    """Copia del frame con la banda y la marca de inestabilidad (`|lambda| > 1`)."""
    out = frame.copy()
    out["banda"] = bandas(out["lambda_re"], out["lambda_im"])
    out["inestable"] = out["modulo"] > 1.0
    return out


def de_ventana(frame: pd.DataFrame, ventana: str, replica: int = 0) -> pd.DataFrame:
    """Modos de una ventana y réplica."""
    filtro = (frame["ventana"] == ventana) & (frame["replica"] == replica)
    return frame[filtro].reset_index(drop=True)


def ventanas(frame: pd.DataFrame) -> list[str]:
    """Ventanas presentes, en el orden de la partición (valid y después test)."""
    presentes = {str(name) for name in pd.unique(frame["ventana"])}
    orden = [*partition.windows(), partition.TEST_WINDOW]
    return [name for name in orden if name in presentes]


# Ventanas con réplicas del bootstrap (design 3, D31).
BOOTSTRAP_VENTANAS: tuple[str, ...] = (
    "2023-01",
    "2025-01",
    partition.TEST_WINDOW,
)


def replicas(frame: pd.DataFrame, ventana: str) -> pd.DataFrame:
    """Modos de las réplicas del bootstrap en una ventana, con banda.

    Solo las ventanas de `BOOTSTRAP_VENTANAS`; en las demás, vacío.
    """
    if ventana not in BOOTSTRAP_VENTANAS:
        return con_banda(frame.iloc[0:0])
    filtro = (frame["ventana"] == ventana) & (frame["replica"] > 0)
    return con_banda(frame[filtro].reset_index(drop=True))


def modos_banda(frame: pd.DataFrame, nombre: str) -> pd.DataFrame:
    """Modos de una banda, solo Im >= 0 (el conjugado no se cuenta dos veces)."""
    trabajo = con_banda(frame)
    trabajo = trabajo[(trabajo["banda"] == nombre) & (trabajo["lambda_im"] >= 0)]
    return trabajo.sort_values("modulo", ascending=False, kind="stable").reset_index(
        drop=True
    )


def modo_banda(
    frame: pd.DataFrame, nombre: str, posicion: int = 1
) -> pd.Series | None:
    """El modo `posicion` (1-based) de la banda, o `None` si no hay."""
    trabajo = modos_banda(frame, nombre)
    if posicion < 1 or len(trabajo) < posicion:
        return None
    return trabajo.iloc[posicion - 1]


def cuantos_modos(frame: pd.DataFrame, banda: str) -> int:
    """Cuántos modos trae la banda, como máximo, en las ventanas del ajuste."""
    ajuste = frame[frame["replica"] == 0]
    cuenta = 0
    for ventana in ventanas(ajuste):
        fila = ajuste[ajuste["ventana"] == ventana]
        cuenta = max(cuenta, len(modos_banda(fila, banda)))
    return max(cuenta, 1)


# Peso por serie del modo elegido: `peso_<slug>` que ya trae `modos.parquet`.
PESO_PREFIX = "peso_"
PESOS_COLUMNS: tuple[str, ...] = ("serie", "peso")


def pesos_modo(
    frame: pd.DataFrame, ventana: str, nombre: str, posicion: int = 1
) -> pd.DataFrame:
    """Peso de cada serie en el modo `posicion` de la banda, en una ventana.

    Lee las columnas `peso_<slug>` (no recalcula `Phi`); vacío si el modo no
    está o el parquet no trae pesos.
    """
    fila = modo_banda(de_ventana(frame, ventana), nombre, posicion)
    columnas = [name for name in frame.columns if str(name).startswith(PESO_PREFIX)]
    if fila is None or not columnas:
        return pd.DataFrame(columns=list(PESOS_COLUMNS))
    return pd.DataFrame(
        {
            "serie": [str(name)[len(PESO_PREFIX):] for name in columnas],
            "peso": [float(fila[name]) for name in columnas],
        }
    )


# --- Condición de la matriz de modos (design 4, D35) ---------------------------
def condicion(K: np.ndarray) -> float:
    """Número de condición de `W`, con las columnas ordenadas como `modos.parquet`.

    `W` no se guarda: se rehace con `eig(K)`; el orden de columnas es el de
    `train.modos.ordered_indices`, que es el `k` del contrato.
    """
    valores, vectores = np.linalg.eig(np.asarray(K, dtype=float))
    orden = train_modos.ordered_indices(valores)
    with np.errstate(all="ignore"):
        return float(np.linalg.cond(vectores[:, orden]))


# --- Forma de los modos entre ventanas (I2) -----------------------------------
def formas_complejas(K: np.ndarray, U: np.ndarray) -> np.ndarray:
    """`Phi = U W` con las columnas en el orden de `modos.parquet` (`k`)."""
    valores, vectores = np.linalg.eig(np.asarray(K, dtype=float))
    orden = train_modos.ordered_indices(valores)
    return np.asarray(U, dtype=complex) @ vectores[:, orden]


def similitud_forma(a: np.ndarray, b: np.ndarray) -> float:
    """Similitud de forma entre dos modos: `|<a, b>| / (|a| |b|)`, en 0–1.

    Independiente de la escala y del signo; NaN si algún modo es nulo.
    """
    a = np.asarray(a).ravel()
    b = np.asarray(b).ravel()
    norma = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norma == 0.0:
        return float("nan")
    return float(abs(np.vdot(a, b)) / norma)


SIMILITUD_COLUMNS: tuple[str, ...] = ("ventana", "similitud")


def similitudes(
    frame: pd.DataFrame,
    formas: dict[str, np.ndarray],
    nombre: str,
    posicion: int = 1,
) -> pd.DataFrame:
    """Similitud del modo elegido con su ventana anterior, una fila por ventana.

    `formas` trae `Phi` por ventana (columnas en el orden `k`). La primera
    ventana y las que no traen el modo quedan en NaN; la comparación es contra
    la ventana inmediatamente anterior, así que un hueco también la deja en NaN.
    """
    nan = float("nan")
    filas: list[dict] = []
    anterior: np.ndarray | None = None
    for ventana in ventanas(frame):
        base = frame[(frame["ventana"] == ventana) & (frame["replica"] == 0)]
        fila = modo_banda(base, nombre, posicion)
        actual = None
        if fila is not None and ventana in formas:
            phi = np.asarray(formas[ventana])
            k = int(fila["k"])
            if 0 <= k < phi.shape[1]:
                actual = phi[:, k]
        valor = (
            nan
            if anterior is None or actual is None
            else similitud_forma(anterior, actual)
        )
        filas.append({"ventana": ventana, "similitud": valor})
        anterior = actual
    return pd.DataFrame(filas, columns=list(SIMILITUD_COLUMNS))


# --- Energía (design 5, D35) ---------------------------------------------------
def gec_resto(
    temporada: pd.DataFrame, ventana: str, k: int
) -> tuple[float, float] | None:
    """Energía media del modo `k` en la ventana GEC y en el resto; `None` sin fila."""
    filas = temporada[
        (temporada["ventana"] == ventana)
        & (temporada["replica"] == 0)
        & (temporada["k"].astype(int) == int(k))
    ]
    if not len(filas):
        return None
    fila = filas.iloc[0]
    return float(fila["energia_gec"]), float(fila["energia_resto"])


def reparto(frame: pd.DataFrame, temporada: pd.DataFrame, ventana: str) -> pd.DataFrame:
    """Reparto de energía por banda (%), con las cuatro bandas y suma 100.

    Solo modos con Im >= 0 (D34); la energía de cada modo es `energia_gec +
    energia_resto` de `modos_temporada` (reparto relativo, sin ponderar horas).
    """
    modos_v = de_ventana(frame, ventana)
    modos_v = con_banda(modos_v[modos_v["lambda_im"] >= 0])
    temp = temporada[
        (temporada["ventana"] == ventana) & (temporada["replica"] == 0)
    ]
    energia = (temp["energia_gec"].astype(float) + temp["energia_resto"].astype(float))
    mapa = {
        int(k): float(valor) for k, valor in zip(temp["k"], energia) if not pd.isna(valor)
    }
    modos_v = modos_v.assign(
        energia=[mapa.get(int(k), 0.0) for k in modos_v["k"]]
    )
    total = float(modos_v["energia"].sum())
    suma = modos_v.groupby("banda")["energia"].sum()
    rows = [
        {
            "banda": nombre,
            "energia": float(suma.get(nombre, 0.0)),
            "pct": 100.0 * float(suma.get(nombre, 0.0)) / total if total > 0 else 0.0,
        }
        for nombre in BANDAS
    ]
    return pd.DataFrame(rows, columns=["banda", "energia", "pct"])


ENERGIA_COLUMNS: tuple[str, ...] = (
    "ventana",
    "k",
    "gec",
    "resto",
    "total",
    "pct_gec",
)


def energia_modo(
    frame: pd.DataFrame, temporada: pd.DataFrame, nombre: str, posicion: int = 1
) -> pd.DataFrame:
    """GEC y resto del modo `posicion` de la banda, una fila por ventana."""
    filas: list[dict] = []
    for ventana in ventanas(frame):
        base = frame[(frame["ventana"] == ventana) & (frame["replica"] == 0)]
        fila = modo_banda(base, nombre, posicion)
        if fila is None:
            continue
        valores = gec_resto(temporada, ventana, int(fila["k"]))
        if valores is None:
            continue
        gec, resto = valores
        total = gec + resto
        filas.append(
            {
                "ventana": ventana,
                "k": int(fila["k"]),
                "gec": gec,
                "resto": resto,
                "total": total,
                "pct_gec": 100.0 * gec / total if total > 0 else float("nan"),
            }
        )
    return pd.DataFrame(filas, columns=list(ENERGIA_COLUMNS))


REPARTO_COLUMNS: tuple[str, ...] = ("ventana", "banda", "pct")


def reparto_ventanas(frame: pd.DataFrame, temporada: pd.DataFrame) -> pd.DataFrame:
    """Reparto de energía por banda (%) en cada ventana, en formato largo."""
    partes = [
        reparto(frame, temporada, ventana)[["banda", "pct"]].assign(ventana=ventana)
        for ventana in ventanas(frame)
    ]
    if not partes:
        return pd.DataFrame(columns=list(REPARTO_COLUMNS))
    return pd.concat(partes, ignore_index=True)[list(REPARTO_COLUMNS)]


# --- Bootstrap (design 3) -----------------------------------------------------
@dataclass(frozen=True)
class Intervalo:
    """Banda p5-p95; NaN si no hay réplicas."""

    bajo: float
    alto: float


@dataclass(frozen=True)
class Bootstrap:
    """p5-p95 del modo elegido en las réplicas y cuántas lo traen."""

    modulo: Intervalo
    periodo: Intervalo
    n: int


def _intervalo(valores: list[float]) -> Intervalo:
    if not valores:
        return Intervalo(float("nan"), float("nan"))
    bajo, alto = np.nanpercentile(np.asarray(valores, dtype=float), [5.0, 95.0])
    return Intervalo(float(bajo), float(alto))


def bootstrap(
    frame: pd.DataFrame, nombre: str, posicion: int = 1
) -> Bootstrap:
    """p5-p95 del modo `posicion` de la banda en las réplicas 1..N.

    Se aplica la misma regla a cada réplica; las que no traen ese modo se
    omiten y `n` cuenta las que sí.
    """
    modulos: list[float] = []
    periodos: list[float] = []
    replicas = sorted(int(r) for r in pd.unique(frame["replica"]) if int(r) > 0)
    for replica in replicas:
        fila = modo_banda(frame[frame["replica"] == replica], nombre, posicion)
        if fila is None:
            continue
        modulos.append(float(fila["modulo"]))
        if not pd.isna(fila["periodo_h"]):
            periodos.append(float(fila["periodo_h"]))
    return Bootstrap(_intervalo(modulos), _intervalo(periodos), len(modulos))


ESTABILIDAD_COLUMNS: tuple[str, ...] = (
    "ventana",
    "modulo",
    "periodo",
    "bajo",
    "alto",
    "n",
)


def estabilidad(
    frame: pd.DataFrame, nombre: str, posicion: int = 1
) -> pd.DataFrame:
    """Modo elegido por ventana: |lambda|, período y su p5-p95 del bootstrap.

    Una fila por ventana; `bajo`/`alto` son NaN y `n` vale 0 donde no hay
    réplicas (o la ventana no es de `BOOTSTRAP_VENTANAS`).
    """
    nan = float("nan")
    filas: list[dict] = []
    for ventana in ventanas(frame):
        base = frame[frame["ventana"] == ventana]
        fila = modo_banda(base[base["replica"] == 0], nombre, posicion)
        if fila is None:
            filas.append(
                {
                    "ventana": ventana,
                    "modulo": nan,
                    "periodo": nan,
                    "bajo": nan,
                    "alto": nan,
                    "n": 0,
                }
            )
            continue
        intervalo = (
            bootstrap(base, nombre, posicion)
            if ventana in BOOTSTRAP_VENTANAS
            else None
        )
        filas.append(
            {
                "ventana": ventana,
                "modulo": float(fila["modulo"]),
                "periodo": float(fila["periodo_h"]),
                "bajo": nan if intervalo is None else intervalo.modulo.bajo,
                "alto": nan if intervalo is None else intervalo.modulo.alto,
                "n": 0 if intervalo is None else intervalo.n,
            }
        )
    return pd.DataFrame(filas, columns=list(ESTABILIDAD_COLUMNS))
