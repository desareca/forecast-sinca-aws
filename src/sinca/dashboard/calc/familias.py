"""Familias de modos: cadenas de modos entre ventanas (design 10, D37).

"Familia" aquí es una cadena de modos que se mantiene de una ventana a la
siguiente por la forma de `Phi` (no por su posición en el orden de `|lambda|`),
distinta de la familia de modelo de `modos.parquet`.

Puro y sin streamlit: entran `K` y `U` de cada ventana; salen las cadenas y lo
que grafican el mapa y el detalle. La carga y la caché viven en `models.py`.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from ...train import config
from ...train import modos as train_modos
from . import modes
from .campaigns import METEO_RETARDOS

PARES_COLUMNS: tuple[str, ...] = ("ventana", "i", "j", "similitud")
DETALLE_COLUMNS: tuple[str, ...] = (
    "ventana",
    "k",
    "modulo",
    "periodo",
    "serie",
    "peso",
)
FORMA_COLUMNS: tuple[str, ...] = ("retardo", "serie", "valor")


# --- Phi normalizado por ventana (design 10) ----------------------------------
@dataclass(frozen=True)
class Ventana:
    """Modos de una ventana con Im >= 0 y cada columna de `Phi` a norma 1.

    `formas` queda en `None` cuando la ventana viene del precálculo
    (`ventanas.parquet`); las formas se leen aparte, por ventana
    (`formas.npz`). Las cadenas solo necesitan `lambdas`, `k` y `pesos`.
    """

    nombre: str
    lambdas: np.ndarray  # (m,) complejo
    k: np.ndarray  # (m,) el `k` del contrato de `modos.parquet`
    pesos: np.ndarray  # (series, m), suma 1 por modo
    formas: np.ndarray | None = None  # (filas, m) complejo, columnas a norma 1

    @property
    def modulo(self) -> np.ndarray:
        return np.abs(self.lambdas)

    @property
    def periodo(self) -> np.ndarray:
        return modes.periodos(self.lambdas.real, self.lambdas.imag)


def _normalizar(formas: np.ndarray) -> np.ndarray:
    """Cada columna a norma 1; las nulas quedan en cero."""
    normas = np.linalg.norm(formas, axis=0, keepdims=True)
    return np.divide(formas, normas, out=np.zeros_like(formas), where=normas > 0)


def _lambdas_ordenadas(K: np.ndarray) -> np.ndarray:
    valores, _ = np.linalg.eig(np.asarray(K, dtype=float))
    return valores[train_modos.ordered_indices(valores)]


def preparar(
    nombre: str,
    K: np.ndarray,
    U: np.ndarray,
    series: tuple[str, ...] = config.ALL_SERIES,
) -> Ventana:
    """`Phi = U W` de una ventana, solo Im >= 0, normalizado y con sus pesos."""
    formas = modes.formas_complejas(K, U)
    lambdas = _lambdas_ordenadas(K)
    k = np.arange(len(lambdas))
    mascara = lambdas.imag >= 0
    formas = _normalizar(formas[:, mascara])
    return Ventana(
        nombre=nombre,
        formas=formas,
        lambdas=lambdas[mascara],
        k=k[mascara],
        pesos=train_modos.pesos_serie(formas, len(series)),
    )


# --- Emparejamiento entre ventanas consecutivas (design 10) --------------------
def _formas_de(ventana: Ventana | np.ndarray) -> np.ndarray:
    """`Phi` de una ventana; error si viene del precálculo y no se leyó."""
    if not isinstance(ventana, Ventana):
        return np.asarray(ventana)
    if ventana.formas is None:
        raise ValueError(
            f"la ventana {ventana.nombre} no trae Φ: léela de formas.npz"
        )
    return ventana.formas


def similitudes(a: Ventana, b: Ventana) -> np.ndarray:
    """`|Phi_a^H · Phi_b|`: similitud de forma de todos contra todos."""
    return np.abs(_formas_de(a).conj().T @ _formas_de(b))


def emparejar(a: Ventana, b: Ventana) -> pd.DataFrame:
    """Pares 1 a 1 que maximizan la similitud total (rectangular si difieren)."""
    matriz = np.atleast_2d(similitudes(a, b))
    if matriz.size == 0:
        return pd.DataFrame(columns=list(PARES_COLUMNS))
    filas, columnas = linear_sum_assignment(-matriz)
    return pd.DataFrame(
        {
            "ventana": b.nombre,
            "i": filas,
            "j": columnas,
            "similitud": matriz[filas, columnas],
        }
    )


def emparejamientos(ventanas: list[Ventana] | tuple[Ventana, ...]) -> pd.DataFrame:
    """Pares de cada ventana con la anterior, en orden; no dependen del umbral."""
    partes = [emparejar(a, b) for a, b in zip(ventanas, ventanas[1:])]
    if not partes:
        return pd.DataFrame(columns=list(PARES_COLUMNS))
    return pd.concat(partes, ignore_index=True)[list(PARES_COLUMNS)]


# --- Cadenas con umbral, numeración y filtros (design 10) ---------------------
@dataclass(frozen=True)
class Miembro:
    """Un modo dentro de una cadena."""

    ventana: str
    j: int
    k: int
    modulo: float
    angulo: float
    periodo: float
    pesos: tuple[float, ...]


@dataclass(frozen=True)
class Cadena:
    """Familia de modos con su numeración estable `n`."""

    n: int
    miembros: tuple[Miembro, ...]
    persistencia: int
    modulo: float
    angulo: float
    periodo: float
    serie: str

    @property
    def etiqueta(self) -> str:
        """`F<n> · período · serie dominante`; λ real, "tendencia"."""
        periodo = (
            "tendencia"
            if not np.isfinite(self.periodo)
            else f"{self.periodo:.1f} h".replace(".", ",")
        )
        return f"F{self.n} · {periodo} · {self.serie}"


def _miembro(ventana: Ventana, j: int) -> Miembro:
    return Miembro(
        ventana=ventana.nombre,
        j=int(j),
        k=int(ventana.k[j]),
        modulo=float(ventana.modulo[j]),
        angulo=abs(float(np.angle(ventana.lambdas[j]))),
        periodo=float(ventana.periodo[j]),
        pesos=tuple(float(valor) for valor in ventana.pesos[:, j]),
    )


def _miembros(
    ventanas: list[Ventana] | tuple[Ventana, ...],
    pares: pd.DataFrame,
    umbral: float,
) -> list[list[Miembro]]:
    """Cadenas crudas: un par con similitud >= umbral continúa la familia."""
    miembros: dict[int, list[Miembro]] = {}
    anterior: list[int] = []
    siguiente = 0
    for indice, ventana in enumerate(ventanas):
        if indice == 0:
            anterior = []
            for j in range(len(ventana.lambdas)):
                miembros[siguiente] = [_miembro(ventana, j)]
                anterior.append(siguiente)
                siguiente += 1
            continue
        bloque = pares[pares["ventana"] == ventana.nombre]
        actuales: list[int | None] = [None] * len(ventana.lambdas)
        for fila in bloque.itertuples(index=False):
            if float(fila.similitud) < umbral:
                continue
            i, j = int(fila.i), int(fila.j)
            if 0 <= i < len(anterior):
                actuales[j] = anterior[i]
        for j, cadena in enumerate(actuales):
            if cadena is None:
                miembros[siguiente] = [_miembro(ventana, j)]
                actuales[j] = siguiente
                siguiente += 1
            else:
                miembros[cadena].append(_miembro(ventana, j))
        anterior = [int(valor) for valor in actuales]
    return list(miembros.values())


def _cadena(n: int, miembros: list[Miembro], series: tuple[str, ...]) -> Cadena:
    modulos = np.array([item.modulo for item in miembros], dtype=float)
    angulos = np.array([item.angulo for item in miembros], dtype=float)
    media_angulo = float(angulos.mean()) if len(angulos) else 0.0
    pesos = np.array([item.pesos for item in miembros], dtype=float)
    media_pesos = pesos.mean(axis=0) if len(pesos) else np.zeros(len(series))
    serie = (
        series[int(np.argmax(media_pesos))]
        if len(series) and media_pesos.any()
        else ""
    )
    periodo = 2.0 * np.pi / media_angulo if media_angulo > 0 else float("inf")
    return Cadena(
        n=n,
        miembros=tuple(miembros),
        persistencia=len(miembros),
        modulo=float(modulos.mean()) if len(modulos) else float("nan"),
        angulo=media_angulo,
        periodo=float(periodo),
        serie=serie,
    )


def familias(
    ventanas: list[Ventana] | tuple[Ventana, ...],
    pares: pd.DataFrame,
    umbral: float,
    persistencia_min: int = 1,
    modulo_min: float = 0.0,
    series: tuple[str, ...] = config.ALL_SERIES,
) -> list[Cadena]:
    """Cadenas con `F<n>` estable, filtradas y de la más lenta a la más rápida.

    `n` se asigna sobre todas las cadenas del umbral (persistencia descendente,
    `|lambda|` medio descendente y ángulo medio ascendente) antes de los
    filtros: mover la persistencia o el `|lambda|` mínimo no renumera; cambiar
    el umbral sí. Los filtros se aplican después y el orden de presentación es
    por ángulo medio ascendente.
    """
    crudas = _miembros(ventanas, pares, umbral)
    orden = sorted(
        crudas,
        key=lambda lista: (
            -len(lista),
            -float(np.mean([item.modulo for item in lista])),
            float(np.mean([item.angulo for item in lista])),
        ),
    )
    cadenas = [
        _cadena(n, lista, series) for n, lista in enumerate(orden, start=1)
    ]
    filtradas = [
        cadena
        for cadena in cadenas
        if cadena.persistencia >= persistencia_min and cadena.modulo >= modulo_min
    ]
    return sorted(filtradas, key=lambda cadena: cadena.angulo)


# --- Salidas para las vistas (design 10) ---------------------------------------
def _matriz(
    cadenas: list[Cadena] | tuple[Cadena, ...],
    ventanas: list[str] | tuple[str, ...],
    atributo: str,
) -> pd.DataFrame:
    matriz = pd.DataFrame(
        np.nan, index=[cadena.n for cadena in cadenas], columns=list(ventanas)
    )
    for cadena in cadenas:
        for miembro in cadena.miembros:
            if miembro.ventana in matriz.columns:
                matriz.loc[cadena.n, miembro.ventana] = getattr(
                    miembro, atributo
                )
    return matriz


def mapa(
    cadenas: list[Cadena] | tuple[Cadena, ...],
    ventanas: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    """`|lambda|` de cada familia (fila) en cada ventana (columna); NaN si no está."""
    return _matriz(cadenas, ventanas, "modulo")


def mapa_periodo(
    cadenas: list[Cadena] | tuple[Cadena, ...],
    ventanas: list[str] | tuple[str, ...],
) -> pd.DataFrame:
    """Período de cada familia y ventana, para el hover del mapa."""
    return _matriz(cadenas, ventanas, "periodo")


def detalle(
    cadena: Cadena, series: tuple[str, ...] = config.ALL_SERIES
) -> pd.DataFrame:
    """`|lambda|`, período y peso por serie de cada ventana de la familia."""
    filas: list[dict] = []
    for miembro in cadena.miembros:
        for indice, serie in enumerate(series):
            filas.append(
                {
                    "ventana": miembro.ventana,
                    "k": miembro.k,
                    "modulo": miembro.modulo,
                    "periodo": miembro.periodo,
                    "serie": serie,
                    "peso": miembro.pesos[indice],
                }
            )
    return pd.DataFrame(filas, columns=list(DETALLE_COLUMNS))


def _nombres_meteo(n_meteo: int) -> tuple[str, ...]:
    """Nombres genéricos del bloque de meteo (`meteo1`, `meteo2`…)."""
    return tuple(f"meteo{k + 1}" for k in range(int(n_meteo)))


def forma(
    ventana: Ventana | np.ndarray,
    j: int,
    h: int,
    n_meteo: int = 0,
    m: int = METEO_RETARDOS,
    series: tuple[str, ...] = config.ALL_SERIES,
) -> pd.DataFrame:
    """Parte real de `Phi` con la fase alineada, `(horas, series)`, escala relativa.

    Acepta una `Ventana` o directamente su `Phi` (`(filas, m)` complejo), como
    se lee de `formas.npz`. Alinea la fase a la mayor componente (`Re(Phi *
    e^-i arg Phi[j*])`), separa el bloque de MP (`h × series`, bloque de `t`
    primero) y, si `n_meteo` > 0, el de meteo (`m × n_meteo`, con `m` =
    `retardos_meteo` de la campaña); dentro de cada bloque rehace la matriz con
    el bloque de `t` primero y divide todo por el máximo absoluto común. Una
    fila por retardo (0 = `t`). Las series de meteo salen como `meteo1`,
    `meteo2`…
    """
    columna = np.asarray(_formas_de(ventana)[:, j], dtype=complex)
    pico = int(np.argmax(np.abs(columna))) if columna.size else 0
    alineada = columna * np.exp(-1j * np.angle(columna[pico]))
    mp = int(h) * len(series)
    meteo = int(m) * int(n_meteo)
    if len(alineada) != mp + meteo:
        raise ValueError(
            f"dim_estado {len(alineada)} no calza con h={h}, {len(series)} series "
            f"y {n_meteo} de meteo"
        )
    bloques: list[tuple[np.ndarray, tuple[str, ...]]] = [
        (alineada.real[:mp].reshape((int(h), len(series))), tuple(series))
    ]
    if meteo:
        bloques.append(
            (
                alineada.real[mp:].reshape((int(m), int(n_meteo))),
                _nombres_meteo(n_meteo),
            )
        )
    maximo = max(
        (float(np.max(np.abs(bloque))) for bloque, _ in bloques if bloque.size),
        default=0.0,
    )
    filas = [
        {
            "retardo": hora,
            "serie": serie,
            "valor": float(
                bloque[hora, indice] / maximo if maximo > 0 else bloque[hora, indice]
            ),
        }
        for bloque, nombres in bloques
        for hora in range(bloque.shape[0])
        for indice, serie in enumerate(nombres)
    ]
    return pd.DataFrame(filas, columns=list(FORMA_COLUMNS))


class Preparado(NamedTuple):
    """Resultado cacheable por campaña: ventanas normalizadas y sus pares.

    Es lo liviano del precálculo: las ventanas pueden venir de
    `ventanas.parquet` sin Φ (`formas=None`); las formas de una ventana se
    leen de `formas.npz` solo al abrir el detalle Forma.
    """

    ventanas: tuple[Ventana, ...]
    pares: pd.DataFrame


def cargar(
    datos: dict[str, tuple[np.ndarray, np.ndarray]],
    series: tuple[str, ...] = config.ALL_SERIES,
) -> Preparado:
    """Ventanas en el orden de `datos` (test al final) y sus emparejamientos."""
    ventanas = tuple(
        preparar(nombre, K, U, series) for nombre, (K, U) in datos.items()
    )
    return Preparado(ventanas, emparejamientos(ventanas))


# --- Precálculo: ventanas, pares y formas (design 8) ---------------------------
def columnas_ventanas(series: tuple[str, ...] = config.ALL_SERIES) -> tuple[str, ...]:
    """Columnas de `ventanas.parquet`: `k`, `lambda` y peso por serie."""
    return ("ventana", "k", "lambda_re", "lambda_im") + tuple(
        f"peso_{serie}" for serie in series
    )


def tabla_ventanas(
    ventanas: list[Ventana] | tuple[Ventana, ...],
    series: tuple[str, ...] = config.ALL_SERIES,
) -> pd.DataFrame:
    """Una fila por modo y ventana, sin Φ; alcanza para las cadenas."""
    filas: list[dict] = []
    for ventana in ventanas:
        for j in range(len(ventana.lambdas)):
            fila = {
                "ventana": ventana.nombre,
                "k": int(ventana.k[j]),
                "lambda_re": float(ventana.lambdas[j].real),
                "lambda_im": float(ventana.lambdas[j].imag),
            }
            for i, serie in enumerate(series):
                fila[f"peso_{serie}"] = float(ventana.pesos[i, j])
            filas.append(fila)
    return pd.DataFrame(filas, columns=list(columnas_ventanas(series)))


def armar(
    ventanas: pd.DataFrame,
    pares: pd.DataFrame,
    series: tuple[str, ...] = config.ALL_SERIES,
) -> Preparado:
    """`Preparado` desde `ventanas.parquet` y `pares.parquet` (sin formas)."""
    ventanas = ventanas.reset_index(drop=True)
    nombres = list(dict.fromkeys(ventanas["ventana"].astype(str)))
    salida: list[Ventana] = []
    for nombre in nombres:
        bloque = ventanas[ventanas["ventana"].astype(str) == nombre].sort_values(
            "k", kind="stable"
        )
        salida.append(
            Ventana(
                nombre=nombre,
                lambdas=bloque["lambda_re"].to_numpy(dtype=float)
                + 1j * bloque["lambda_im"].to_numpy(dtype=float),
                k=bloque["k"].to_numpy(dtype=int),
                pesos=np.vstack(
                    [bloque[f"peso_{serie}"].to_numpy(dtype=float) for serie in series]
                ),
            )
        )
    return Preparado(
        tuple(salida), pares.reset_index(drop=True)[list(PARES_COLUMNS)]
    )


def formas_npz(
    ventanas: list[Ventana] | tuple[Ventana, ...],
) -> dict[str, np.ndarray]:
    """`Phi` por ventana en complex64, para `formas.npz`."""
    return {
        ventana.nombre: np.asarray(_formas_de(ventana), dtype=np.complex64)
        for ventana in ventanas
    }


def con_formas(ventana: Ventana, formas: np.ndarray) -> Ventana:
    """Copia de la ventana con su `Phi` (el de `formas.npz`)."""
    return dataclasses.replace(ventana, formas=np.asarray(formas, dtype=complex))
