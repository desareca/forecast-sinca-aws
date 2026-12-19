"""Roles, métricas, diferencia e IC de la sección Calibración (design P6).

Puro y sin streamlit: recibe la carpeta de datos y resuelve los roles de cada
modelo por `campaign.json.nombre` (la carpeta más nueva si hay varias).

Las métricas (`rmse_pond`, F1, fn, fp) se calculan sobre las horas comunes de
los roles disponibles del modelo, con `calibracion_analisis` y una `Ventana`
liviana armada desde las predicciones (sin leer `validated/`). La diferencia
entre un rol y su referencia lleva IC 95 % por bloques de semanas
(`bootstrap_diferencia`, semilla 0, 1000 réplicas) y la regla D65 se lee en
valid.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ...train import (
    calibracion_analisis as ca,
    compare,
    config,
    descartes,
    metrics,
    partition,
)
from . import campaigns as calc_campaigns

NOTA_AE_V241 = "AE · V2+V4+V1 ajustado sobre el promedio de semillas (no por semilla)"

TRAMOS: tuple[str, ...] = ("valid", "test")
KEYS: tuple[str, ...] = ("serie", "ventana", "tramo", "timestamp")
UMBRALES = np.asarray(
    [metrics.icap_threshold(config.SERIES[slug][1]) for slug in config.ALL_SERIES],
    dtype=float,
)

ETIQUETAS_ROL: dict[str, str] = {
    "original": "original",
    "alternativa": "alternativa",
    "g1_v0": "G1 V0",
    "g1_v241": "G1 V2+V4+V1",
    "g2_control": "G2 control",
    "g2_calibrado": "G2 calibrado",
}

# Referencia de cada rol para la diferencia; `None` = es referencia o informa.
REFERENCIAS: dict[str, str | None] = {
    "original": "alternativa",
    "alternativa": None,
    "g1_v0": "alternativa",
    "g1_v241": "alternativa",
    "g2_control": None,
    "g2_calibrado": "g2_control",
}
CON_VEREDICTO: tuple[str, ...] = ("g1_v0", "g1_v241", "g2_calibrado")


@dataclass(frozen=True)
class DefinicionModelo:
    """Modelo de la sección y sus roles (clave -> `campaign.json.nombre`)."""

    id: str
    nombre: str
    roles: tuple[tuple[str, str], ...]


MODELOS: tuple[DefinicionModelo, ...] = (
    DefinicionModelo(
        "dmdc",
        "DMDc",
        (
            ("original", "dmda-meteo-cal-sin-pesos"),
            ("alternativa", "cal-dmdc@bc"),
            ("g1_v0", "cal-dmdc"),
            ("g1_v241", "cal-dmdc@v241"),
        ),
    ),
    DefinicionModelo(
        "ae_b0",
        "AE β0",
        (
            ("original", "aedmdg-mlp-b0"),
            ("alternativa", "cal-ae-b0@bc"),
            ("g1_v0", "cal-ae-b0"),
            ("g1_v241", "cal-ae-b0@v241"),
            ("g2_control", "calep-ae-b0-ctl"),
            ("g2_calibrado", "calep-ae-b0"),
        ),
    ),
    DefinicionModelo(
        "khp_lc",
        "khp-lc",
        (
            ("original", "khp-mlp-lc"),
            ("alternativa", "cal-khp-lc@bc"),
            ("g1_v0", "cal-khp-lc"),
            ("g1_v241", "cal-khp-lc@v241"),
            ("g2_control", "calep-khp-lc-ctl"),
            ("g2_calibrado", "calep-khp-lc"),
        ),
    ),
    DefinicionModelo(
        "khp_rid_c",
        "khp-rid-c",
        (
            ("original", "khp-rid-c"),
            ("alternativa", "cal-khp-rid-c@bc"),
            ("g1_v0", "cal-khp-rid-c"),
            ("g1_v241", "cal-khp-rid-c@v241"),
            ("g2_control", "calep-khp-rid-c-ctl"),
            ("g2_calibrado", "calep-khp-rid-c"),
        ),
    ),
)
_MODELOS_POR_ID = {item.id: item for item in MODELOS}


@dataclass(frozen=True)
class Ventana:
    """Ventana liviana armada desde las predicciones para `estadisticas_semanas`."""

    index: pd.DatetimeIndex
    target: np.ndarray
    umbrales: np.ndarray
    tramos: dict[str, tuple[int, int]]


@dataclass(frozen=True)
class MetricasTramo:
    rmse_pond: float
    f1: float
    fn: int
    fp: int


@dataclass(frozen=True)
class Intervalo:
    dif: float
    lo: float
    hi: float
    incluye_cero: bool


@dataclass(frozen=True)
class Diferencia:
    rmse_pond: Intervalo
    f1: Intervalo
    n_semanas: int
    n_boot: int
    seed: int


@dataclass(frozen=True)
class Veredicto:
    i: bool
    ii: bool
    mejora: bool
    texto: str


@dataclass(frozen=True)
class RolResumen:
    clave: str
    etiqueta: str
    campana: str | None
    nota: str | None
    metricas: dict[str, MetricasTramo | None]
    diferencias: dict[str, Diferencia | None]
    veredicto: Veredicto | None
    referencia: str | None


@dataclass(frozen=True)
class ModeloResumen:
    id: str
    nombre: str
    roles: dict[str, RolResumen]
    comunes: int


@dataclass(frozen=True)
class BloqueVentana:
    """Bloques apartados del train de una ventana (`calibracion.json.bloques`)."""

    ventana: str
    pares_train: int
    pares_perdidos: int
    pares_perdidos_pct: float
    dias_episodio: dict[str, int]


@dataclass(frozen=True)
class BloquesModelo:
    """Bloques apartados de un modelo; `ventanas` vacío si no hay bloques."""

    id: str
    nombre: str
    campana: str | None
    ventanas: tuple[BloqueVentana, ...]
    texto_sin_bloques: str = "no aplica: calibra con todo el train"


def definicion(modelo_id: str) -> DefinicionModelo:
    """Definición del modelo; falla si no existe."""
    try:
        return _MODELOS_POR_ID[str(modelo_id)]
    except KeyError as exc:
        raise KeyError(f"modelo de calibración desconocido: {modelo_id!r}") from exc


def nota_rol(modelo_id: str, clave: str) -> str | None:
    """Nota fija de un rol (hoy solo el AE V2+V4+V1)."""
    if modelo_id == "ae_b0" and clave == "g1_v241":
        return NOTA_AE_V241
    return None


def _campanas_por_nombre(directory: str | Path) -> dict[str, Path]:
    """Última carpeta por `campaign.json.nombre` (las descartadas quedan fuera)."""
    root = Path(directory) / calc_campaigns.TRAINING_DIR
    if not root.is_dir():
        return {}
    salida: dict[str, Path] = {}
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        doc = calc_campaigns.campaign_doc(folder)
        nombre = str(doc.get("nombre") or "").strip()
        if not nombre:
            continue
        try:
            desc = descartes.load(folder)
        except (OSError, ValueError):
            desc = descartes.empty()
        if descartes.campana_descartada(desc):
            continue
        salida[nombre] = folder
    return salida


def _tiene_artefacto(folder: Path, sufijo: str | None) -> bool:
    """El archivo de predicciones del rol está en todos sus runs vigentes."""
    filename = (
        "predictions.parquet"
        if sufijo is None
        else compare.ALTERNAS.get(str(sufijo))
    )
    if filename is None:
        return False
    doc = calc_campaigns.campaign_doc(folder)
    if not doc:
        return False
    try:
        desc = descartes.load(folder)
    except (OSError, ValueError):
        desc = descartes.empty()
    descartados = descartes.runs_descartados(desc)
    runs = [
        str(item.get("run"))
        for item in config.series_runs(doc)
        if str(item.get("run")) not in descartados
    ]
    return bool(runs) and all((folder / run / filename).is_file() for run in runs)


def _resolver_definicion(
    por_nombre: dict[str, Path], defn: DefinicionModelo
) -> dict[str, str | None]:
    roles: dict[str, str | None] = {}
    for clave, objetivo in defn.roles:
        base, sep, sufijo = str(objetivo).partition("@")
        sufijo = sufijo if sep else None
        folder = por_nombre.get(base)
        if folder is None or not _tiene_artefacto(folder, sufijo):
            roles[clave] = None
            continue
        roles[clave] = folder.name + (f"@{sufijo}" if sufijo else "")
    return roles


def resolver_roles(directory: str | Path) -> dict[str, dict[str, str | None]]:
    """Campaña (nombre de carpeta, con sufijo si aplica) de cada rol por modelo."""
    por_nombre = _campanas_por_nombre(directory)
    return {
        defn.id: _resolver_definicion(por_nombre, defn) for defn in MODELOS
    }


def _leer_json(path: Path) -> dict:
    import json

    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _entero(valor) -> int:
    try:
        return int(valor)
    except (TypeError, ValueError):
        return 0


def _flotante(valor) -> float:
    try:
        return float(valor)
    except (TypeError, ValueError):
        return float("nan")


def bloques_modelo(directory: str | Path, modelo_id: str) -> BloquesModelo:
    """Bloques apartados por ventana de la campaña calibrada G1 del modelo.

    Lee `zona/calibracion.json.bloques` de la campaña del rol `g1_v0`.
    DMDc no calibra por bloques: `ventanas` queda vacío y la página lo informa.
    """
    defn = definicion(modelo_id)
    campana = resolver_roles(directory)[defn.id].get("g1_v0")
    if campana is None:
        return BloquesModelo(defn.id, defn.nombre, None, ())
    folder = calc_campaigns.carpeta(directory, campana) / calc_campaigns.ZONA_DIR
    doc = _leer_json(folder / "calibracion.json")
    bloques = doc.get("bloques")
    if not isinstance(bloques, dict) or not bloques:
        return BloquesModelo(defn.id, defn.nombre, campana, ())
    orden = _orden_ventanas(bloques.keys())
    ventanas: list[BloqueVentana] = []
    for nombre in orden:
        item = bloques.get(nombre)
        if not isinstance(item, dict):
            continue
        dias = item.get("dias_episodio")
        dias_episodio = {
            str(serie): _entero(valor)
            for serie, valor in (dias.items() if isinstance(dias, dict) else ())
        }
        ventanas.append(
            BloqueVentana(
                ventana=str(nombre),
                pares_train=_entero(item.get("pares_train")),
                pares_perdidos=_entero(item.get("pares_perdidos")),
                pares_perdidos_pct=_flotante(item.get("pares_perdidos_pct")),
                dias_episodio=dias_episodio,
            )
        )
    return BloquesModelo(defn.id, defn.nombre, campana, tuple(ventanas))


def cargar_predicciones(directory: str | Path, nombre: str) -> pd.DataFrame:
    """Predicciones de la campaña o su alterna (`@bc`, `@v241`, ...)."""
    root = Path(directory) / calc_campaigns.TRAINING_DIR
    base = calc_campaigns.base_campana(nombre)
    sufijo = calc_campaigns.sufijo_alterna(nombre)
    folder = root / base
    try:
        desc = descartes.load(folder)
    except (OSError, ValueError):
        desc = descartes.empty()
    campaign = compare.load_campaign(
        root,
        base,
        doc_descartes=desc,
        alterna=sufijo,
        nombre=str(nombre),
    )
    return campaign.predictions


def claves_comunes(predicciones) -> pd.MultiIndex:
    """Intersección de claves `(serie, ventana, tramo, timestamp)`."""
    index: pd.MultiIndex | None = None
    for frame in predicciones:
        current = pd.MultiIndex.from_frame(frame[list(KEYS)])
        index = current if index is None else index.intersection(current)
    if index is None:
        return pd.MultiIndex.from_tuples([], names=list(KEYS))
    return index


def filtrar_comunes(frame: pd.DataFrame, keys: pd.MultiIndex) -> pd.DataFrame:
    """Filas de `frame` cuyas claves están en `keys`."""
    mask = pd.MultiIndex.from_frame(frame[list(KEYS)]).isin(keys)
    return frame[mask].reset_index(drop=True)


def _orden_ventanas(presentes) -> list[str]:
    presentes = {str(value) for value in presentes}
    orden = [*partition.windows(), partition.TEST_WINDOW]
    base = [nombre for nombre in orden if nombre in presentes]
    extras = sorted(presentes - set(orden))
    return [*base, *extras]


def _matriz(
    part: pd.DataFrame, index: pd.DatetimeIndex, columna: str
) -> np.ndarray:
    """Matriz `(horas, series)` de `columna`, alineada a `index` y `ALL_SERIES`."""
    if part.empty:
        return np.full((len(index), len(config.ALL_SERIES)), np.nan, dtype=float)
    pivote = part.pivot(index="timestamp", columns="serie", values=columna)
    return pivote.reindex(
        index=index, columns=list(config.ALL_SERIES)
    ).to_numpy(dtype=float)


def armar_ventanas(frame: pd.DataFrame, tramo: str) -> dict[str, Ventana]:
    """Una `Ventana` liviana por ventana del tramo, con `y_true` como target."""
    sub = frame[frame["tramo"].astype(str) == tramo]
    if sub.empty:
        return {}
    orden = _orden_ventanas(sub["ventana"].astype(str).unique())
    ventanas: dict[str, Ventana] = {}
    for nombre in orden:
        part = sub[sub["ventana"].astype(str) == nombre]
        if part.empty:
            continue
        index = pd.DatetimeIndex(sorted(pd.unique(pd.to_datetime(part["timestamp"]))))
        target = _matriz(part, index, "y_true")
        ventanas[nombre] = Ventana(
            index=index,
            target=target,
            umbrales=UMBRALES.copy(),
            tramos={tramo: (0, len(index) - 1)},
        )
    return ventanas


def _metricas_de_est(est: dict) -> MetricasTramo:
    valores = ca.metricas_desde_estadisticas(est)
    conteos = np.asarray(est.get("conteos"), dtype=float)
    if conteos.size:
        fp = int(np.sum(conteos[:, 1]))
        fn = int(np.sum(conteos[:, 2]))
    else:
        fp = fn = 0
    return MetricasTramo(
        rmse_pond=float(valores["rmse_pond"]),
        f1=float(valores["f1"]),
        fn=fn,
        fp=fp,
    )


def evaluar_predicciones(predicciones_por_rol: dict[str, pd.DataFrame]) -> dict:
    """Métricas sobre las horas comunes de los roles disponibles de un modelo.

    Devuelve `comunes` (claves comunes), `metricas` y `estadisticas` (los
    suficientes por semana para el bootstrap) por rol y tramo.
    """
    disponibles = {
        clave: frame
        for clave, frame in predicciones_por_rol.items()
        if frame is not None and not frame.empty
    }
    if not disponibles:
        return {"comunes": 0, "metricas": {}, "estadisticas": {}}
    keys = claves_comunes(disponibles.values())
    metricas: dict[str, dict[str, MetricasTramo]] = {}
    estadisticas: dict[str, dict[str, dict]] = {}
    if len(keys) == 0:
        return {"comunes": 0, "metricas": metricas, "estadisticas": estadisticas}
    comunes = {
        clave: filtrar_comunes(frame, keys)
        for clave, frame in disponibles.items()
    }
    ref = next(
        (clave for clave in ETIQUETAS_ROL if clave in comunes),
        next(iter(comunes)),
    )
    for tramo in TRAMOS:
        ventanas = armar_ventanas(comunes[ref], tramo)
        if not ventanas:
            continue
        for clave, frame in comunes.items():
            part_tramo = frame[frame["tramo"].astype(str) == tramo]
            preds = {
                nombre: _matriz(
                    part_tramo[part_tramo["ventana"].astype(str) == nombre],
                    ventana.index,
                    "y_pred",
                )
                for nombre, ventana in ventanas.items()
            }
            est = ca.estadisticas_semanas(ventanas, preds, tramo=tramo)
            estadisticas.setdefault(clave, {})[tramo] = est
            metricas.setdefault(clave, {})[tramo] = _metricas_de_est(est)
    return {
        "comunes": int(len(keys)),
        "metricas": metricas,
        "estadisticas": estadisticas,
    }


def _intervalo(item: dict) -> Intervalo:
    dif = float(item["dif"])
    lo = float(item["lo"])
    hi = float(item["hi"])
    incluye = bool(
        np.isfinite(lo) and np.isfinite(hi) and lo <= 0.0 <= hi
    )
    return Intervalo(dif=dif, lo=lo, hi=hi, incluye_cero=incluye)


def diferencia_ic(est_a: dict | None, est_b: dict | None) -> Diferencia | None:
    """Diferencia `a - b` de `rmse_pond` y F1 con IC 95 % por semanas."""
    if est_a is None or est_b is None:
        return None
    forma_a = np.asarray(est_a.get("num")).shape
    forma_b = np.asarray(est_b.get("num")).shape
    if forma_a != forma_b or forma_a[0] <= 0:
        return None
    resultado = ca.bootstrap_diferencia(
        est_a, est_b, n_boot=ca.N_BOOT, seed=ca.SEED_BOOT
    )
    return Diferencia(
        rmse_pond=_intervalo(resultado["rmse_pond"]),
        f1=_intervalo(resultado["f1"]),
        n_semanas=int(resultado["n_semanas"]),
        n_boot=int(resultado["n_boot"]),
        seed=int(resultado["seed"]),
    )


def veredicto_d65(
    candidato: MetricasTramo | None, referencia: MetricasTramo | None
) -> Veredicto | None:
    """Regla D65 (i)/(ii) del candidato contra la referencia (en valid)."""
    if candidato is None or referencia is None:
        return None
    valores = (
        candidato.rmse_pond,
        candidato.f1,
        referencia.rmse_pond,
        referencia.f1,
    )
    if not all(np.isfinite(float(valor)) for valor in valores):
        return None
    regla = ca.evaluar_regla(*valores[:2], *valores[2:])
    return Veredicto(
        i=bool(regla["i"]),
        ii=bool(regla["ii"]),
        mejora=bool(regla["mejora"]),
        texto=ca.veredicto(regla),
    )


def resumen_modelo(directory: str | Path, modelo_id: str) -> ModeloResumen:
    """Roles, métricas, diferencia e IC de un modelo."""
    defn = definicion(modelo_id)
    roles = resolver_roles(directory)[defn.id]
    predicciones: dict[str, pd.DataFrame] = {}
    for clave, campana in roles.items():
        if campana is None:
            continue
        try:
            frame = cargar_predicciones(directory, campana)
        except Exception:  # rol ilegible: se muestra como faltante
            continue
        if frame is not None and not frame.empty:
            predicciones[clave] = frame
    evaluado = evaluar_predicciones(predicciones)
    metricas = evaluado["metricas"]
    estadisticas = evaluado["estadisticas"]
    filas: dict[str, RolResumen] = {}
    for clave, _objetivo in defn.roles:
        ref = REFERENCIAS.get(clave)
        metricas_rol = {
            tramo: metricas.get(clave, {}).get(tramo) for tramo in TRAMOS
        }
        diferencias = {
            tramo: diferencia_ic(
                estadisticas.get(clave, {}).get(tramo),
                estadisticas.get(ref, {}).get(tramo) if ref else None,
            )
            for tramo in TRAMOS
        }
        veredicto = None
        if clave in CON_VEREDICTO:
            veredicto = veredicto_d65(
                metricas_rol.get("valid"),
                metricas.get(ref, {}).get("valid") if ref else None,
            )
        filas[clave] = RolResumen(
            clave=clave,
            etiqueta=ETIQUETAS_ROL.get(clave, clave),
            campana=roles.get(clave),
            nota=nota_rol(defn.id, clave),
            metricas=metricas_rol,
            diferencias=diferencias,
            veredicto=veredicto,
            referencia=ref,
        )
    return ModeloResumen(
        id=defn.id,
        nombre=defn.nombre,
        roles=filas,
        comunes=int(evaluado["comunes"]),
    )


def modelos_disponibles(directory: str | Path) -> list[str]:
    """Ids de modelos con al menos un rol resuelto."""
    roles = resolver_roles(directory)
    return [
        defn.id
        for defn in MODELOS
        if any(valor is not None for valor in roles.get(defn.id, {}).values())
    ]
