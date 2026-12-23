"""Calibración por modelo y versión (design 5).

Puro y sin streamlit: cada modelo visible con selector (`config/dashboard-modelos.json`)
se evalúa en sus tres versiones (sin calibrar, V0 y V2+V4+V1) sobre las horas
comunes de las tres. Las cifras salen de `compare` (las mismas que
`scripts/calibracion_offline.py`); la diferencia de cada versión contra sin
calibrar lleva IC 95 % por bloques de semanas (`bootstrap_diferencia`,
semilla 0, 1000 réplicas).

Queda un bloque legado de resolución de roles (`resolver_roles`, `definicion`,
`bloques_modelo`) que usan Coeficientes, Bloques y Series hasta su tramo.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ...train import (
    aggregate,
    calibracion_analisis as ca,
    compare,
    config,
    descartes,
    metrics,
    partition,
)
from . import campaigns as calc_campaigns
from . import visibles

TRAMOS: tuple[str, ...] = ("valid", "test")
KEYS: tuple[str, ...] = ("serie", "ventana", "tramo", "timestamp")
UMBRALES = np.asarray(
    [metrics.icap_threshold(config.SERIES[slug][1]) for slug in config.ALL_SERIES],
    dtype=float,
)
VERSIONES: tuple[str, ...] = visibles.CALIBRACIONES
METRICAS: tuple[str, ...] = (
    "rmse_pond",
    "f1",
    "fn",
    "fp",
    "rmse",
    "sesgo",
    "sesgo_picos",
    "recall",
    "precision",
)


@dataclass(frozen=True)
class Ventana:
    """Ventana liviana armada desde las predicciones para `estadisticas_semanas`."""

    index: pd.DatetimeIndex
    target: np.ndarray
    umbrales: np.ndarray
    tramos: dict[str, tuple[int, int]]


@dataclass(frozen=True)
class Metricas:
    """Cifras de una versión en un tramo."""

    rmse_pond: float
    f1: float
    fn: int
    fp: int
    rmse: float
    sesgo: float
    sesgo_picos: float
    recall: float
    precision: float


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
class VersionResumen:
    """Una versión del modelo: sus cifras y su diferencia contra sin calibrar."""

    version: str
    campana: str | None
    metricas: dict[str, Metricas | None]
    diferencias: dict[str, Diferencia | None]


@dataclass(frozen=True)
class ModeloResumen:
    id: str
    nombre: str
    versiones: tuple[VersionResumen, ...]
    comunes: int


def modelos_disponibles(directory: str | Path) -> list[str]:
    """Ids de los modelos visibles con selector de calibración."""
    return [
        modelo.id
        for modelo in visibles.cargar(directory).modelos
        if modelo.con_selector
    ]


def _modelo(directory: str | Path, modelo_id: str) -> visibles.Modelo:
    for modelo in visibles.cargar(directory).modelos:
        if modelo.id == modelo_id:
            if not modelo.con_selector:
                break
            return modelo
    raise KeyError(f"modelo de calibración desconocido: {modelo_id!r}")


def _sufijo_o_none(sufijo: str) -> str | None:
    return str(sufijo) if sufijo else None


def claves_version(modelo: visibles.Modelo) -> dict[str, str]:
    """`<carpeta>[@sufijo]` de cada versión del modelo."""
    return {
        version: visibles.clave(modelo, version) for version in VERSIONES
    }


def cargar_predicciones(directory: str | Path, nombre: str) -> pd.DataFrame:
    """Predicciones de la campaña o su alterna (`@v0`, `@v241`, `@x5`, ...)."""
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


def evaluar_predicciones(predicciones_por_version: dict[str, pd.DataFrame]) -> dict:
    """Suficientes por semana de las versiones disponibles sobre sus horas comunes.

    Devuelve `comunes` (n claves), `estadisticas` (version -> tramo -> est).
    """
    disponibles = {
        clave: frame
        for clave, frame in predicciones_por_version.items()
        if frame is not None and not frame.empty
    }
    if not disponibles:
        return {"comunes": 0, "estadisticas": {}}
    keys = claves_comunes(disponibles.values())
    estadisticas: dict[str, dict[str, dict]] = {}
    if len(keys) == 0:
        return {"comunes": 0, "estadisticas": estadisticas}
    comunes = {
        clave: filtrar_comunes(frame, keys)
        for clave, frame in disponibles.items()
    }
    ref = next(iter(comunes))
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
    return {"comunes": int(len(keys)), "estadisticas": estadisticas}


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


def _tiene_artefacto(folder: Path, sufijo: str | None) -> bool:
    """El archivo de predicciones de la versión está en todos sus runs vigentes."""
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


def versiones_completas(modelo: visibles.Modelo) -> bool:
    """Están las salidas de las tres versiones del modelo."""
    for version in VERSIONES:
        sufijo = _sufijo_o_none(visibles.sufijo(modelo, version))
        if not _tiene_artefacto(Path(modelo.carpeta), sufijo):
            return False
    return True


def _cargar_campanas(directory: str | Path, ids: dict[str, str]):
    root = Path(directory) / calc_campaigns.TRAINING_DIR
    campanas = []
    for version in VERSIONES:
        nombre = ids[version]
        base, alterna = compare.split_alterna(nombre)
        doc, _ = compare.load_descartes(root, base)
        campanas.append(
            compare.load_campaign(
                root,
                base,
                doc_descartes=doc,
                incluir_descartes=False,
                alterna=alterna,
                nombre=nombre,
            )
        )
    return campanas


def _valor(tabla: pd.DataFrame, serie: str, ventana: str, tramo: str, metrica: str) -> float:
    if tabla is None or tabla.empty:
        return float("nan")
    sel = (
        (tabla["serie"].astype(str) == str(serie))
        & (tabla["ventana"].astype(str) == str(ventana))
        & (tabla["tramo"].astype(str) == str(tramo))
        & (tabla["metrica"].astype(str) == str(metrica))
    )
    if not bool(sel.any()):
        return float("nan")
    return float(tabla.loc[sel, "valor"].iloc[0])


def _metricas_de_tabla(tabla: pd.DataFrame, tramo: str) -> Metricas:
    ventana_agregada = aggregate.MEDIA
    ventana_episodios = (
        aggregate.TOTAL if tramo == "valid" else aggregate.TEST_WINDOW
    )

    def agregada(metrica: str) -> float:
        return _valor(
            tabla, aggregate.CAMPANA_SERIES, ventana_agregada, tramo, metrica
        )

    def episodios(metrica: str) -> float:
        return _valor(
            tabla, aggregate.ICAP_SERIES, ventana_episodios, tramo, metrica
        )

    def entero(valor: float) -> int:
        return int(valor) if np.isfinite(valor) else 0

    return Metricas(
        rmse_pond=agregada("rmse_pond"),
        f1=episodios("f1"),
        fn=entero(episodios("fn")),
        fp=entero(episodios("fp")),
        rmse=agregada("rmse"),
        sesgo=agregada("sesgo"),
        sesgo_picos=agregada("sesgo_picos"),
        recall=episodios("recall"),
        precision=episodios("precision"),
    )


def _tablas_versiones(campanas, keys) -> dict[str, pd.DataFrame]:
    tablas: dict[str, pd.DataFrame] = {}
    for version, campaign in zip(VERSIONES, campanas):
        frame = compare.common_predictions(campaign, keys)
        rows = compare.campaign_rows(
            campaign.campana, compare.COMUNES, frame, campaign.pollutants
        )
        tablas[version] = pd.DataFrame(rows, columns=list(compare.COLUMNS))
    return tablas


def _metricas_versiones(
    tablas: dict[str, pd.DataFrame],
) -> dict[str, dict[str, Metricas | None]]:
    return {
        version: {
            tramo: (
                _metricas_de_tabla(tablas[version], tramo)
                if not tablas[version].empty
                else None
            )
            for tramo in TRAMOS
        }
        for version in VERSIONES
    }


def metricas_versiones(
    directory: str | Path, modelo_id: str
) -> tuple[int, dict[str, dict[str, Metricas | None]]]:
    """Horas comunes y cifras de las tres versiones de un modelo."""
    modelo = _modelo(directory, modelo_id)
    vacio = {version: {tramo: None for tramo in TRAMOS} for version in VERSIONES}
    if not versiones_completas(modelo):
        return 0, vacio
    ids = claves_version(modelo)
    campanas = _cargar_campanas(directory, ids)
    keys = compare.common_keys(campanas)
    if len(keys) == 0:
        return 0, vacio
    tablas = _tablas_versiones(campanas, keys)
    return int(len(keys)), _metricas_versiones(tablas)


def resumen_modelo(directory: str | Path, modelo_id: str) -> ModeloResumen:
    """Tres versiones de un modelo con sus cifras y diferencias contra sin calibrar."""
    modelo = _modelo(directory, modelo_id)
    ids = claves_version(modelo)
    if not versiones_completas(modelo):
        versiones = tuple(
            VersionResumen(
                version=version,
                campana=ids[version],
                metricas={tramo: None for tramo in TRAMOS},
                diferencias={tramo: None for tramo in TRAMOS},
            )
            for version in VERSIONES
        )
        return ModeloResumen(modelo.id, modelo.id, versiones, 0)

    campanas = _cargar_campanas(directory, ids)
    keys = compare.common_keys(campanas)
    if len(keys) == 0:
        metricas = {version: {tramo: None for tramo in TRAMOS} for version in VERSIONES}
        estadisticas: dict[str, dict[str, dict]] = {}
    else:
        tablas = _tablas_versiones(campanas, keys)
        metricas = _metricas_versiones(tablas)
        predicciones = {
            version: campaign.predictions
            for version, campaign in zip(VERSIONES, campanas)
        }
        evaluado = evaluar_predicciones(predicciones)
        estadisticas = evaluado["estadisticas"]

    referencia = next(iter(VERSIONES))
    versiones = []
    for version in VERSIONES:
        if version == referencia:
            diferencias = {tramo: None for tramo in TRAMOS}
        else:
            diferencias = {
                tramo: diferencia_ic(
                    estadisticas.get(version, {}).get(tramo),
                    estadisticas.get(referencia, {}).get(tramo),
                )
                for tramo in TRAMOS
            }
        versiones.append(
            VersionResumen(
                version=version,
                campana=ids[version],
                metricas=metricas[version],
                diferencias=diferencias,
            )
        )
    return ModeloResumen(
        id=modelo.id,
        nombre=modelo.id,
        versiones=tuple(versiones),
        comunes=int(len(keys)),
    )


# --- Legado: roles de calibración (Coeficientes, Bloques y Series) -----------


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


def definicion(modelo_id: str) -> DefinicionModelo:
    """Definición del modelo; falla si no existe."""
    try:
        return _MODELOS_POR_ID[str(modelo_id)]
    except KeyError as exc:
        raise KeyError(f"modelo de calibración desconocido: {modelo_id!r}") from exc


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
    por_nombre = visibles.campanas_por_nombre(directory)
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


def bloques_modelo(directory: str | Path, modelo_id: str) -> BloquesModelo:
    """Bloques apartados por ventana de la campaña calibrada G1 del modelo."""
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
