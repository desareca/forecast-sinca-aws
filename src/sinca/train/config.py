"""Configuracion de una corrida de entrenamiento.

`campaign.json` es la fuente unica: lo escribe `campaign.py start` y lo lee el
job. Trae el id de la campana, el modelo y sus parametros, el tag de la imagen
y las corridas (una por serie, o explicitas para la campana de fallo).

Slugs de serie (D18): `pm25-plc2` -> Padre Las Casas II, `pm10-nie` -> Nielol,
`pm25-enc` -> Las Encinas. El run de un Training Job es el slug.

Cada modelo es una funcion
`(frame, tabla, params, pollutant) -> (predicciones, diagnostico)`, donde
`predicciones[(ventana, tramo)]` es la serie de predicho de ese tramo (y
`diagnostico` un dict o `None`), registrada en `MODELS`; `frame` esta indexado
por timestamp horario con una columna `value` (la concentracion en `t`) y
`target` (el promedio movil de 24 h a `t+24h`).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from ..ingest.store import Store, is_s3
from . import persistence

# --- Series (D18) ------------------------------------------------------------
SERIES: dict[str, tuple[str, str]] = {
    "pm25-plc2": ("Padre Las Casas II", "pm25"),
    "pm10-plc2": ("Padre Las Casas II", "pm10"),
    "pm25-nie": ("Nielol", "pm25"),
    "pm10-nie": ("Nielol", "pm10"),
    "pm25-enc": ("Las Encinas", "pm25"),
    "pm10-enc": ("Las Encinas", "pm10"),
}
ALL_SERIES: tuple[str, ...] = tuple(SERIES)

CAMPANA = "campana"
DEFAULT_MODEL = "persistencia"


class ConfigError(ValueError):
    """Config invalida: el mensaje nombra el campo que fallo."""


# --- Modelos -----------------------------------------------------------------
def _persistencia(
    frame: pd.DataFrame, table: pd.DataFrame, params: dict, pollutant: str
) -> tuple[dict[tuple[str, str], pd.Series], dict | None]:
    """Predice una vez y recorta por `(ventana, tramo)`; sin diagnostico."""
    prediction = persistence.persistence_prediction(frame["value"])
    return persistence.window_predictions(prediction, table), None


MODELS = {"persistencia": _persistencia}


# --- Carga -------------------------------------------------------------------
def split_s3(uri: str) -> tuple[str, str]:
    """`s3://bucket/clave` -> (`s3://bucket`, `clave`)."""
    bucket_key = uri[len("s3://"):].strip("/")
    bucket, _, key = bucket_key.partition("/")
    return f"s3://{bucket}", key


def campaign_location(location: str) -> str:
    """Ruta del `campaign.json`; acepta la carpeta/prefijo de la campana."""
    if str(location).endswith(".json"):
        return str(location)
    return f"{str(location).rstrip('/')}/campaign.json"


def load_campaign(location: str) -> dict:
    """Lee `campaign.json` desde una ruta local o `s3://`."""
    path = campaign_location(location)
    if is_s3(path):
        target, key = split_s3(path)
        doc = Store(target).read_json(key)
    else:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise ConfigError(f"campo 'campaign.json': {path} no tiene un objeto JSON")
    return doc


def campaign_id(doc: dict) -> str:
    """Id de la campana (lo usa el prefijo `training/<campana>/`)."""
    name = doc.get(CAMPANA) or doc.get("nombre")
    if not name:
        raise ConfigError(f"campo '{CAMPANA}': falta el id de la campana")
    return str(name)


def _series_list(doc: dict) -> list[str]:
    series = doc.get("series", "todas")
    if series == "todas":
        return list(ALL_SERIES)
    if isinstance(series, str):
        return [series]
    return list(series)


def campaign_runs(doc: dict) -> list[dict]:
    """Corridas declaradas: `[{run, modelo, params}]`, sin validar."""
    base = {"modelo": doc.get("modelo", DEFAULT_MODEL), "params": doc.get("params") or {}}
    explicit = doc.get("corridas")
    if explicit:
        runs = []
        for item in explicit:
            if isinstance(item, str):
                item = {"run": item}
            runs.append(
                {
                    "run": item.get("run"),
                    "modelo": item.get("modelo", base["modelo"]),
                    "params": item.get("params") or base["params"],
                }
            )
        return runs
    return [{"run": slug, **base} for slug in _series_list(doc)]


def run_config(doc: dict, run: str) -> dict:
    """Config validada de una corrida.

    Rechaza, con el nombre del campo, un run que no esta en la campana, una
    serie desconocida o un modelo que no existe en el registro.
    """
    for item in campaign_runs(doc):
        if item["run"] == run:
            break
    else:
        raise ConfigError(f"campo 'run': {run!r} no esta en la campana")

    slug = item["run"]
    if slug not in SERIES:
        raise ConfigError(
            f"campo 'serie': {slug!r} no existe (validas: {', '.join(SERIES)})"
        )
    modelo = item["modelo"]
    if modelo not in MODELS:
        raise ConfigError(
            f"campo 'modelo': {modelo!r} no existe (validos: {', '.join(MODELS)})"
        )

    estacion, pollutant = SERIES[slug]
    return {
        **item,
        "serie": slug,
        "estacion": estacion,
        "pollutant": pollutant,
        "campana": campaign_id(doc),
        "image_tag": doc.get("image_tag") or doc.get("sha"),
    }
