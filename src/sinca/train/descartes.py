"""Descartes: campanas y runs marcados como inservibles (D24).

`training/<campana>/descartes.json` va aparte de `campaign.json`, que no se
modifica:

    {"campana": {"motivo", "fecha"} | null,
     "runs": {"<slug>": {"motivo", "fecha"}}}

Un archivo ausente significa que nada esta descartado. Nada se borra de S3.
Lo usan `campaign.py`, `import_run.py` y `compare`.
"""
from __future__ import annotations

import json
from pathlib import Path

FILE = "descartes.json"


class DescartesError(ValueError):
    """Item ya descartado u operacion invalida sobre `descartes.json`."""


def key(campana: str) -> str:
    """Clave del `descartes.json` de una campana (local o S3)."""
    return f"training/{campana}/{FILE}"


def empty() -> dict:
    """Documento sin descartes."""
    return {"campana": None, "runs": {}}


def _doc(raw) -> dict:
    """Normaliza lo leido: `runs` siempre dict y `campana` dict o `None`."""
    if not isinstance(raw, dict):
        return empty()
    runs = raw.get("runs")
    return {
        "campana": raw.get("campana") or None,
        "runs": dict(runs) if isinstance(runs, dict) else {},
    }


def load(folder: str | Path) -> dict:
    """Lee `descartes.json` de una carpeta local; ausente = vacio."""
    path = Path(folder) / FILE
    if not path.is_file():
        return empty()
    return _doc(json.loads(path.read_text(encoding="utf-8")))


def load_s3(store, campana: str) -> dict:
    """Lee el `descartes.json` de la campana desde un `Store`; ausente = vacio."""
    return _doc(store.read_json(key(campana)))


def add(doc, run: str | None, motivo: str, fecha: str) -> dict:
    """Devuelve el documento con el item sumado, sin perder los previos.

    Falla si el item (la campana o el run) ya estaba descartado: no pisa el
    motivo original.
    """
    doc = _doc(doc)
    item = {"motivo": str(motivo), "fecha": str(fecha)}
    if run is None:
        if doc["campana"] is not None:
            motivo_previo = (doc["campana"] or {}).get("motivo")
            raise DescartesError(
                f"la campana ya esta descartada ({motivo_previo!r})"
            )
        doc["campana"] = item
    else:
        if run in doc["runs"]:
            motivo_previo = (doc["runs"][run] or {}).get("motivo")
            raise DescartesError(
                f"el run {run!r} ya esta descartado ({motivo_previo!r})"
            )
        doc["runs"][run] = item
    return doc


def campana_descartada(doc) -> bool:
    """`True` si la campana entera figura descartada."""
    return _doc(doc)["campana"] is not None


def runs_descartados(doc) -> set[str]:
    """Slugs de los runs descartados."""
    return set(_doc(doc)["runs"])
