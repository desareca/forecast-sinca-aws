"""Diagnóstico de modelos: importancia, excluidas y configuraciones (design 5).

Puro y sin streamlit: recibe `diagnostico.json` por campaña y run
(`dashboard/models.load_diagnostics`, run = serie).

- `importancia`: ganancia cruda normalizada a porcentaje por campaña (suma 100
  por serie), con una columna por campaña.
- `excluidas`: features excluidas con su cobertura en cada campaña.
- `configuraciones`: configuraciones probadas por puntaje (menor = mejor) con
  la elegida marcada.
"""
from __future__ import annotations

import pandas as pd

from ...train import config

ELEGIDA = "sí"


def _doc(por_campana: dict, campana: str, serie: str) -> dict:
    return (por_campana.get(str(campana)) or {}).get(str(serie)) or {}


def _numerico(valor) -> float | None:
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        return None
    return float(valor)


def campanas_con_diagnostico(por_campana: dict) -> tuple[str, ...]:
    """Campañas con al menos un `diagnostico.json`."""
    return tuple(str(name) for name, runs in por_campana.items() if runs)


def series(por_campana: dict) -> list[str]:
    """Series con diagnóstico, en el orden de `config.ALL_SERIES`."""
    nombres = {str(run) for runs in por_campana.values() for run in runs}
    order = {serie: index for index, serie in enumerate(config.ALL_SERIES)}
    return sorted(nombres, key=lambda name: (order.get(name, 99), name))


def importancia(por_campana: dict, serie: str) -> pd.DataFrame:
    """Importancia en % por feature y campaña; suma 100 por campaña."""
    columnas: dict[str, dict[str, float]] = {}
    for campana in campanas_con_diagnostico(por_campana):
        raw = _doc(por_campana, campana, serie).get("importancia") or {}
        valores = {
            str(name): valor
            for name, value in raw.items()
            if (valor := _numerico(value)) is not None
        }
        total = sum(valores.values())
        if total <= 0:
            continue
        columnas[campana] = {
            name: valor / total * 100.0 for name, valor in valores.items()
        }
    if not columnas:
        return pd.DataFrame(columns=["feature"])
    out = pd.DataFrame(columnas)
    out = out.loc[out.mean(axis=1).sort_values(ascending=False).index]
    out.index = pd.Index([str(name) for name in out.index], name="feature")
    return out


def excluidas(por_campana: dict, serie: str) -> pd.DataFrame:
    """Features excluidas con su cobertura por campaña."""
    columnas: dict[str, dict[str, float]] = {}
    features: list[str] = []
    for campana in campanas_con_diagnostico(por_campana):
        doc = _doc(por_campana, campana, serie)
        nombres = [str(name) for name in (doc.get("features_excluidas") or [])]
        cobertura = doc.get("cobertura") or {}
        columnas[campana] = {
            name: (
                float("nan") if (valor := _numerico(cobertura.get(name))) is None else valor
            )
            for name in nombres
        }
        for name in nombres:
            if name not in features:
                features.append(name)
    if not features:
        return pd.DataFrame(columns=["feature"])
    out = pd.DataFrame(columnas).reindex(features)
    out.index = pd.Index(features, name="feature")
    return out


def _texto(configuracion: dict | None) -> str:
    if not configuracion:
        return ""
    return ", ".join(f"{key}={value}" for key, value in sorted(configuracion.items()))


def configuraciones(por_campana: dict, serie: str) -> pd.DataFrame:
    """Configuraciones por campaña ordenadas por puntaje, elegida marcada."""
    columnas = ["campana", "config", "puntaje", "ventanas", "elegida"]
    rows: list[dict] = []
    for campana in campanas_con_diagnostico(por_campana):
        doc = _doc(por_campana, campana, serie)
        elegida = doc.get("elegida") or {}
        for item in doc.get("configs") or []:
            configuracion = item.get("config") or {}
            rows.append(
                {
                    "campana": str(campana),
                    "config": _texto(configuracion),
                    "puntaje": _numerico(item.get("puntaje")),
                    "ventanas": _numerico(item.get("ventanas")),
                    "elegida": ELEGIDA if configuracion == elegida else "",
                }
            )
    if not rows:
        return pd.DataFrame(columns=columnas)
    out = pd.DataFrame(rows, columns=columnas)
    out["ventanas"] = out["ventanas"].astype("Int64")
    return out.sort_values(["campana", "puntaje"]).reset_index(drop=True)
