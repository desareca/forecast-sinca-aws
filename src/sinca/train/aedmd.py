"""Autoencoder con dinamica lineal latente por ridge (`ae_dmd`, D47).

`torch` se importa dentro de las funciones: `config.py` registra el modelo sin
cargar la dependencia (el job de ingesta y el dashboard no la necesitan).
"""
from __future__ import annotations

import pandas as pd


def model(
    frame: pd.DataFrame, params: dict
) -> tuple[dict[tuple[str, str], pd.Series], dict | None]:
    """Provisorio hasta el Tramo 6."""
    raise NotImplementedError("ae_dmd en construccion")
