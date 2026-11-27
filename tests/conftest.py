"""Fixtures de features: datos sinteticos deterministas (sin red, sin RNG)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

TZ = "America/Santiago"
START = "2025-05-10 00:00"
HOURS = 14 * 24
# Hueco de 3 h en la estacion con meteo completa (posiciones 100..102).
GAP = range(100, 103)


def hourly_index(start: str = START, hours: int = HOURS) -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(start, tz=TZ), periods=hours, freq="h")


def _waves(h: np.ndarray) -> dict[str, np.ndarray]:
    """Series deterministas: armonicas de 24 h con desfases distintos."""
    return {
        "pm25": 8.0 + 4.0 * np.sin(2 * np.pi * h / 24.0) + 0.01 * (h % 7),
        "pm10": 15.0 + 6.0 * np.sin(2 * np.pi * h / 24.0 + 0.5) + 0.02 * (h % 5),
        "temp": 10.0 + 6.0 * np.sin(2 * np.pi * h / 24.0 - 0.8),
        "rhum": 70.0 + 10.0 * np.sin(2 * np.pi * h / 24.0 + 1.1),
        "pres": 1005.0 + 3.0 * np.cos(2 * np.pi * h / 24.0),
        "wspd": 2.0 + np.sin(2 * np.pi * h / 24.0 + 0.3),
    }


def synthetic_sinca(estacion: str = "Nielol", with_glob: bool = True) -> pd.DataFrame:
    index = hourly_index()
    h = np.arange(len(index), dtype=float)
    data = _waves(h)
    data["timestamp"] = index
    data["estacion"] = estacion
    if with_glob:
        data["glob"] = np.clip(400.0 + 350.0 * np.sin(2 * np.pi * h / 24.0 - 1.0), 0.0, None)
    frame = pd.DataFrame(data)
    frame["timestamp"] = frame["timestamp"].astype(f"datetime64[ns, {TZ}]")
    return frame


@pytest.fixture
def sinca() -> pd.DataFrame:
    """Dos estaciones; `Nielol` con hueco de 3 h y met completa, `Las Encinas` sin `glob`."""
    nielol = synthetic_sinca("Nielol", with_glob=True).drop(index=GAP)
    encinas = synthetic_sinca("Las Encinas", with_glob=False)
    return pd.concat([nielol, encinas], ignore_index=True)


@pytest.fixture
def open_meteo() -> pd.DataFrame:
    index = hourly_index()
    h = np.arange(len(index), dtype=float)
    return pd.DataFrame(
        {
            "timestamp": index,
            "boundary_layer_height": 300.0 + 200.0 * np.sin(2 * np.pi * h / 24.0),
        }
    )


@pytest.fixture
def feriados() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fecha": [pd.Timestamp("2025-05-21").date()],
            "nombre": ["Glorias Navales"],
            "tipo": ["nacional"],
        }
    )
