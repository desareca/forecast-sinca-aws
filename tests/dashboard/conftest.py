"""Datos sintéticos para los tests del dashboard (sin red, sin RNG).

3 estaciones x 2 contaminantes, más de un año, con un tramo en 2026 para
probar el corte del rango "eda". Se escriben con las funciones del `Store` de
carpeta y se apunta `SINCA_DATA_DIR` ahí.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.ingest.config import STATIONS, TARGET_VARS
from sinca.ingest.store import Store, write_feriados, write_open_meteo, write_sinca

TZ = "America/Santiago"
START = "2024-12-01 00:00"
END = "2026-01-03 23:00"


def _index() -> pd.DatetimeIndex:
    return pd.date_range(pd.Timestamp(START, tz=TZ), pd.Timestamp(END, tz=TZ), freq="h")


def _sinca() -> pd.DataFrame:
    index = _index()
    h = np.arange(len(index), dtype=float)
    frames = []
    for factor, station in enumerate(STATIONS, start=1):
        frames.append(
            pd.DataFrame(
                {
                    "estacion": station,
                    "timestamp": index,
                    "pm25": 10.0 * factor
                    + 6.0 * np.sin(2 * np.pi * h / 24.0)
                    + 4.0 * np.sin(2 * np.pi * h / (24.0 * 365.0)),
                    "pm10": 18.0 * factor
                    + 10.0 * np.sin(2 * np.pi * h / 24.0 + 0.5)
                    + 6.0 * np.sin(2 * np.pi * h / (24.0 * 365.0)),
                    "temp": 11.0 + 6.0 * np.sin(2 * np.pi * h / 24.0 - 0.8),
                    "rhum": 70.0 + 10.0 * np.sin(2 * np.pi * h / 24.0 + 1.1),
                    "pres": 1005.0 + 3.0 * np.cos(2 * np.pi * h / 24.0),
                    "wspd": 2.0 + np.sin(2 * np.pi * h / 24.0 + 0.3),
                    "glob": np.clip(400.0 + 350.0 * np.sin(2 * np.pi * h / 24.0 - 1.0), 0.0, None),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _open_meteo() -> pd.DataFrame:
    index = _index()
    h = np.arange(len(index), dtype=float)
    return pd.DataFrame(
        {
            "timestamp": index,
            "boundary_layer_height": 300.0 + 200.0 * np.sin(2 * np.pi * h / 24.0),
        }
    )


def _feriados() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fecha": [
                pd.Timestamp("2025-01-01").date(),
                pd.Timestamp("2025-05-21").date(),
                pd.Timestamp("2026-01-01").date(),
            ],
            "nombre": ["Año Nuevo", "Glorias Navales", "Año Nuevo"],
            "tipo": ["nacional", "nacional", "nacional"],
        }
    )


def _quarantine() -> pd.DataFrame:
    index = pd.date_range("2025-11-10 05:00", periods=3, freq="h", tz=TZ)
    return pd.DataFrame(
        {
            "estacion": ["Las Encinas"] * 3,
            "timestamp": index,
            "pm10": [2000.0, 2000.0, 2000.0],
            "motivo": ["pm10:fuera_de_rango", "pm10:fuera_de_rango", "timestamp:hora_no_alineada"],
        }
    )


@pytest.fixture(scope="session")
def sintetico(tmp_path_factory) -> dict:
    """Escribe las capas sintéticas una vez y devuelve la carpeta y los frames."""
    root = tmp_path_factory.mktemp("datos_sinteticos")
    store = Store(str(root))
    sinca, meteo, feriados, quarantine = _sinca(), _open_meteo(), _feriados(), _quarantine()
    write_sinca(store, "validated", sinca)
    write_open_meteo(store, "validated", meteo)
    write_feriados(store, "validated", feriados)
    write_sinca(store, "quarantine", quarantine)
    store.write_json(
        ".pull.json",
        {
            "pulled_at": "2026-01-04T00:00:00-03:00",
            "src": "sintetico",
            "files": len(store.list("validated/")) + len(store.list("quarantine/")),
            "last_validated_date": {station: "2026-01-03" for station in STATIONS},
        },
    )
    return {
        "root": root,
        "sinca": sinca,
        "open_meteo": meteo,
        "feriados": feriados,
        "quarantine": quarantine,
    }


@pytest.fixture(autouse=True)
def datos_sinteticos(monkeypatch, sintetico) -> dict:
    """Apunta `SINCA_DATA_DIR` al fixture en todos los tests del dashboard."""
    monkeypatch.setenv("SINCA_DATA_DIR", str(sintetico["root"]))
    return sintetico


__all__ = ["TARGET_VARS"]
