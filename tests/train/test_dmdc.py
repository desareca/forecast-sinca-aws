"""Tests del DMDc (`sinca.train.dmdc`, design 4 y 5, D38)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.train import dmdc, dmd, zona_frame

TZ = "America/Santiago"
UMBRAL6 = np.array([50.0, 150.0, 50.0, 150.0, 50.0, 150.0])


def _ventana(
    n: int = 200,
    meteo: int = 9,
    control: bool = True,
    train_fin: int = 140,
) -> zona_frame.Ventana:
    """Ventana sintetica `[MP 6 ; meteo]` con control opcional."""
    index = pd.date_range(pd.Timestamp("2025-01-01", tz=TZ), periods=n, freq="h")
    horas = np.arange(n, dtype=float)
    raw = np.column_stack(
        [10.0 + 3.0 * np.sin(2 * np.pi * horas / 24.0 + i) + i for i in range(6)]
    )
    media = raw[: train_fin + 1].mean(axis=0)
    desv = raw[: train_fin + 1].std(axis=0)
    z = (raw - media) / desv

    meteo_z = None
    if meteo:
        met_raw = np.column_stack(
            [5.0 + 2.0 * np.cos(2 * np.pi * horas / 24.0 + j) for j in range(meteo)]
        )
        meteo_z = (met_raw - met_raw[: train_fin + 1].mean(axis=0)) / met_raw[
            : train_fin + 1
        ].std(axis=0)

    c = None
    if control:
        control_raw = np.column_stack(
            [np.sin(2 * np.pi * horas / 24.0 + j) for j in range(6)]
        )
        extra = np.column_stack(
            [
                np.sin(2 * np.pi * (np.arange(n, n + 23) + j) / 24.0)
                for j in range(6)
            ]
        )
        control_raw = np.vstack([control_raw, extra])
        media_c = control_raw[: train_fin + 1].mean(axis=0)
        desv_c = control_raw[: train_fin + 1].std(axis=0)
        c = (control_raw - media_c) / desv_c

    return zona_frame.Ventana(
        nombre="sintetica",
        index=index,
        z=z,
        raw=raw,
        observado=np.ones((n, 6), dtype=bool),
        target=0.9 * raw + 1.0,
        media=media,
        desv=desv,
        umbrales=UMBRAL6,
        tramos={"train": (0, train_fin), "valid": (train_fin + 1, n - 1)},
        meteo=meteo_z,
        meteo_observado=None if meteo_z is None else np.ones(meteo_z.shape, dtype=bool),
        c=c,
    )


# --- Estados y pares (2.1) ----------------------------------------------------
def test_dimension_del_estado_aumentado():
    assert dmdc.state_dim(_ventana(meteo=9), 72) == 6 * 72 + 9 * 24
    assert dmdc.state_dim(_ventana(meteo=0), 72) == 6 * 72


def test_bloque_de_mp_es_el_de_dmd():
    ventana = _ventana()
    h = 12

    estados = dmdc.states_in(ventana, h, dmdc.METEO_DELAYS - 1, 150)
    mp = dmd.states_in(
        ventana.z, h, dmdc.METEO_DELAYS - 1, 150
    )

    assert np.array_equal(estados[:, : h * 6], mp)
    assert estados.shape[1] == h * 6 + 9 * 24


def test_ningun_par_usa_filas_de_valid():
    pares = dmdc.train_pairs(_ventana(), h=6)

    assert len(pares) > 0
    assert pares.pos.max() == 140
    # La meteo exige 24 retardos: el primer `t+1` utilizable es 24.
    assert pares.pos.min() == 24


def test_peso_solo_con_mp_aunque_la_meteo_sea_alta():
    ventana = _ventana()
    ventana.raw = ventana.raw.copy()
    ventana.raw[50, 0] = 80.0
    ventana.meteo = np.full(ventana.meteo.shape, 1e6)

    pares = dmdc.train_pairs(ventana, h=6, pesos=True)
    peso = dict(zip(pares.pos.tolist(), pares.w.tolist()))

    assert peso[50] == pytest.approx(31.0)
    assert peso[49] == pytest.approx(1.0)
