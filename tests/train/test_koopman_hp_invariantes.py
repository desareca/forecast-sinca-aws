"""Invariantes de `koopman_hp` tras entrenar (design 18, D59).

Corre dentro de `make test` (sin marca `real`): es la garantia de que la
dinamica modal, `P` y el estado aumentado siguen sanos en cada corte. Este
archivo debe seguir verde en cada `make test` posterior.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from sinca.train import dmdc, zona_frame

TZ = "America/Santiago"
UMBRAL6 = np.array([50.0, 150.0, 50.0, 150.0, 50.0, 150.0])


def _ventana(n: int = 260, train_fin: int = 200):
    """Ventana sintetica `[MP 6 ; meteo 5]` con rango suficiente para V_r."""
    index = pd.date_range(pd.Timestamp("2025-01-01", tz=TZ), periods=n, freq="h")
    horas = np.arange(n, dtype=float)
    rng = np.random.default_rng(0)
    raw = np.column_stack(
        [10.0 + 3.0 * np.sin(2 * np.pi * horas / 24.0 + i) + i for i in range(6)]
    )
    raw = raw + 0.1 * rng.standard_normal(raw.shape)
    media = raw[: train_fin + 1].mean(axis=0)
    desv = raw[: train_fin + 1].std(axis=0)
    z = (raw - media) / desv
    met_raw = np.column_stack(
        [5.0 + 2.0 * np.cos(2 * np.pi * horas / 24.0 + j) for j in range(5)]
    )
    meteo = (met_raw - met_raw[: train_fin + 1].mean(axis=0)) / met_raw[
        : train_fin + 1
    ].std(axis=0)
    return zona_frame.Ventana(
        nombre="invariantes",
        index=index,
        z=z,
        raw=raw,
        observado=np.ones((n, 6), dtype=bool),
        target=0.9 * raw + 1.0,
        media=media,
        desv=desv,
        umbrales=UMBRAL6,
        tramos={"train": (0, train_fin), "valid": (train_fin + 1, n - 1)},
        meteo=meteo,
        meteo_observado=np.ones(meteo.shape, dtype=bool),
        c=None,
    )


@pytest.mark.parametrize("param_r", ["sigmoide", "exp"])
@pytest.mark.parametrize("aumentado", [False, True])
def test_invariantes_tras_fit_hp(aumentado, param_r):
    torch = pytest.importorskip("torch")
    from sinca.train import koopman_hp

    koopman_hp.limpiar_cache_v()
    v = _ventana()
    config = {
        "h": 12,
        "m": 2,
        "d": koopman_hp.D_HP,
        "decoder": "lineal",
        "aumentado": aumentado,
    }
    pares = dmdc.train_pairs(v, 12, m=2)
    red, _curva = koopman_hp.calentar_hp(pares, v, config, seed=0, epocas=1)
    pre = koopman_hp.iniciar_hp(red, pares, config)
    modal = pre["modal"]
    red = copy.deepcopy(pre["red"])
    dinamica = koopman_hp.DinamicaHP(
        int(np.asarray(modal["P"]).shape[0]),
        n2=modal["n2"],
        n1=modal["n1"],
        param_r=param_r,
        con_aumentado=aumentado,
        P_init=modal["P"],
        B_init=pre["B_r"],
        r_init=modal["r"],
        theta_init=modal["theta"],
    )
    p_antes = dinamica.P.detach().clone()
    capturas: dict[int, tuple] = {}

    def en_corte(epoca, red_corte, din_corte):
        capturas[int(epoca)] = (red_corte, din_corte)

    koopman_hp.fit_hp(
        red, dinamica, pares, v, config, 2, 0, cortes=(1, 2), en_corte=en_corte
    )
    assert set(capturas) == {1, 2}
    x = torch.tensor(np.asarray(pares.x0, dtype=float), dtype=torch.float32)
    for epoca, (red_corte, din_corte) in capturas.items():
        valores = np.abs(np.linalg.eigvals(din_corte.matriz().detach().numpy()))
        assert float(valores.max()) < 1.0
        assert np.isfinite(din_corte.cond_P())
        assert din_corte.P.dtype == torch.float64
        assert din_corte.inversa().dtype == torch.float64
        assert din_corte.matriz().dtype == torch.float64
        if aumentado:
            with torch.no_grad():
                z = red_corte.encode(x)
            assert float(
                (z[:, : koopman_hp.D_V] - x @ red_corte.V).abs().max()
            ) < 1e-6

    if aumentado:
        assert float((dinamica.P.detach() - p_antes).abs().max()) > 0
    else:
        assert np.allclose(dinamica.P.detach().numpy(), p_antes.numpy())
