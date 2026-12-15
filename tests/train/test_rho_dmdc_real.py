"""Test real de `rho_dmdc` (tramo 2, tarea 2.3): una fila de valid y una de test.

Reproduce a mano el rollout de una fila de la campana con calendario y compara
`num` y `quieto` con `rho_dmdc.medidas`. No corre en `make test`.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.ingest.store import Store
from sinca.train import rho_dmdc as rd, zona_frame

ROOT = Path(__file__).resolve().parents[2]
CAMPANA = "dmda-meteo-cal-sin-pesos-20261205-1959"


def _cargar_script():
    path = ROOT / "scripts" / "rho_dmdc.py"
    spec = importlib.util.spec_from_file_location("rho_dmdc_script_real", path)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


@pytest.mark.real
def test_rho_dmdc_real_reproduce_fila_valid_y_test():
    script = _cargar_script()
    data_dir = ROOT / "data" / "training"
    zona_dir = data_dir / CAMPANA / "zona"
    params = script._leer_params(zona_dir)
    store = Store(str(data_dir.parent))
    frame = zona_frame.load(store, entradas=params["entradas"])
    meteo_test = pd.read_parquet(zona_dir / "meteo_test.parquet")
    k = 4
    with np.load(zona_dir / "operadores.npz") as data:
        for nombre, tramo in (("2023-02", "valid"), ("test", "test")):
            ventana = zona_frame.ventana_data(
                frame,
                nombre,
                meteo=meteo_test if nombre == "test" else None,
            )
            K = np.asarray(data[f"{nombre}_K"], dtype=float)
            U = np.asarray(data[f"{nombre}_U"], dtype=float)
            B = np.asarray(data[f"{nombre}_B"], dtype=float)
            prep = script.preparar_tramo(
                ventana,
                tramo,
                params["h"],
                params["m"],
                con_control=True,
            )
            assert prep is not None
            lo, fin, n = prep["lo"], prep["fin"], prep["n"]
            states = prep["states"]
            control = prep["control"]

            m_filas = n - k
            idx = np.arange(lo, lo + m_filas)
            x_t = states[:m_filas]
            x_tk = states[k:]
            obs_t = np.asarray(ventana.observado, dtype=bool)[idx]
            obs_tk = np.asarray(ventana.observado, dtype=bool)[idx + k]
            real_tk = np.asarray(ventana.raw, dtype=float)[idx + k, : rd.MP_SERIES]
            ok = (
                np.isfinite(x_t).all(axis=1)
                & np.isfinite(x_tk).all(axis=1)
                & obs_t.all(axis=1)
                & obs_tk.all(axis=1)
                & np.isfinite(real_tk).all(axis=1)
                & np.isfinite(control[:m_filas, :k]).all(axis=(1, 2))
            )
            assert ok.any(), f"sin filas utiles en {nombre}/{tramo}"
            i = int(np.flatnonzero(ok)[0])
            t_abs = lo + i

            # Rollout a mano con `matrix_power` (ecuacion de `dmdc.predict`).
            x_manual = states[i]
            real_manual = states[i + k]
            red = (x_manual @ U) @ np.linalg.matrix_power(K.T, k)
            for j in range(k):
                red = (
                    red
                    + ventana.c[t_abs + j]
                    @ B.T
                    @ np.linalg.matrix_power(K.T, k - 1 - j)
                )
            x_hat_manual = red @ U.T

            # El mismo paso con `rd.rollout` sobre la sola fila.
            control_fila = rd.control_pasos(
                ventana.c, np.array([t_abs]), rd.MAX_K
            )
            x_hat_rd = rd.rollout(
                states[i : i + 1],
                K,
                U,
                B=B,
                control=control_fila,
                pasos=(k,),
            )[k][0]
            assert np.allclose(x_hat_manual, x_hat_rd, rtol=1e-6, atol=1e-5)

            medidas = rd.medidas(
                x_manual[None, :], x_hat_manual[None, :], real_manual[None, :]
            )
            for version, columnas in (
                ("completo", slice(None)),
                ("mp", slice(0, rd.MP_SERIES)),
            ):
                num = (
                    (x_hat_manual[columnas] - real_manual[columnas]) ** 2
                ).sum()
                quieto = (
                    (x_manual[columnas] - real_manual[columnas]) ** 2
                ).sum()
                num_rd, quieto_rd = medidas[version]
                assert num_rd[0] == pytest.approx(num, rel=1e-10)
                assert quieto_rd[0] == pytest.approx(quieto, rel=1e-10)

            # La fila entra con la mascara de 1.2 y la zona de `t`.
            valida = rd.mascara_filas(
                idx,
                lo,
                fin,
                k,
                x_t,
                x_tk,
                obs_t,
                obs_tk,
                real_tk,
                control=control[:m_filas],
            )
            assert valida[i]
            assert rd.zona_de(ventana.index[idx[i : i + 1]])[0] in rd.ZONAS
