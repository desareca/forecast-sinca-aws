"""Tests de `calc/redes_dinamica.py`: modos, amplitudes y precálculo de redes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sinca.dashboard.calc import modes, redes_dinamica
from sinca.train import koopman_hp, modos as train_modos


def _sistema_lineal(d: int = None, n_estado: int = 10, seed: int = 0):
    """`A` real con autovalores conocidos y `V` de `V_r`."""
    d = koopman_hp.D_HP if d is None else d
    angulo = 2.0 * np.pi

    def giro(r: float, periodo: float) -> np.ndarray:
        theta = angulo / periodo
        return r * np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )

    bloques = np.zeros((d, d))
    bloques[0, 0] = 0.90
    bloques[1:3, 1:3] = giro(0.95, 24.0)
    bloques[3:5, 3:5] = giro(0.85, 12.0)
    resto = np.linspace(0.02, 0.60, d - 5)
    bloques[5:, 5:] = np.diag(resto)
    conocidos = np.array(
        [
            0.90,
            0.95 * np.exp(1j * angulo / 24.0),
            0.95 * np.exp(-1j * angulo / 24.0),
            0.85 * np.exp(1j * angulo / 12.0),
            0.85 * np.exp(-1j * angulo / 12.0),
        ]
    )
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    A = q @ bloques @ q.T
    V = rng.normal(size=(n_estado, koopman_hp.D_V))
    return A, V, conocidos, rng


def test_koopman_autovalores_phi_y_pesos():
    A, V, conocidos, _ = _sistema_lineal()

    ventana, lambdas, W = redes_dinamica.koopman(A, V, "test")

    valores, vectores = np.linalg.eig(A)
    orden = train_modos.ordered_indices(valores)
    esperados = valores[orden]
    np.testing.assert_allclose(lambdas, esperados, rtol=0, atol=1e-10)
    np.testing.assert_allclose(W, vectores[:, orden], rtol=0, atol=1e-10)
    for valor in conocidos:
        assert np.min(np.abs(lambdas - valor)) < 1e-8

    mascara = esperados.imag >= 0
    assert np.all(ventana.lambdas.imag >= 0)
    np.testing.assert_array_equal(
        ventana.k, np.arange(len(esperados))[mascara]
    )
    np.testing.assert_allclose(
        ventana.lambdas, esperados[mascara], rtol=0, atol=1e-10
    )

    phi = V @ vectores[:, orden][: koopman_hp.D_V, :][:, mascara]
    normas = np.linalg.norm(phi, axis=0, keepdims=True)
    esperadas = np.divide(phi, normas, out=np.zeros_like(phi), where=normas > 0)
    np.testing.assert_allclose(ventana.formas, esperadas, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        np.linalg.norm(ventana.formas, axis=0),
        np.where(normas.ravel() > 0, 1.0, 0.0),
        atol=1e-12,
    )

    pesos = train_modos.pesos_serie(ventana.formas, 6)
    np.testing.assert_allclose(ventana.pesos, pesos, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ventana.pesos.sum(axis=0), 1.0, atol=1e-12)


def test_ventanas_son_las_37_de_valid_y_test():
    nombres = redes_dinamica.ventanas()
    assert len(nombres) == 37
    assert nombres[0] == "2023-01"
    assert nombres[-2] == "2025-12"
    assert nombres[-1] == "test"


# --- Amplitudes, energía, reparto y condición ---------------------------------
def _autovalores_ordenados(escala: float = 1.0) -> np.ndarray:
    valores = np.array(
        [
            0.9,
            0.8 * np.exp(1j * 0.3),
            0.8 * np.exp(-1j * 0.3),
            0.7 * np.exp(1j * 0.5),
            0.7 * np.exp(-1j * 0.5),
            0.6 * np.exp(1j * 1.2),
            0.6 * np.exp(-1j * 1.2),
            0.4,
        ],
        dtype=complex,
    ) * float(escala)
    return valores[train_modos.ordered_indices(valores)]


def _horario() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(
        [
            "2026-05-02 10:00",
            "2026-07-15 12:00",
            "2026-04-01 00:00",
            "2026-03-31 23:00",
            "2026-09-16 00:00",
            "2026-12-25 10:00",
        ],
        tz="America/Santiago",
    )


def test_amplitudes_y_energia_contra_calculo_directo():
    lambdas = _autovalores_ordenados()
    rng = np.random.default_rng(5)
    d = len(lambdas)
    W = rng.normal(size=(d, d))
    z0 = rng.normal(size=(6, d))
    horario = _horario()

    k, gec, resto = redes_dinamica.amplitudes(lambdas, W, z0, horario)

    b = np.linalg.solve(W, z0.T).T
    energia = np.abs(b) ** 2
    flags = train_modos.gec_flags(horario)
    assert flags.tolist() == [True, True, True, False, False, False]
    directo_gec = energia[flags].mean(axis=0)
    directo_resto = energia[~flags].mean(axis=0)
    mascara = lambdas.imag >= 0
    np.testing.assert_array_equal(k, np.arange(d)[mascara])
    np.testing.assert_allclose(gec, directo_gec[mascara], rtol=0, atol=1e-12)
    np.testing.assert_allclose(resto, directo_resto[mascara], rtol=0, atol=1e-12)


def test_energia_reparto_y_condicion_con_funciones_dmd():
    rng = np.random.default_rng(7)
    frames, temporadas = [], []
    for escala, nombre in ((1.0, "2025-11"), (0.9, "test")):
        lambdas = _autovalores_ordenados(escala)
        W = rng.normal(size=(len(lambdas), len(lambdas)))
        k, gec, resto = redes_dinamica.amplitudes(
            lambdas, W, rng.normal(size=(6, len(lambdas))), _horario()
        )
        mascara = lambdas.imag >= 0
        pesos = rng.uniform(0.1, 1.0, size=(6, int(mascara.sum())))
        pesos /= pesos.sum(axis=0, keepdims=True)
        frames.append(
            redes_dinamica.filas_modos(nombre, lambdas[mascara], k, pesos)
        )
        temporadas.append(redes_dinamica.filas_temporada(nombre, k, gec, resto))
    frame = pd.concat(frames, ignore_index=True)
    temporada = pd.concat(temporadas, ignore_index=True)

    energia, reparto = redes_dinamica.energia_reparto(frame, temporada)

    assert list(energia.columns) == ["banda", "modo", *modes.ENERGIA_COLUMNS]
    assert not energia.empty
    for fila in energia.itertuples(index=False):
        directa = temporada[
            (temporada["ventana"] == fila.ventana)
            & (temporada["k"] == int(fila.k))
        ].iloc[0]
        assert fila.gec == directa["energia_gec"]
        assert fila.resto == directa["energia_resto"]
        assert fila.total == directa["energia_gec"] + directa["energia_resto"]
        esperado_pct = (
            100.0 * fila.gec / fila.total if fila.total > 0 else float("nan")
        )
        np.testing.assert_allclose(fila.pct_gec, esperado_pct, equal_nan=True)

    assert list(reparto.columns) == list(modes.REPARTO_COLUMNS)
    for ventana, bloque in reparto.groupby("ventana"):
        np.testing.assert_allclose(bloque["pct"].sum(), 100.0, atol=1e-9)
