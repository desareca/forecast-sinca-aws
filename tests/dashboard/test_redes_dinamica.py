"""Tests de `calc/redes_dinamica.py`: modos, amplitudes y precálculo de redes."""
from __future__ import annotations

import numpy as np

from sinca.dashboard.calc import redes_dinamica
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
