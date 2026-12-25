"""Tests de `calc/redes_dinamica.py`: modos, amplitudes y precálculo de redes."""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from sinca.dashboard.calc import (
    atribucion,
    dmd_shap,
    familias,
    modes,
    precalc,
    redes_dinamica,
)
from sinca.ingest.store import Store
from sinca.train import aedmd, config, koopman_hp, modos as train_modos, zona_frame

ROOT = Path(__file__).resolve().parents[2]


def _cargar_script():
    path = ROOT / "scripts" / "precalc_redes.py"
    spec = importlib.util.spec_from_file_location("precalc_redes_din", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


precalc_redes = _cargar_script()

VENTANAS = ["2025-11", "2025-12", "test"]
CLAVE_KHP = "rl-khp-din-20260101-0006"
CLAVE_AE = "rl-ae-din-20260101-0007"


@pytest.fixture()
def copia(datos_sinteticos, tmp_path):
    """Copia del `data/` sintético con `precalc/` limpio."""
    destino = tmp_path / "data"
    shutil.copytree(datos_sinteticos["root"], destino)
    carpeta = destino / precalc.PRECALC_DIR
    if carpeta.exists():
        shutil.rmtree(carpeta)
    return destino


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


# --- Script de precálculo: dinámica de Koopman y AE ---------------------------
def _matriz_estable(d: int, seed: int = 0) -> np.ndarray:
    """`A` real estable con 2x2 de giro conocidos, conjugada por una ortogonal."""
    rng = np.random.default_rng(seed)
    bloques = np.zeros((d, d))
    for j, i in enumerate(range(0, d - 2, 2)):
        r = 0.95 - 0.0005 * j
        theta = 2.0 * np.pi / (24.0 + 2.0 * j)
        bloques[i : i + 2, i : i + 2] = r * np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )
    bloques[d - 2, d - 2] = 0.8
    bloques[d - 1, d - 1] = 0.6
    q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    return q @ bloques @ q.T


def _shap_falso() -> dmd_shap.Shap:
    grupos = dmd_shap.grupos(config.ALL_SERIES, h=2)
    valores = np.ones((1, len(config.ALL_SERIES), len(grupos)))
    return dmd_shap.Shap(
        campana="c",
        horas=pd.DatetimeIndex(["2026-01-01"], tz="America/Santiago"),
        shap=valores,
        media=np.zeros(len(config.ALL_SERIES)),
        desv=np.ones(len(config.ALL_SERIES)),
        predicho=np.ones((1, len(config.ALL_SERIES))),
        grupos=grupos,
        salidas=tuple(config.ALL_SERIES),
    )


def _fijar_atribucion(monkeypatch) -> None:
    shap = _shap_falso()
    meta = {"metodo": atribucion.METODO, "horas": 1}
    monkeypatch.setattr(
        atribucion,
        "calcular",
        lambda directory, clave, frames=None: (shap, meta),
    )
    monkeypatch.setattr(redes_dinamica, "ventanas", lambda: list(VENTANAS))


def _crear_campana(ruta: Path, nombre: str, modelo: str, params: dict) -> Path:
    folder = ruta / "training" / nombre
    zona = folder / "zona"
    (zona / "redes").mkdir(parents=True)
    frame = zona_frame.load(Store(str(ruta)), entradas=params["entradas"])
    entradas = list(params["entradas"])
    control = list(frame.calendario.columns) if frame.calendario is not None else []
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "nombre": nombre.rsplit("-", 2)[0],
                "modelo": modelo,
                "params": params,
                "series": config.ZONA,
            }
        ),
        encoding="utf-8",
    )
    (zona / "params.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "run": config.ZONA,
                "modelo": modelo,
                "params": params,
                "elegida": {"h": params["h"], "m": params["m"]},
                "entradas": entradas,
                "dim_estado": 6 * params["h"] + 5 * params["m"],
                "meteo": list(frame.meteo.columns) if frame.meteo is not None else [],
                "control": control,
                "retardos_meteo": params["m"],
            }
        ),
        encoding="utf-8",
    )
    return folder


def _crear_campana_koopman(ruta: Path) -> tuple[str, dict[str, np.ndarray]]:
    h, m = 2, 2
    params = {"h": h, "m": m, "entradas": ["meteo"], "decoder": "mlp"}
    folder = _crear_campana(ruta, CLAVE_KHP, "koopman_hp", params)
    zona = folder / "zona"
    dim = 6 * h + 5 * m
    redes: dict[str, np.ndarray] = {}
    for k, ventana in enumerate(VENTANAS):
        torch.manual_seed(100 + k)
        rng = np.random.default_rng(200 + k)
        V = rng.normal(size=(dim, koopman_hp.D_V))
        A = _matriz_estable(koopman_hp.D_HP, seed=300 + k)
        red = koopman_hp.build_net_hp(
            decoder="mlp",
            h=h,
            m=m,
            d=koopman_hp.D_HP,
            aumentado=True,
            V=V,
            capas=[8, 4],
            dropout=0.0,
        )
        red.eval()
        dinamica = koopman_hp.DinamicaRidge(
            koopman_hp.D_HP, A_init=A, con_aumentado=True
        )
        meta = {
            "ventana": ventana,
            "semilla": 0,
            "corte": 30,
            "decoder": "mlp",
            "h": h,
            "m": m,
            "d": koopman_hp.D_HP,
            "aumentado": True,
            "entradas": ["meteo"],
        }
        archivo = koopman_hp.nombre_red_busqueda(
            ventana, "x1_sigmoide", 0, 30
        )
        (zona / "redes" / archivo).write_bytes(
            koopman_hp.serializar_red(red, dinamica, V=V, meta=meta)
        )
        redes[ventana] = A
    return folder.name, redes


def _crear_campana_ae(ruta: Path) -> str:
    h, m, d = 2, 2, 4
    params = {
        "entradas": ["meteo"],
        "encoder": "mlp",
        "beta": 0.0,
        "h": h,
        "m": m,
        "semillas": 3,
        "seed": 0,
    }
    folder = _crear_campana(ruta, CLAVE_AE, "ae_dmd", params)
    zona = folder / "zona"
    arrays: dict[str, np.ndarray] = {}
    for k, ventana in enumerate(VENTANAS):
        torch.manual_seed(400 + k)
        red = aedmd.build_net("mlp", h, m, d)
        with torch.no_grad():
            red.dec[-1].weight.mul_(0.05)
            red.dec[-1].bias.mul_(0.05)
        red.eval()
        A = _matriz_estable(d, seed=500 + k)
        meta = {
            "ventana": ventana,
            "semilla": 0,
            "corte": 30,
            "encoder": "mlp",
            "h": h,
            "m": m,
            "d": d,
            "entradas": ["meteo"],
            "A": A.tolist(),
            "B": None,
        }
        archivo = aedmd.nombre_red_ae(ventana, 0, 30)
        (zona / "redes" / archivo).write_bytes(
            aedmd.serializar_red_ae(red, meta)
        )
        arrays[f"{ventana}_s0_A"] = A
    np.savez(zona / "operadores.npz", **arrays)
    return folder.name


def test_script_dinamica_koopman(copia, monkeypatch):
    nombre, redes = _crear_campana_koopman(copia)
    _fijar_atribucion(monkeypatch)

    resultado = precalc_redes.procesar(copia, nombre)

    assert resultado["errores"] == []
    assert resultado["hechos"] == [
        *atribucion.ARCHIVOS,
        *redes_dinamica.ARCHIVOS_KOOPMAN,
    ]
    for archivo in redes_dinamica.ARCHIVOS_KOOPMAN:
        assert precalc.ruta(copia, nombre, archivo).is_file()

    ventanas_df = pd.read_parquet(
        precalc.ruta(copia, nombre, precalc.VENTANAS_FILE)
    )
    pares_df = pd.read_parquet(
        precalc.ruta(copia, nombre, precalc.PARES_FILE)
    )
    preparado = familias.armar(ventanas_df, pares_df)
    assert [v.nombre for v in preparado.ventanas] == VENTANAS
    assert list(pares_df.columns) == list(familias.PARES_COLUMNS)
    assert not pares_df.empty

    with np.load(precalc.ruta(copia, nombre, precalc.FORMAS_FILE)) as datos:
        formas = {clave: datos[clave] for clave in datos.files}
    assert set(formas) == set(VENTANAS)
    con_phi = familias.con_formas(preparado.ventanas[0], formas[VENTANAS[0]])
    tabla_forma = familias.forma(con_phi, 0, h=2, n_meteo=5, m=2)
    assert list(tabla_forma.columns) == list(familias.FORMA_COLUMNS)
    assert len(tabla_forma) == 2 * 6 + 2 * 5

    energia = pd.read_parquet(
        precalc.ruta(copia, nombre, precalc.ENERGIA_FILE)
    )
    assert list(energia.columns) == ["banda", "modo", *modes.ENERGIA_COLUMNS]
    reparto = pd.read_parquet(
        precalc.ruta(copia, nombre, precalc.REPARTO_FILE)
    )
    assert list(reparto.columns) == list(modes.REPARTO_COLUMNS)
    assert set(reparto["ventana"]) == set(VENTANAS)
    for ventana, bloque in reparto.groupby("ventana"):
        np.testing.assert_allclose(bloque["pct"].sum(), 100.0, atol=1e-9)

    condicion = json.loads(
        precalc.ruta(copia, nombre, precalc.CONDICION_FILE).read_text(
            encoding="utf-8"
        )
    )
    assert set(condicion) == set(VENTANAS)
    for ventana in VENTANAS:
        np.testing.assert_allclose(
            condicion[ventana],
            modes.condicion(redes[ventana]),
            rtol=1e-5,
            atol=1e-8,
        )

    fuentes = json.loads(
        precalc.ruta(copia, nombre, precalc.FUENTES_FILE).read_text(
            encoding="utf-8"
        )
    )
    for ventana in VENTANAS:
        archivo = koopman_hp.nombre_red_busqueda(
            ventana, "x1_sigmoide", 0, 30
        )
        assert f"training/{nombre}/zona/redes/{archivo}" in fuentes


def test_script_dinamica_ae(copia, monkeypatch):
    nombre = _crear_campana_ae(copia)
    _fijar_atribucion(monkeypatch)

    resultado = precalc_redes.procesar(copia, nombre)

    assert resultado["errores"] == []
    assert resultado["hechos"] == [
        *atribucion.ARCHIVOS,
        *redes_dinamica.ARCHIVOS_AE,
    ]
    for archivo in redes_dinamica.ARCHIVOS_AE:
        assert precalc.ruta(copia, nombre, archivo).is_file()
    for archivo in (
        precalc.VENTANAS_FILE,
        precalc.PARES_FILE,
        precalc.FORMAS_FILE,
    ):
        assert not precalc.ruta(copia, nombre, archivo).exists()

    energia = pd.read_parquet(
        precalc.ruta(copia, nombre, precalc.ENERGIA_FILE)
    )
    assert list(energia.columns) == ["banda", "modo", *modes.ENERGIA_COLUMNS]
    assert set(energia["ventana"]) == set(VENTANAS)
    reparto = pd.read_parquet(
        precalc.ruta(copia, nombre, precalc.REPARTO_FILE)
    )
    assert set(reparto["ventana"]) == set(VENTANAS)
    for ventana, bloque in reparto.groupby("ventana"):
        np.testing.assert_allclose(bloque["pct"].sum(), 100.0, atol=1e-9)
    condicion = json.loads(
        precalc.ruta(copia, nombre, precalc.CONDICION_FILE).read_text(
            encoding="utf-8"
        )
    )
    assert set(condicion) == set(VENTANAS)
    fuentes = json.loads(
        precalc.ruta(copia, nombre, precalc.FUENTES_FILE).read_text(
            encoding="utf-8"
        )
    )
    for ventana in VENTANAS:
        archivo = aedmd.nombre_red_ae(ventana, 0, 30)
        assert f"training/{nombre}/zona/redes/{archivo}" in fuentes
    assert f"training/{nombre}/zona/operadores.npz" in fuentes
