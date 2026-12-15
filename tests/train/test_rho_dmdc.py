"""Tests sinteticos de `rho_dmdc` (tramo 1: design 3-8, D62)."""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.train import dmdc, gec, rho_dmdc as rd, zona_frame

ROOT = Path(__file__).resolve().parents[2]


def _cargar_script():
    path = ROOT / "scripts" / "rho_dmdc.py"
    spec = importlib.util.spec_from_file_location("rho_dmdc_script", path)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo

TZ = "America/Santiago"


def _ortonormal(dim: int, r: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(dim, r)))
    return q


def _trayectoria(
    n: int,
    K: np.ndarray,
    B: np.ndarray | None,
    control: np.ndarray | None,
    seed: int = 1,
) -> np.ndarray:
    """Estados reducidos `z_0 .. z_(n-1)` con la dinamica exacta."""
    rng = np.random.default_rng(seed)
    r = K.shape[0]
    z = np.empty((n, r))
    z[0] = rng.normal(size=r)
    for i in range(n - 1):
        z[i + 1] = z[i] @ K.T
        if B is not None:
            z[i + 1] += control[i] @ B.T
    return z


# --- 1.1 Rollout y medidas (design 3 y 5) ------------------------------------
@pytest.mark.parametrize("con_b", [False, True])
def test_rho_cero_con_dinamica_exacta(con_b):
    r, dim, n, q = 3, 10, 8, 2
    rng = np.random.default_rng(5)
    K = rng.normal(size=(r, r)) * 0.4
    B = rng.normal(size=(r, q)) * 0.3 if con_b else None
    U = _ortonormal(dim, r, seed=2)
    control_flat = rng.normal(size=(n + rd.MAX_K, q))
    z = _trayectoria(
        n + rd.MAX_K,
        K,
        B,
        control_flat if con_b else None,
        seed=3,
    )
    states = z[:n] @ U.T
    control = (
        rd.control_pasos(control_flat, np.arange(n), rd.MAX_K) if con_b else None
    )

    salida = rd.rollout(states, K, U, B=B, control=control)
    num_mp = quieto_mp = 0.0
    for k in rd.K_PASOS:
        futuro = z[k : k + n] @ U.T
        assert np.allclose(salida[k], futuro, atol=1e-10)
        medidas = rd.medidas(states, salida[k], futuro)
        num, quieto = medidas["mp"]
        num_mp += float(num.sum())
        quieto_mp += float(quieto.sum())
    assert rd.rho_valor(num_mp, quieto_mp) == pytest.approx(0.0, abs=1e-12)


def test_rho_uno_con_k_identidad_sin_control():
    r, dim, n = 4, 8, 6
    rng = np.random.default_rng(7)
    U = _ortonormal(dim, r, seed=4)
    z = rng.normal(size=(n, r))
    states = z @ U.T
    futuro = rng.normal(size=(n, dim))
    K = np.eye(r)

    salida = rd.rollout(states, K, U, B=None, control=None)
    for k in rd.K_PASOS:
        x_hat = salida[k]
        medidas = rd.medidas(states, x_hat, futuro)
        for version in rd.VERSIONES:
            num, quieto = medidas[version]
            assert np.allclose(num, quieto)
            assert rd.rho_valor(float(num.sum()), float(quieto.sum())) == pytest.approx(
                1.0
            )


def test_medidas_a_mano_y_bloque_mp_solo_primeras_seis():
    x_t = np.array([[1.0, 0, 0, 0, 0, 0, 10.0, 20.0]])
    x_futuro = np.array([[2.0, 0, 0, 0, 0, 0, 12.0, 25.0]])
    x_hat = np.array([[1.5, 0, 0, 0, 0, 0, 11.0, 22.0]])

    medidas = rd.medidas(x_t, x_hat, x_futuro)
    num_mp, quieto_mp = medidas["mp"]
    num_full, quieto_full = medidas["completo"]
    assert num_mp[0] == pytest.approx(0.25)
    assert quieto_mp[0] == pytest.approx(1.0)
    assert num_full[0] == pytest.approx(10.25)
    assert quieto_full[0] == pytest.approx(30.0)

    # Cambiar columnas fuera del bloque MP no altera la version MP.
    x_hat_otro = x_hat.copy()
    x_hat_otro[0, 6:] += 100.0
    medidas_otro = rd.medidas(x_t, x_hat_otro, x_futuro)
    assert medidas_otro["mp"][0][0] == pytest.approx(num_mp[0])
    assert medidas_otro["mp"][1][0] == pytest.approx(quieto_mp[0])
    assert medidas_otro["completo"][0][0] != pytest.approx(num_full[0])

    # El bloque MP de `states_in` son las 6 primeras columnas: el instante t.
    index = pd.date_range("2025-01-01", periods=6, freq="h", tz=TZ)
    z = np.arange(36, dtype=float).reshape(6, 6)
    ventana = zona_frame.Ventana(
        nombre="sintetica",
        index=index,
        z=z,
        raw=z,
        observado=np.ones(z.shape, dtype=bool),
        target=z,
        media=np.zeros(6),
        desv=np.ones(6),
        umbrales=np.ones(6),
        tramos={},
    )
    estados = dmdc.states_in(ventana, h=2, ini=1, fin=4)
    assert np.array_equal(estados[:, : rd.MP_SERIES], z[1:5])
    assert rd.MP_SERIES == 6


def test_paso_k_coincide_con_dmdc_rollout_regressors():
    r, dim, n, q = 3, 8, 5, 2
    rng = np.random.default_rng(11)
    A = rng.normal(size=(r, r)) * 0.5
    B = rng.normal(size=(r, q)) * 0.5
    U = _ortonormal(dim, r, seed=8)
    states = rng.normal(size=(n, dim))
    control_flat = rng.normal(size=(n + rd.MAX_K, q))
    control = rd.control_pasos(control_flat, np.arange(n), rd.MAX_K)

    todos = rd.rollout(states, A, U, B=B, control=control, pasos=tuple(range(1, 25)))
    reducido = states @ U
    for k in range(1, rd.MAX_K + 1):
        manual = reducido @ np.linalg.matrix_power(A, k).T
        for j in range(k):
            manual += (
                control[:, j]
                @ B.T
                @ np.linalg.matrix_power(A, k - 1 - j).T
            )
        assert np.allclose(todos[k], manual @ U.T, atol=1e-10)

        # La media de los pasos 1..k es el predict de dmdc (P y Q_j).
        P, Q = dmdc.rollout_regressors(A, B, steps=k)
        red = reducido @ P.T
        for j in range(k):
            red += control[:, j] @ Q[j].T
        media_pasos = np.mean([todos[s] for s in range(1, k + 1)], axis=0)
        assert np.allclose(media_pasos, red @ U.T, atol=1e-10)


# --- 1.2 Seleccion de filas y zona (design 4) --------------------------------
def test_mascara_filas_y_borde_fin_menos_k():
    n, dim, lo, fin, k = 11, 8, 1, 10, 2
    t_pos = np.arange(n)
    estado_t = np.ones((n, dim))
    estado_tk = np.ones((n, dim))
    observado_t = np.ones((n, 6), dtype=bool)
    observado_tk = np.ones((n, 6), dtype=bool)
    real_mp_tk = np.ones((n, 6))
    control = np.ones((n, k, 1))

    estado_t[2, 0] = np.nan
    observado_t[3, 0] = False
    estado_tk[4, 1] = np.nan
    observado_tk[5, 0] = False
    control[6, 1, 0] = np.nan
    real_mp_tk[7, 0] = np.nan

    mask = rd.mascara_filas(
        t_pos,
        lo,
        fin,
        k,
        estado_t,
        estado_tk,
        observado_t,
        observado_tk,
        real_mp_tk,
        control=control,
    )
    esperada = np.zeros(n, dtype=bool)
    esperada[1] = True  # fila valida
    esperada[8] = True  # borde fin - k = 8
    np.testing.assert_array_equal(mask, esperada)
    assert mask[8]
    assert not mask[9]


def test_zona_gec_y_fuera_por_hora_local_de_t():
    stamps = pd.DatetimeIndex(
        ["2025-05-15 12:00", "2025-01-15 12:00"], tz=TZ
    )
    zonas = rd.zona_de(stamps)
    assert list(zonas) == [gec.ZONA_GEC, gec.ZONA_FUERA]


# --- 1.3 Agregacion y regla D62 (design 6 y 8) -------------------------------
def test_sumas_y_rho_a_mano_zonas_separadas_y_juntas():
    medidas = {
        "mp": (np.array([4.0, 9.0]), np.array([16.0, 4.0])),
        "completo": (np.array([8.0, 3.0]), np.array([32.0, 9.0])),
    }
    valida = np.array([True, True])
    zona = np.array([gec.ZONA_GEC, gec.ZONA_FUERA])

    filas = rd.sumas_celda(
        medidas, valida, zona, ventana="2023-05", tramo="valid", k=4, campana="c1"
    )
    sumas = pd.DataFrame(filas)
    assert set(sumas["version"]) == {"mp", "completo"}
    assert set(sumas["zona"]) == {gec.ZONA_GEC, gec.ZONA_FUERA}

    mp_gec = sumas[
        (sumas["version"] == "mp") & (sumas["zona"] == gec.ZONA_GEC)
    ].iloc[0]
    assert mp_gec["num"] == pytest.approx(4.0)
    assert mp_gec["quieto"] == pytest.approx(16.0)
    assert mp_gec["n"] == 1

    gec_rho = rd.rho_por_ventana(sumas, zona=gec.ZONA_GEC)
    fuera_rho = rd.rho_por_ventana(sumas, zona=gec.ZONA_FUERA)
    juntas = rd.rho_por_ventana(sumas, zona=None)
    assert gec_rho.loc[gec_rho["version"] == "mp", "rho"].iloc[0] == pytest.approx(
        0.5
    )
    assert fuera_rho.loc[fuera_rho["version"] == "mp", "rho"].iloc[0] == pytest.approx(
        1.5
    )
    assert juntas.loc[juntas["version"] == "mp", "rho"].iloc[0] == pytest.approx(
        math.sqrt((4.0 + 9.0) / (16.0 + 4.0))
    )


def test_mediana_entre_ventanas():
    sumas = pd.DataFrame(
        [
            {"campana": "c1", "ventana": "2023-01", "tramo": "valid", "k": 4,
             "zona": "gec", "version": "mp", "num": 0.64, "quieto": 1.0, "n": 1},
            {"campana": "c1", "ventana": "2023-02", "tramo": "valid", "k": 4,
             "zona": "gec", "version": "mp", "num": 1.44, "quieto": 1.0, "n": 1},
            {"campana": "c1", "ventana": "2023-03", "tramo": "valid", "k": 4,
             "zona": "gec", "version": "mp", "num": 4.0, "quieto": 1.0, "n": 1},
        ]
    )
    mediana = rd.mediana_rho(
        sumas,
        zona=None,
        claves=("campana", "tramo", "k", "version"),
    )
    assert mediana.iloc[0]["rho"] == pytest.approx(1.2)


def _sumas_escenario(
    r_test: float, r_valid: float, con_completo: bool = False
) -> pd.DataFrame:
    """Sumas sinteticas que dan `M_test` y `M_valid` exactos (GEC y fuera)."""
    filas: list[dict] = []
    for k in rd.K_REGLA:
        for zona in (gec.ZONA_GEC, gec.ZONA_FUERA):
            if con_completo:
                filas.append(
                    {"campana": "c1", "ventana": "test", "tramo": "test", "k": k,
                     "zona": zona, "version": "completo", "num": 100.0,
                     "quieto": 1.0, "n": 1}
                )
            filas.append(
                {"campana": "c1", "ventana": "test", "tramo": "test", "k": k,
                 "zona": zona, "version": "mp", "num": r_test**2,
                 "quieto": 1.0, "n": 1}
            )
            for ventana in ("2023-01", "2023-02", "2023-03"):
                if con_completo:
                    filas.append(
                        {"campana": "c1", "ventana": ventana, "tramo": "valid",
                         "k": k, "zona": zona, "version": "completo", "num": 100.0,
                         "quieto": 1.0, "n": 1}
                    )
                filas.append(
                    {"campana": "c1", "ventana": ventana, "tramo": "valid",
                     "k": k, "zona": zona, "version": "mp", "num": r_valid**2,
                     "quieto": 1.0, "n": 1}
                )
    return pd.DataFrame(filas)


def test_d62_ambos_bajo_uno_sigue():
    resultado = rd.regla_d62(_sumas_escenario(0.92, 0.95), campana="c1")
    assert resultado["m_test"] == pytest.approx(0.92)
    assert resultado["m_valid"] == pytest.approx(0.95)
    assert resultado["veredicto"] == rd.VEREDICTO_SIGUE


def test_d62_ambos_sobre_uno_se_cierra():
    resultado = rd.regla_d62(_sumas_escenario(1.04, 1.02), campana="c1")
    assert resultado["m_test"] == pytest.approx(1.04)
    assert resultado["m_valid"] == pytest.approx(1.02)
    assert resultado["veredicto"] == rd.VEREDICTO_CIERRA


def test_d62_lados_distintos_parada():
    resultado = rd.regla_d62(_sumas_escenario(0.97, 1.04), campana="c1")
    assert resultado["m_test"] == pytest.approx(0.97)
    assert resultado["m_valid"] == pytest.approx(1.04)
    assert resultado["veredicto"] == rd.VEREDICTO_PARADA


def test_d62_ignora_estado_completo():
    resultado = rd.regla_d62(
        _sumas_escenario(0.92, 0.95, con_completo=True), campana="c1"
    )
    assert resultado["veredicto"] == rd.VEREDICTO_SIGUE
    assert resultado["m_test"] == pytest.approx(0.92)
    assert resultado["m_valid"] == pytest.approx(0.95)


# --- 2.2 Referencia khp-mlp-sp y tabla ---------------------------------------
def _linealidad_fila(**overrides) -> dict:
    fila = {
        "ventana": "2023-02",
        "tramo": "valid",
        "semilla": 0,
        "combo": "x5_sigmoide",
        "corte": 45,
        "zona": "gec",
        "variante": "aprendida",
        "k": 4,
        "num_lin": 4.0,
        "den_lin": 10.0,
        "quieto": 16.0,
        "n": 10,
    }
    fila.update(overrides)
    return fila


def test_referencia_filtra_semilla_aprendida_elegida_y_suma(tmp_path):
    script = _cargar_script()
    zona = tmp_path / "zona"
    zona.mkdir()
    (zona / "configs.json").write_text(
        json.dumps(
            {"elegida": {"w_lin_factor": 5.0, "param_r": "sigmoide", "corte": 45}}
        ),
        encoding="utf-8",
    )
    filas = [
        _linealidad_fila(num_lin=4.0, quieto=16.0, n=10),
        _linealidad_fila(num_lin=1.0, quieto=4.0, n=5),
        _linealidad_fila(semilla=1, num_lin=99.0),
        _linealidad_fila(variante="ridge", num_lin=88.0),
        _linealidad_fila(combo="x1_sigmoide", num_lin=77.0),
        _linealidad_fila(corte=30, num_lin=66.0),
        _linealidad_fila(k=2, num_lin=55.0),
    ]
    pd.DataFrame(filas).to_parquet(
        zona / "hp_linealidad.parquet", index=False
    )
    ref = script.leer_referencia(zona)
    assert len(ref) == 1
    fila = ref.iloc[0]
    assert fila["campana"] == "khp-mlp-sp"
    assert fila["version"] == "latente"
    assert fila["num"] == pytest.approx(5.0)
    assert fila["quieto"] == pytest.approx(20.0)
    assert fila["n"] == 15


def test_referencia_sin_elegida_usa_menor_puntaje(tmp_path):
    script = _cargar_script()
    zona = tmp_path / "zona"
    zona.mkdir()
    (zona / "configs.json").write_text(
        json.dumps(
            {
                "configs": [
                    {
                        "w_lin_factor": 1.0,
                        "param_r": "sigmoide",
                        "corte": 15,
                        "puntaje": 3.0,
                    },
                    {
                        "w_lin_factor": 5.0,
                        "param_r": "sigmoide",
                        "corte": 30,
                        "puntaje": 1.0,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    filas = [
        _linealidad_fila(combo="x1_sigmoide", corte=15, num_lin=9.0),
        _linealidad_fila(combo="x5_sigmoide", corte=30, num_lin=2.0),
    ]
    pd.DataFrame(filas).to_parquet(
        zona / "hp_linealidad.parquet", index=False
    )
    ref = script.leer_referencia(zona)
    assert len(ref) == 1
    assert ref.iloc[0]["num"] == pytest.approx(2.0)


def test_referencia_sin_archivo_se_detiene(tmp_path):
    script = _cargar_script()
    with pytest.raises(script.FaltaDato):
        script.leer_referencia(tmp_path)


def test_tabla_y_render_incluyen_referencia_rotulada():
    script = _cargar_script()
    ventanas_valid = ["2023-01", "2023-02", "2023-03"]
    filas = []
    for campana, rho_mp in (("c1", 0.9), ("c2", 1.2)):
        for version, rho in (("completo", 2.0), ("mp", rho_mp)):
            for ventana in [*ventanas_valid, "test"]:
                tramo = "test" if ventana == "test" else "valid"
                for k in rd.K_PASOS:
                    for zona in (gec.ZONA_GEC, gec.ZONA_FUERA):
                        filas.append(
                            {
                                "campana": campana,
                                "ventana": ventana,
                                "tramo": tramo,
                                "k": k,
                                "zona": zona,
                                "version": version,
                                "num": rho**2,
                                "quieto": 1.0,
                                "n": 1,
                            }
                        )
    sumas = pd.DataFrame(filas)
    ref_filas = []
    for ventana in ["2023-01", "test"]:
        tramo = "test" if ventana == "test" else "valid"
        for k in rd.K_PASOS:
            for zona in (gec.ZONA_GEC, gec.ZONA_FUERA):
                ref_filas.append(
                    {
                        "campana": "khp-mlp-sp",
                        "ventana": ventana,
                        "tramo": tramo,
                        "k": k,
                        "zona": zona,
                        "version": "latente",
                        "num": 1.3**2,
                        "quieto": 1.0,
                        "n": 1,
                    }
                )
    ref = pd.DataFrame(ref_filas)
    tabla = script.tabla_rho(
        sumas,
        ref,
        campanas=["c1", "c2"],
        ventanas_busqueda=["2023-01"],
    )
    assert script.REF_COL in tabla.columns
    assert "latente, solo referencia" in script.REF_COL
    assert tabla["rho"].notna().all()

    def _buscar(**filtros):
        mask = pd.Series(True, index=tabla.index)
        for col, valor in filtros.items():
            mask &= tabla[col] == valor
        return tabla[mask].iloc[0]

    assert _buscar(
        campana="c1", version="mp", tramo="valid", zona="juntos", k=4
    )["rho"] == pytest.approx(0.9)
    assert math.isnan(
        _buscar(
            campana="c1", version="mp", tramo="valid", zona="juntos", k=4
        )[script.REF_COL]
    )
    assert _buscar(
        campana="c1", version="mp", tramo="valid_busqueda", zona="juntos", k=4
    )[script.REF_COL] == pytest.approx(1.3)
    assert _buscar(
        campana="c1", version="mp", tramo="test", zona="juntos", k=4
    )[script.REF_COL] == pytest.approx(1.3)

    md = script.render_md(
        tabla,
        {"m_test": 0.9, "m_valid": 0.95, "veredicto": rd.VEREDICTO_SIGUE},
        ["c1", "c2"],
        decide="c1",
    )
    assert "c1" in md and "c2" in md
    assert "valid_busqueda" in md
    assert script.REF_COL in md
    assert "Koopman sigue" in md
    assert "NaN" not in md and "nan" not in md


def test_ventanas_valid_con_filas_y_render_sin_ventana():
    script = _cargar_script()
    filas = []
    for campana in ("c1", "c2"):
        for ventana in ("2023-01", "2023-03"):
            filas.append(
                {
                    "campana": campana,
                    "ventana": ventana,
                    "tramo": "valid",
                    "k": 4,
                    "zona": "gec",
                    "version": "mp",
                    "num": 1.0,
                    "quieto": 1.0,
                    "n": 10,
                }
            )
        filas.append(
            {
                "campana": campana,
                "ventana": "test",
                "tramo": "test",
                "k": 4,
                "zona": "gec",
                "version": "mp",
                "num": 1.0,
                "quieto": 1.0,
                "n": 10,
            }
        )
    sumas = pd.DataFrame(filas)
    ventanas = ["2023-01", "2023-02", "2023-03"]
    resumen = script.ventanas_valid_con_filas(sumas, ["c1", "c2"], ventanas)
    for campana in ("c1", "c2"):
        assert resumen[campana]["total"] == 3
        assert resumen[campana]["con_filas"] == ["2023-01", "2023-03"]
        assert resumen[campana]["sin_filas"] == ["2023-02"]

    tabla = pd.DataFrame(
        columns=["campana", "version", "tramo", "zona", "k", "rho",
                 script.REF_COL]
    )
    md = script.render_md(
        tabla,
        {"m_test": 0.9, "m_valid": 0.95, "veredicto": rd.VEREDICTO_SIGUE},
        ["c1", "c2"],
        decide="c1",
        resumen_valid=resumen,
    )
    assert "## Ventanas valid con filas" in md
    assert "`c1`: 2 de 3 con filas; sin filas: `2023-02`." in md
    assert "`c2`: 2 de 3 con filas; sin filas: `2023-02`." in md
    assert "36" not in md


def test_main_sin_datos_no_escribe_tabla(tmp_path):
    script = _cargar_script()
    data_dir = tmp_path / "training"
    data_dir.mkdir()
    out_dir = tmp_path / "out"
    assert script.main(["--data", str(data_dir), "--out", str(out_dir)]) == 1
    assert not out_dir.exists()
