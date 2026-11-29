"""Tests de `dashboard/calc/modes.py`: bandas y modo elegido (design 3, D34)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sinca.dashboard.calc import modes


def _lambda(periodo: float, modulo: float = 0.97) -> complex:
    return modulo * np.exp(1j * 2.0 * np.pi / periodo)


@pytest.mark.parametrize(
    ("periodo", "esperada"),
    [
        (21.9, modes.OTRAS),
        (22.0, modes.DIARIO),
        (26.0, modes.DIARIO),
        (26.1, modes.OTRAS),
        (11.0, modes.SEMIDIARIO),
        (13.0, modes.SEMIDIARIO),
        (72.1, modes.LENTO),
    ],
)
def test_banda_por_periodo(periodo, esperada):
    valor = _lambda(periodo)

    assert modes.banda(valor.real, valor.imag) == esperada


def test_lambda_real_es_lento():
    assert modes.banda(0.99, 0.0) == modes.LENTO


def test_lambda_real_negativo_es_otras():
    assert modes.banda(-0.9, 0.0) == modes.OTRAS


def test_modo_de_la_banda_ordena_por_modulo_descendente():
    frame = pd.DataFrame(
        {
            "ventana": ["2023-01"] * 3,
            "replica": [0] * 3,
            "k": [0, 1, 2],
            "lambda_re": [0.90, 0.99, 0.95],
            "lambda_im": [0.0, 0.0, 0.0],
            "modulo": [0.90, 0.99, 0.95],
        }
    )

    # Sin período los tres son "lento"; el orden es por |lambda|.
    assert modes.modo_banda(frame, modes.LENTO, 1)["modulo"] == 0.99
    assert modes.modo_banda(frame, modes.LENTO, 2)["modulo"] == 0.95
    assert modes.modo_banda(frame, modes.LENTO, 3)["modulo"] == 0.90
    assert modes.modo_banda(frame, modes.LENTO, 4) is None


def test_conjugado_no_se_cuenta_dos_veces():
    diario = _lambda(24.0, 0.95)
    frame = pd.DataFrame(
        {
            "ventana": ["2023-01"] * 2,
            "replica": [0] * 2,
            "k": [0, 1],
            "lambda_re": [diario.real, diario.real],
            "lambda_im": [-diario.imag, diario.imag],
            "modulo": [abs(diario), abs(diario)],
        }
    )

    assert len(modes.modos_banda(frame, modes.DIARIO)) == 1


def _con_replicas(modulos: list[float | None]) -> pd.DataFrame:
    """Una fila diaria por réplica; `None` la deja sin modo diario."""
    filas = []
    for replica, valor in enumerate(modulos):
        if valor is None:
            continue
        diario = _lambda(24.0, valor)
        filas.append(
            {
                "ventana": "2023-01",
                "replica": replica,
                "k": 0,
                "lambda_re": diario.real,
                "lambda_im": diario.imag,
                "modulo": abs(diario),
                "periodo_h": 24.0,
            }
        )
    return pd.DataFrame(filas)


def test_bootstrap_p5_p95_y_n():
    frame = _con_replicas([0.99, 0.88, 0.89, 0.90, 0.92, 0.95, None])

    out = modes.bootstrap(frame, modes.DIARIO)

    assert out.n == 5
    bajo, alto = np.percentile([0.88, 0.89, 0.90, 0.92, 0.95], [5.0, 95.0])
    assert (out.modulo.bajo, out.modulo.alto) == pytest.approx((bajo, alto))
    assert (out.periodo.bajo, out.periodo.alto) == pytest.approx((24.0, 24.0))


def test_bootstrap_sin_replicas():
    frame = _con_replicas([0.97])

    out = modes.bootstrap(frame, modes.DIARIO)

    assert out.n == 0
    assert np.isnan(out.modulo.bajo) and np.isnan(out.modulo.alto)


def _energias() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cuatro modos (uno por banda) con energía conocida y un conjugado extra."""
    diario = _lambda(24.0, 0.99)
    semi = _lambda(12.0, 0.93)
    otras = _lambda(8.0, 1.01)
    filas = [
        (0, diario.real, diario.imag),
        (1, semi.real, semi.imag),
        (2, 0.98, 0.0),
        (3, otras.real, otras.imag),
        (4, diario.real, -diario.imag),  # conjugado: no suma energía
    ]
    frame = pd.DataFrame(
        [
            {
                "ventana": "2023-01",
                "replica": 0,
                "k": k,
                "lambda_re": re,
                "lambda_im": im,
                "modulo": float(np.hypot(re, im)),
            }
            for k, re, im in filas
        ]
    )
    energias = {0: (10.0, 0.0), 1: (6.0, 0.0), 2: (2.0, 2.0), 3: (0.0, 2.0), 4: (99.0, 0.0)}
    temporada = pd.DataFrame(
        [
            {
                "ventana": "2023-01",
                "replica": 0,
                "k": k,
                "energia_gec": gec,
                "energia_resto": resto,
            }
            for k, (gec, resto) in energias.items()
        ]
    )
    return frame, temporada


def test_gec_resto_del_modo():
    _, temporada = _energias()

    assert modes.gec_resto(temporada, "2023-01", 2) == (2.0, 2.0)
    assert modes.gec_resto(temporada, "2023-01", 9) is None


def test_reparto_por_banda_suma_cien():
    frame, temporada = _energias()

    out = modes.reparto(frame, temporada, "2023-01")

    assert out["banda"].tolist() == list(modes.BANDAS)
    assert out["pct"].sum() == pytest.approx(100.0)
    diario = out.set_index("banda").loc[modes.DIARIO]
    assert diario["energia"] == pytest.approx(10.0)
    assert diario["pct"] == pytest.approx(100.0 * 10.0 / 22.0)


def test_reparto_sin_energia_no_divide_por_cero():
    frame, temporada = _energias()
    temporada = temporada.assign(energia_gec=0.0, energia_resto=0.0)

    out = modes.reparto(frame, temporada, "2023-01")

    assert out["pct"].sum() == pytest.approx(0.0)


def test_energia_modo_por_ventana():
    frame, temporada = _energias()

    out = modes.energia_modo(frame, temporada, modes.DIARIO)

    fila = out.iloc[0]
    assert fila["ventana"] == "2023-01"
    assert fila["k"] == 0
    assert (fila["gec"], fila["resto"]) == pytest.approx((10.0, 0.0))
    assert fila["pct_gec"] == pytest.approx(100.0)


def test_reparto_ventanas_suma_cien():
    frame, temporada = _energias()

    out = modes.reparto_ventanas(frame, temporada)

    assert out["ventana"].unique().tolist() == ["2023-01"]
    assert out["banda"].tolist() == list(modes.BANDAS)
    assert out["pct"].sum() == pytest.approx(100.0)


def test_reparto_ventanas_sin_ventanas():
    frame, temporada = _energias()

    out = modes.reparto_ventanas(frame.iloc[0:0], temporada.iloc[0:0])

    assert out.empty
    assert list(out.columns) == list(modes.REPARTO_COLUMNS)


def test_condicion_con_autovectores_ortogonales_es_uno():
    K = np.diag(np.array([1.0, 0.99, 0.97, 0.95]))

    assert modes.condicion(K) == pytest.approx(1.0)


def test_condicion_crece_con_autovectores_casi_paralelos():
    K = np.array([[1.0, 0.0], [0.0, 0.999]])
    casi = np.array([[1.0, 1.0], [0.0, 1e-6]])

    assert modes.condicion(casi @ K @ np.linalg.inv(casi)) > 1e5


def test_marca_inestable():
    frame = pd.DataFrame(
        {
            "ventana": ["2023-01"] * 2,
            "replica": [0] * 2,
            "k": [0, 1],
            "lambda_re": [0.99, 1.01],
            "lambda_im": [0.0, 0.0],
            "modulo": [0.99, 1.01],
        }
    )

    out = modes.con_banda(frame)

    assert out["inestable"].tolist() == [False, True]


def test_replicas_solo_en_ventanas_de_bootstrap():
    frame = _con_replicas([0.99, 0.88, 0.89])

    assert len(modes.replicas(frame, "2023-01")) == 2
    otra = frame.assign(ventana="2023-02")
    assert modes.replicas(otra, "2023-02").empty


def test_ventanas_en_orden_de_particion():
    frame = pd.DataFrame({"ventana": ["test", "2023-02", "2023-01"]})

    assert modes.ventanas(frame) == ["2023-01", "2023-02", "test"]


def test_estabilidad_por_ventana():
    enero = _con_replicas([0.99])
    febrero = _con_replicas([0.95]).assign(ventana="2023-02")
    semi = _lambda(12.0)
    marzo = pd.DataFrame(
        {
            "ventana": ["2023-03"],
            "replica": [0],
            "k": [0],
            "lambda_re": [semi.real],
            "lambda_im": [semi.imag],
            "modulo": [abs(semi)],
            "periodo_h": [12.0],
        }
    )
    frame = pd.concat([enero, febrero, marzo], ignore_index=True)

    out = modes.estabilidad(frame, modes.DIARIO)

    assert out["ventana"].tolist() == ["2023-01", "2023-02", "2023-03"]
    assert out["modulo"].iloc[0] == pytest.approx(0.99)
    assert out["periodo"].iloc[0] == pytest.approx(24.0)
    assert out["modulo"].iloc[1] == pytest.approx(0.95)
    assert np.isnan(out["modulo"].iloc[2])
    assert out["n"].tolist() == [0, 0, 0]


def test_estabilidad_con_bootstrap():
    frame = _con_replicas([0.99, 0.88, 0.89, 0.90, 0.92, 0.95, None])

    out = modes.estabilidad(frame, modes.DIARIO)

    fila = out.iloc[0]
    assert fila["modulo"] == pytest.approx(0.99)
    assert fila["n"] == 5
    bajo, alto = np.percentile([0.88, 0.89, 0.90, 0.92, 0.95], [5.0, 95.0])
    assert (fila["bajo"], fila["alto"]) == pytest.approx((bajo, alto))


def _frame_pesos() -> pd.DataFrame:
    """Dos modos diarios (0.99 y 0.95) con peso por serie conocido."""
    alto = _lambda(24.0, 0.99)
    bajo = _lambda(24.0, 0.95)
    return pd.DataFrame(
        {
            "ventana": ["2023-01", "2023-01"],
            "replica": [0, 0],
            "k": [0, 1],
            "lambda_re": [alto.real, bajo.real],
            "lambda_im": [alto.imag, bajo.imag],
            "modulo": [abs(alto), abs(bajo)],
            "peso_pm25-plc2": [0.6, 0.9],
            "peso_pm10-plc2": [0.4, 0.1],
        }
    )


def test_pesos_modo_lee_el_peso_por_serie():
    out = modes.pesos_modo(_frame_pesos(), "2023-01", modes.DIARIO, 1)

    assert out["serie"].tolist() == ["pm25-plc2", "pm10-plc2"]
    assert out["peso"].tolist() == pytest.approx([0.6, 0.4])


def test_pesos_modo_sin_el_modo_es_vacio():
    out = modes.pesos_modo(_frame_pesos(), "2023-01", modes.SEMIDIARIO)

    assert out.empty
    assert list(out.columns) == list(modes.PESOS_COLUMNS)


def test_formas_complejas_alinea_con_ordered_indices():
    K = np.diag(np.array([0.90, 0.99]))
    U = np.eye(2)

    phi = modes.formas_complejas(K, U)

    # El modo 0 es el de |lambda| mayor: la columna 1 de U.
    assert phi[:, 0].tolist() == pytest.approx([0.0, 1.0])
    assert phi[:, 1].tolist() == pytest.approx([1.0, 0.0])


def test_similitud_forma_escala_y_signo():
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])

    assert modes.similitud_forma(a, a) == pytest.approx(1.0)
    assert modes.similitud_forma(a, 3.0 * a) == pytest.approx(1.0)
    assert modes.similitud_forma(a, -2.0 * a) == pytest.approx(1.0)
    assert modes.similitud_forma(a, b) == pytest.approx(0.0)


def _diario_por_ventana(ventanas: list[str]) -> pd.DataFrame:
    filas = []
    for ventana in ventanas:
        valor = _lambda(24.0, 0.97)
        filas.append(
            {
                "ventana": ventana,
                "replica": 0,
                "k": 0,
                "lambda_re": valor.real,
                "lambda_im": valor.imag,
                "modulo": abs(valor),
                "periodo_h": 24.0,
            }
        )
    return pd.DataFrame(filas)


def test_similitudes_compara_con_la_ventana_anterior():
    frame = _diario_por_ventana(["2023-01", "2023-02", "2023-03"])
    formas = {
        "2023-01": np.array([[1.0], [0.0]]),
        "2023-02": np.array([[1.0], [0.0]]),
        "2023-03": np.array([[0.0], [1.0]]),
    }

    out = modes.similitudes(frame, formas, modes.DIARIO)

    assert out["ventana"].tolist() == ["2023-01", "2023-02", "2023-03"]
    assert np.isnan(out["similitud"].iloc[0])
    assert out["similitud"].iloc[1] == pytest.approx(1.0)
    assert out["similitud"].iloc[2] == pytest.approx(0.0)


def test_similitudes_sin_el_modo_o_sin_formas_es_nan():
    frame = _diario_por_ventana(["2023-01", "2023-02"])

    sin_modo = modes.similitudes(frame, {"2023-01": np.eye(1)}, modes.SEMIDIARIO)
    sin_forma = modes.similitudes(frame, {}, modes.DIARIO)

    assert sin_modo["similitud"].isna().all()
    assert sin_forma["similitud"].isna().all()
