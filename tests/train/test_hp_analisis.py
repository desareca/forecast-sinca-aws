"""Tests sinteticos de `hp_analisis` (design 17)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from sinca.train import hp_analisis as ha


def test_movimiento_valores_a_mano():
    """quieto/den_lin y rho se calculan sobre las sumas de cada clave."""
    lin = pd.DataFrame(
        [
            {
                "campana": "c1",
                "combo": "x1_sigmoide",
                "corte": 15,
                "tramo": "valid",
                "variante": "aprendida",
                "zona": "gec",
                "k": 1,
                "num_lin": 10.0,
                "den_lin": 100.0,
                "quieto": 40.0,
                "n": 5,
            },
            {
                "campana": "c1",
                "combo": "x1_sigmoide",
                "corte": 15,
                "tramo": "valid",
                "variante": "aprendida",
                "zona": "gec",
                "k": 1,
                "num_lin": 15.0,
                "den_lin": 300.0,
                "quieto": 60.0,
                "n": 7,
            },
        ]
    )
    out = ha.movimiento_por_k(lin)
    assert len(out) == 1
    fila = out.iloc[0]
    assert fila["num_lin"] == pytest.approx(25.0)
    assert fila["den_lin"] == pytest.approx(400.0)
    assert fila["quieto"] == pytest.approx(100.0)
    assert fila["n"] == 12
    assert fila["quieto_den"] == pytest.approx(0.25)
    assert fila["rho"] == pytest.approx(0.5)


def test_rho_por_mes_valores_a_mano():
    """rho por ventana (mes) y zona: rho = sqrt(sum(num_lin)/sum(quieto))."""
    lin = pd.DataFrame(
        [
            {"campana": "c1", "ventana": "2023-01", "zona": "gec", "num_lin": 4.0, "den_lin": 10.0, "quieto": 16.0, "n": 1},
            {"campana": "c1", "ventana": "2023-01", "zona": "gec", "num_lin": 5.0, "den_lin": 10.0, "quieto": 9.0, "n": 1},
            {"campana": "c1", "ventana": "2023-01", "zona": "fuera", "num_lin": 1.0, "den_lin": 10.0, "quieto": 4.0, "n": 1},
            {"campana": "c1", "ventana": "2023-02", "zona": "gec", "num_lin": 16.0, "den_lin": 25.0, "quieto": 25.0, "n": 1},
        ]
    )
    out = ha.rho_por_ventana(lin).set_index(["ventana", "zona"])
    assert out.loc[("2023-01", "gec"), "rho"] == pytest.approx(math.sqrt(9.0 / 25.0))
    assert out.loc[("2023-01", "gec"), "quieto_den"] == pytest.approx(1.25)
    assert out.loc[("2023-01", "fuera"), "rho"] == pytest.approx(0.5)
    assert out.loc[("2023-02", "gec"), "rho"] == pytest.approx(0.8)


def test_error_red_dinamica_valores_a_mano():
    """RMSE en ug/m3 = sqrt(sum SSE / (n * n_series)) y rho de la linealidad."""
    linealidad = pd.DataFrame(
        [{"campana": "c1", "ventana": "2023-01", "k": 1, "n": 10, "num_lin": 5.0, "quieto": 20.0}]
    )
    error = pd.DataFrame(
        [
            {"campana": "c1", "ventana": "2023-01", "k": 1, "serie": "a", "sse_red": 40.0, "sse_din": 10.0},
            {"campana": "c1", "ventana": "2023-01", "k": 1, "serie": "b", "sse_red": 60.0, "sse_din": 30.0},
        ]
    )
    out = ha.error_red_dinamica(
        error, linealidad, claves=("campana", "ventana", "k")
    )
    fila = out.iloc[0]
    assert fila["n_series"] == 2
    assert fila["rmse_red"] == pytest.approx(math.sqrt(100.0 / 20.0))
    assert fila["rmse_din"] == pytest.approx(math.sqrt(40.0 / 20.0))
    assert fila["rho"] == pytest.approx(0.5)


def test_resumen_curvas_inicio_final_razon():
    """Inicio, final y razon de lin, num_lin y den_lin por curva."""
    curvas = [
        {
            "ventana": "2023-01",
            "semilla": 0,
            "combo": "x1_sigmoide",
            "historial": [
                {"epoca": 1, "lin": 4.0, "num_lin": 2.0, "den_lin": 8.0},
                {"epoca": 2, "lin": 1.0, "num_lin": 0.5, "den_lin": 4.0},
            ],
        }
    ]
    out = ha.resumen_curvas(curvas).set_index("campo")
    assert out.loc["lin", "inicio"] == 4.0
    assert out.loc["lin", "final"] == 1.0
    assert out.loc["lin", "razon"] == pytest.approx(0.25)
    assert out.loc["num_lin", "razon"] == pytest.approx(0.25)
    assert out.loc["den_lin", "razon"] == pytest.approx(0.5)
    assert out.loc["lin", "epocas"] == 2


def test_pendiente_ultimas_15_epocas():
    """La pendiente usa solo las ultimas n epocas de lin contra epoca."""
    historial = [
        {"epoca": e, "lin": 100.0 if e <= 5 else 3.0 + 0.5 * e}
        for e in range(1, 21)
    ]
    assert ha.pendiente_ultimas(historial, campo="lin", n=15) == pytest.approx(0.5)
    assert ha.pendiente_ultimas(historial, campo="lin", n=5) == pytest.approx(0.5)
    # Un historial corto usa lo que hay; con 1 punto no hay pendiente.
    corto = [{"epoca": e, "lin": 3.0 + 0.5 * e} for e in range(1, 7)]
    assert ha.pendiente_ultimas(corto, campo="lin", n=15) == pytest.approx(0.5)
    assert np.isnan(ha.pendiente_ultimas(historial[:1], campo="lin", n=15))


def test_cambios_entre_cortes_valores_a_mano():
    """Valor de lin en cada corte y diferencia entre cortes consecutivos."""
    valores = {15: 10.0, 30: 7.0, 45: 5.5, 60: 5.0}
    historial = [{"epoca": e, "lin": valores.get(e, np.nan)} for e in range(1, 61)]
    assert ha.valores_cortes(historial) == pytest.approx(valores)
    cambios = ha.cambios_entre_cortes(historial)
    assert cambios == pytest.approx({30: -3.0, 45: -1.5, 60: -0.5})
    out = ha.resumen_pendientes(
        [{"ventana": "2023-01", "semilla": 0, "combo": "x1_sigmoide", "historial": historial}]
    )
    assert len(out) == 1
    assert out.iloc[0]["lin_60"] == pytest.approx(5.0)


def test_marginales_valores_a_mano():
    """Promedio de F1 y rmse_pond por nivel de cada hiperparametro."""
    configs = pd.DataFrame(
        [
            {"w_lin_factor": 1, "param_r": "sigmoide", "decoder": "mlp", "aumentado": False, "puntaje": 10.0, "f1": 0.4, "test_rmse_pond": 20.0, "test_f1": 0.3},
            {"w_lin_factor": 5, "param_r": "exp", "decoder": "lineal", "aumentado": True, "puntaje": 20.0, "f1": 0.6, "test_rmse_pond": 30.0, "test_f1": 0.5},
            {"w_lin_factor": 1, "param_r": "exp", "decoder": "mlp", "aumentado": True, "puntaje": 14.0, "f1": 0.5, "test_rmse_pond": 24.0, "test_f1": 0.4},
            {"w_lin_factor": 5, "param_r": "sigmoide", "decoder": "lineal", "aumentado": False, "puntaje": 16.0, "f1": 0.7, "test_rmse_pond": 22.0, "test_f1": 0.6},
        ]
    )
    out = ha.marginales(configs, ["w_lin_factor"])
    assert list(out.columns) == [
        "hiperparametro",
        "nivel",
        "n",
        "valid_rmse_pond",
        "valid_f1",
        "test_rmse_pond",
        "test_f1",
    ]
    por_nivel = out.set_index("nivel")
    assert por_nivel.loc[1, "n"] == 2
    assert por_nivel.loc[1, "valid_rmse_pond"] == pytest.approx(12.0)
    assert por_nivel.loc[1, "valid_f1"] == pytest.approx(0.45)
    assert por_nivel.loc[1, "test_rmse_pond"] == pytest.approx(22.0)
    assert por_nivel.loc[1, "test_f1"] == pytest.approx(0.35)
    assert por_nivel.loc[5, "valid_rmse_pond"] == pytest.approx(18.0)
    assert por_nivel.loc[5, "valid_f1"] == pytest.approx(0.65)
    assert por_nivel.loc[5, "test_rmse_pond"] == pytest.approx(26.0)
    assert por_nivel.loc[5, "test_f1"] == pytest.approx(0.55)
    todos = ha.marginales(configs)
    assert set(todos["hiperparametro"]) == set(ha.HIPERPARAMETROS)


def test_tablas_vacias_devuelven_columnas():
    """Las funciones puras no fallan con entradas vacias."""
    vacia_lin = pd.DataFrame(columns=["campana", "ventana", "zona", "combo", "corte", "tramo", "variante", "k", "num_lin", "den_lin", "quieto", "n"])
    assert ha.movimiento_por_k(vacia_lin).empty
    assert ha.rho_por_ventana(vacia_lin).empty
    vacia_err = pd.DataFrame(columns=["campana", "ventana", "k", "serie", "sse_red", "sse_din"])
    assert ha.error_red_dinamica(vacia_err).empty
    assert ha.resumen_curvas([]).empty
    assert ha.resumen_pendientes([]).empty
    vacia_cfg = pd.DataFrame(columns=[*ha.HIPERPARAMETROS, *ha.METRICAS_VALID, *ha.METRICAS_TEST])
    assert ha.marginales(vacia_cfg).empty


def test_dif_maxima_ignora_nan():
    a = np.array([[1.0, np.nan], [3.0, 4.0]])
    b = np.array([[1.1, 2.0], [3.0, 3.9]])
    assert ha.dif_maxima(a, b) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        ha.dif_maxima([1.0], [1.0, 2.0])
