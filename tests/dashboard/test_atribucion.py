"""Tests de `calc/atribucion.py`: gradientes integrados, grupos y guardias."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from sinca.dashboard.calc import atribucion, campaigns, dmd_shap
from sinca.features.build import CALENDARIO_COLS
from sinca.ingest.store import Store
from sinca.train import aedmd, config, zona_frame

SALIDAS = config.ALL_SERIES
METEO = ("Nielol|pres", "Nielol|temp", "Las Encinas|temp", "Las Encinas|wspd", "Padre Las Casas II|wspd")


def _lineal(W, b=None):
    W_t = torch.tensor(W, dtype=torch.float64)
    b_t = None if b is None else torch.tensor(b, dtype=torch.float64)

    def func(z):
        out = z @ W_t.T
        return out if b_t is None else out + b_t

    return func


# --- IG y grupos ---------------------------------------------------------------
def test_control_lineal_exacto():
    rng = np.random.default_rng(0)
    n, dx, dc, salidas = 5, 7, 4, 3
    x = rng.normal(size=(n, dx))
    c = rng.normal(size=(n, dc))
    z = np.hstack([x, c])
    W = rng.normal(size=(salidas, dx + dc))
    b = rng.normal(size=salidas)
    func = _lineal(W, b)

    attr, base = atribucion.integrados(
        func, z, pasos=32, salidas=salidas, dtype=torch.float64
    )

    np.testing.assert_allclose(attr, W[None, :, :] * z[:, None, :], rtol=0, atol=1e-12)
    np.testing.assert_allclose(base, b, rtol=0, atol=1e-12)
    suma = attr.sum(axis=2) + base[None, :]
    np.testing.assert_allclose(suma, z @ W.T + b, rtol=0, atol=1e-6)
    np.testing.assert_allclose(
        attr[:, :, dx:] / z[:, None, dx:],
        np.broadcast_to(W[None, :, dx:], (n, salidas, dc)),
        atol=1e-6,
    )


def test_control_lineal_por_grupos_suma_a_f_x_menos_f_base():
    rng = np.random.default_rng(1)
    n, dim, salidas = 4, 9, 2
    z = rng.normal(size=(n, dim))
    W = rng.normal(size=(salidas, dim))
    func = _lineal(W)
    grupos = (np.array([0, 1]), np.array([2, 3, 4]), np.array([5]), np.array([6, 7, 8]))

    attr, base = atribucion.integrados(
        func, z, pasos=32, salidas=salidas, grupos=grupos, dtype=torch.float64
    )

    assert attr.shape == (n, salidas, len(grupos))
    np.testing.assert_allclose(
        attr.sum(axis=2) + base[None, :], z @ W.T, rtol=0, atol=1e-6
    )
    esperado = np.stack([(W[:, g] @ z[:, g].T).T for g in grupos], axis=2)
    np.testing.assert_allclose(attr, esperado, rtol=0, atol=1e-12)


def test_plan_grupos_mp_meteo_y_calendario():
    h, m = 6, 3
    control = ("fourier_daily_sin", "fourier_daily_cos", "is_holiday")
    grupos, indices, dim_x = atribucion.plan_grupos(SALIDAS, h, m, METEO, control)

    assert dim_x == 6 * h + m * len(METEO)
    esperados = (
        list(dmd_shap.grupos(SALIDAS, h))
        + list(dmd_shap.grupos_meteo(METEO, m))
        + list(dmd_shap.grupos_calendario(control))
    )
    assert list(grupos) == esperados
    mp_meteo = [g for g in grupos if g.tipo != dmd_shap.TIPO_CALENDARIO]
    calendario = [g for g in grupos if g.tipo == dmd_shap.TIPO_CALENDARIO]
    assert [g.serie for g in calendario] == ["hora", "feriado"]
    assert all(g.fin == m - 1 for g in grupos if g.tipo == dmd_shap.TIPO_METEO)
    assert len(mp_meteo) == 6 + len(METEO)

    usados_x = np.concatenate(
        [
            idx
            for g, idx in zip(grupos, indices)
            if g.tipo != dmd_shap.TIPO_CALENDARIO
        ]
    )
    assert sorted(usados_x.tolist()) == list(range(dim_x))
    usados_c = np.concatenate(
        [
            idx
            for g, idx in zip(grupos, indices)
            if g.tipo == dmd_shap.TIPO_CALENDARIO
        ]
    )
    assert usados_c.min() >= dim_x
    assert usados_c.max() < dim_x + atribucion.HORIZONTE * len(control)
    assert len(usados_c) == len(set(usados_c.tolist()))


def _red_ae(h=2, m=2, d=4, semilla=0, escala=0.1):
    torch.manual_seed(10 + semilla)
    red = aedmd.build_net("mlp", h, m, d)
    with torch.no_grad():
        last = red.dec[-1]
        last.weight.mul_(escala)
        last.bias.mul_(escala)
    red.eval()
    return red


def test_ae_con_control_m_propio_y_calendario():
    h, m, d = 2, 2, 4
    dim_x = 6 * h + 5 * m
    q = len(CALENDARIO_COLS)
    red = _red_ae(h=h, m=m, d=d, escala=0.05)
    rng = np.random.default_rng(3)
    qr, _ = np.linalg.qr(rng.normal(size=(d, d)))
    A = 0.5 * qr
    B = rng.normal(0, 0.1, size=(d, q))
    desv = rng.uniform(1, 3, size=6)
    media = rng.uniform(10, 30, size=6)
    func = atribucion.funcion_red(red, A, B, dim_x, desv=desv, media=media)

    n = 6
    x = rng.normal(size=(n, dim_x))
    c = rng.normal(size=(n, atribucion.HORIZONTE, q))
    z = np.hstack([x, c.reshape(n, -1)])
    grupos, indices, dim = atribucion.plan_grupos(
        SALIDAS, h, m, METEO, CALENDARIO_COLS
    )
    assert dim == dim_x
    attr, base = atribucion.integrados(func, z, grupos=indices)
    predicho = atribucion.evaluar(func, z)

    assert attr.shape == (n, 6, len(grupos))
    calendario = [g for g in grupos if g.tipo == dmd_shap.TIPO_CALENDARIO]
    assert [g.serie for g in calendario] == [
        "hora", "día de la semana", "feriado", "GEC"
    ]
    assert all(g.fin == m - 1 for g in grupos if g.tipo == dmd_shap.TIPO_METEO)
    medio, maximo = atribucion.error_completitud(attr, base, predicho)
    assert medio < 1e-2
    assert maximo < 5e-2


def test_sin_control_usa_solo_x():
    h, m, d = 2, 2, 4
    dim_x = 6 * h + 5 * m
    red = _red_ae(h=h, m=m, d=d, escala=0.05)
    rng = np.random.default_rng(4)
    qr, _ = np.linalg.qr(rng.normal(size=(d, d)))
    A = 0.5 * qr
    func = atribucion.funcion_red(red, A, None, dim_x, desv=np.ones(6))
    x = rng.normal(size=(5, dim_x))
    grupos, indices, _ = atribucion.plan_grupos(SALIDAS, h, m, METEO, ())
    attr, base = atribucion.integrados(func, x, grupos=indices)
    predicho = atribucion.evaluar(func, x)
    assert all(g.tipo != dmd_shap.TIPO_CALENDARIO for g in grupos)
    medio, maximo = atribucion.error_completitud(attr, base, predicho)
    assert medio < 1e-2 and maximo < 5e-2


# --- campaña AE sintética con calendario y guardias ---------------------------
CLAVE_AE = "rl-ae-sint-20260101-0000"


def _crear_campana_ae(
    root: Path,
    nombre: str = CLAVE_AE,
    *,
    con_control: bool = True,
    h: int = 2,
    m: int = 2,
    d: int = 4,
) -> Path:
    """Campaña AE sintética con redes, operadores y `predictions.parquet`."""
    entradas = ["meteo", "calendario"] if con_control else ["meteo"]
    frame = zona_frame.load(Store(str(root)), entradas=entradas)
    ventana = zona_frame.ventana_data(frame, "test")
    salidas = frame.slugs
    meteo = tuple(frame.meteo.columns)
    control = tuple(frame.calendario.columns) if con_control else ()
    q = len(control)
    ini, fin = ventana.tramos["test"]
    dim = 6 * h + 5 * m
    rng = np.random.default_rng(11)
    arrays: dict[str, np.ndarray] = {}
    preds = []
    folder = root / "training" / nombre
    zona = folder / "zona"
    (zona / "redes").mkdir(parents=True)
    params = {
        "entradas": entradas,
        "encoder": "mlp",
        "beta": 0.0,
        "h": h,
        "m": m,
        "semillas": 3,
        "seed": 0,
    }
    (folder / "campaign.json").write_text(
        json.dumps(
            {
                "campana": nombre,
                "nombre": nombre.rsplit("-", 2)[0],
                "modelo": "ae_dmd",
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
                "modelo": "ae_dmd",
                "params": params,
                "elegida": {"d": d, "ridge": 0.001, "corte": 30},
                "entradas": entradas,
                "dim_estado": dim,
                "meteo": list(meteo),
                "control": list(control),
                "retardos_meteo": m,
            }
        ),
        encoding="utf-8",
    )
    for semilla in (0, 1, 2):
        red = _red_ae(h=h, m=m, d=d, semilla=semilla, escala=0.03)
        qr, _ = np.linalg.qr(rng.normal(size=(d, d)))
        A = 0.5 * qr
        B = rng.normal(0, 0.1, size=(d, q)) if con_control else None
        arrays[f"test_s{semilla}_A"] = A
        if B is not None:
            arrays[f"test_s{semilla}_B"] = B
        meta = {
            "ventana": "test",
            "semilla": semilla,
            "corte": 30,
            "encoder": "mlp",
            "h": h,
            "m": m,
            "d": d,
            "ridge": 0.001,
            "entradas": entradas,
            "A": A.tolist(),
            "B": None if B is None else B.tolist(),
            "media": np.asarray(ventana.media).tolist(),
            "desv": np.asarray(ventana.desv).tolist(),
        }
        (zona / "redes" / aedmd.nombre_red_ae("test", semilla, 30)).write_bytes(
            aedmd.serializar_red_ae(red, meta)
        )
        preds.append(aedmd.predict_range_ae(ventana, red, A, B, h, m, ini, fin))
    np.savez(zona / "operadores.npz", **arrays)
    pred = np.mean(preds, axis=0)
    target = np.asarray(ventana.target, dtype=float)[ini : fin + 1]
    index = ventana.index[ini : fin + 1]
    for i, slug in enumerate(salidas):
        keep = np.isfinite(target[:, i]) & np.isfinite(pred[:, i])
        run = folder / slug
        run.mkdir()
        pd.DataFrame(
            {
                "ventana": "test",
                "tramo": "test",
                "timestamp": index[keep],
                "y_true": target[keep, i],
                "y_pred": pred[keep, i],
            }
        ).to_parquet(run / "predictions.parquet", index=False)
    return folder


@pytest.fixture()
def copia(datos_sinteticos, tmp_path):
    """Copia del `data/` sintético para crear campañas sin tocar el fixture."""
    destino = tmp_path / "data"
    shutil.copytree(datos_sinteticos["root"], destino)
    return destino


def test_info_campana_lee_params(copia):
    _crear_campana_ae(copia)
    campana = atribucion.info_campana(copia, CLAVE_AE)
    assert campana.modelo == "ae_dmd"
    assert campana.h == 2 and campana.m == 2
    assert campana.retardos_meteo == 2
    assert campana.entradas == ("meteo", "calendario")
    assert campana.control == CALENDARIO_COLS
    assert len(campana.meteo) == 5
    assert campana.combo is None


def test_ae_con_calendario_calcular_y_tabla(copia):
    _crear_campana_ae(copia)

    shap, meta = atribucion.calcular(copia, CLAVE_AE)

    assert meta["metodo"] == atribucion.METODO
    assert meta["pasos"] == atribucion.PASOS
    assert meta["semillas"] == [0, 1, 2]
    assert meta["horas"] == len(shap.horas) > 0
    assert meta["recon_max"] <= atribucion.ATOL_RECON
    assert meta["error_completitud_medio"] <= atribucion.MAX_COMPLETITUD_MEDIA
    assert meta["error_completitud_max"] <= atribucion.MAX_COMPLETITUD_MAX
    calendario = [g for g in shap.grupos if g.tipo == dmd_shap.TIPO_CALENDARIO]
    meteo = [g for g in shap.grupos if g.tipo == dmd_shap.TIPO_METEO]
    assert [g.serie for g in calendario] == [
        "hora", "día de la semana", "feriado", "GEC"
    ]
    assert len(meteo) == 5 and all(g.fin == 1 for g in meteo)
    tabla = dmd_shap.aportes(shap)
    assert list(tabla.columns) == list(dmd_shap.APORTES_COLUMNS)
    assert (tabla["tipo"] == dmd_shap.TIPO_CALENDARIO).any()
    por_salida = tabla.groupby("salida")["pct"].sum()
    np.testing.assert_allclose(por_salida.to_numpy(), 100.0, rtol=0, atol=1e-9)


def test_ae_sin_calendario_sin_grupos_de_calendario(copia):
    _crear_campana_ae(copia, con_control=False)

    shap, meta = atribucion.calcular(copia, CLAVE_AE)

    assert meta["recon_max"] <= atribucion.ATOL_RECON
    assert all(g.tipo != dmd_shap.TIPO_CALENDARIO for g in shap.grupos)


def test_guardia_completitud_falla(copia, monkeypatch):
    _crear_campana_ae(copia)
    original = atribucion.integrados

    def malo(func, z, **kwargs):
        attr, base = original(func, z, **kwargs)
        return attr * 1000.0, base

    monkeypatch.setattr(atribucion, "integrados", malo)

    with pytest.raises(atribucion.GuardiaError, match="completitud"):
        atribucion.calcular(copia, CLAVE_AE)


def test_guardia_reconstruccion_falla_no_escribe(copia):
    folder = _crear_campana_ae(copia)
    path = folder / SALIDAS[0] / "predictions.parquet"
    doc = pd.read_parquet(path)
    doc.loc[0, "y_pred"] = doc.loc[0, "y_pred"] + 0.01
    doc.to_parquet(path, index=False)

    with pytest.raises(atribucion.GuardiaError, match="reconstrucción"):
        atribucion.calcular(copia, CLAVE_AE)


def test_fuentes_incluye_redes_params_y_validated(copia):
    folder = _crear_campana_ae(copia)
    doc = atribucion.fuentes(copia, CLAVE_AE)
    base = f"training/{folder.name}"
    assert f"{base}/campaign.json" in doc
    assert f"{base}/zona/params.json" in doc
    assert f"{base}/zona/operadores.npz" in doc
    for semilla in (0, 1, 2):
        assert f"{base}/zona/redes/test_s{semilla}_c30.pt" in doc
    assert any(nombre.startswith("validated/") for nombre in doc)
