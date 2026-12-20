"""Tests de DMD/DMDc de la calibracion offline (tareas 3.1-3.3)."""
from __future__ import annotations

import importlib.util
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.ingest.store import Store, write_open_meteo, write_sinca
from sinca.train import calibracion_offline as co, config, dmd, dmdc, zona_frame
from sinca.train.zona_frame import Ventana

TZ = "America/Santiago"
ROOT = Path(__file__).resolve().parents[2]
STATIONS = ("Padre Las Casas II", "Nielol", "Las Encinas")
VENTANAS = ("2023-04", "2023-05")
H = 4
R = 4


def _script():
    path = ROOT / "scripts" / "calibracion_offline.py"
    spec = importlib.util.spec_from_file_location("calibracion_offline_dmd", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _base_ventana(n: int = 40) -> dict:
    index = pd.date_range("2023-04-01", periods=n, freq="h", tz=TZ)
    horas = np.arange(n, dtype=float)[:, None]
    raw = 20.0 + horas + np.arange(6, dtype=float)[None, :]
    media = raw.mean(axis=0)
    desv = raw.std(axis=0, ddof=0)
    return {
        "nombre": "2023-04",
        "index": index,
        "z": (raw - media) / desv,
        "raw": raw,
        "observado": np.ones(raw.shape, dtype=bool),
        "target": 1.5 * raw + 3.0,
        "media": media,
        "desv": desv,
        "umbrales": np.array([50.0, 150.0, 50.0, 150.0, 50.0, 150.0]),
        "tramos": {"train": (0, n - 1), "valid": (0, n - 1)},
    }


def _ortogonal(dim: int, r: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(dim, r)))
    return q


# --- 3.1 Prediccion del train desde operadores --------------------------------
def test_predecir_rango_dmd_igual_a_predict() -> None:
    kwargs = _base_ventana()
    ventana = Ventana(**kwargs)
    h, r = 2, 3
    dim = h * 6
    rng = np.random.default_rng(1)
    K = rng.normal(size=(r, r)) * 0.2
    U = _ortogonal(dim, r, seed=2)

    salida = co.predecir_rango(
        ventana, K, U, h, 1, len(ventana.index) - 1, modelo="dmd"
    )

    lo = max(1, h - 1)
    esperado = np.full((len(ventana.index) - 1, 6), np.nan)
    esperado[lo - 1 :] = dmd.predict(
        K,
        U,
        dmd.states_in(ventana.z, h, lo, len(ventana.index) - 1),
        ventana.observado[lo:],
        ventana.media,
        ventana.desv,
    )
    np.testing.assert_allclose(salida, esperado, equal_nan=True)


@pytest.mark.parametrize("con_control", [False, True])
def test_predecir_rango_dmdc_igual_a_predict(con_control: bool) -> None:
    kwargs = _base_ventana()
    n = len(kwargs["index"])
    if con_control:
        rng = np.random.default_rng(9)
        kwargs["c"] = rng.normal(
            size=(n + zona_frame.CONTROL_EXTRA_HOURS, 2)
        )
    ventana = Ventana(**kwargs)
    h, m, r = 2, 2, 3
    dim = h * 6 + m * 5
    rng = np.random.default_rng(3)
    K = rng.normal(size=(r, r)) * 0.2
    U = _ortogonal(dim, r, seed=4)
    B = rng.normal(size=(r, 2)) if con_control else None
    ventana.meteo = rng.normal(size=(n, 5))

    salida = co.predecir_rango(
        ventana,
        K,
        U,
        h,
        0,
        n - 1,
        modelo="dmd_entradas",
        B=B,
        m=m,
    )

    lo = max(0, h - 1, m - 1)
    esperado = np.full((n, 6), np.nan)
    esperado[lo:] = dmdc.predict(
        dmdc.states_in(ventana, h, lo, n - 1, m),
        ventana.observado[lo:],
        None if ventana.c is None else ventana.c[lo : n + dmdc.STEPS - 1],
        K,
        B,
        U,
        ventana.media,
        ventana.desv,
    )
    np.testing.assert_allclose(salida, esperado, equal_nan=True)


def test_resolucion_lista_dmd() -> None:
    modulo = _script()
    assert list(modulo.CAMPANAS_DMD) == [
        "dmd-sin-pesos",
        "dmd-con-pesos",
        "dmd-cal-sin-pesos",
        "dmd-cal-con-pesos",
        "dmd-meteo-sin-pesos",
        "dmd-meteo-con-pesos",
        "dmd-meteo-cal-sin-pesos",
        "dmda-meteo-sin-pesos",
        "dmda-meteo-cal-sin-pesos",
        "dmda-meteo-log",
    ]
    assert "dmd-base-sin-pesos" not in modulo.CAMPANAS


# --- Campanas sinteticas ------------------------------------------------------
def _validar(data_root: Path) -> None:
    index = pd.date_range("2021-04-01", "2023-05-31 23:00", freq="h", tz=TZ)
    h = np.arange(len(index), dtype=float)
    partes = []
    for i, estacion in enumerate(STATIONS):
        partes.append(
            pd.DataFrame(
                {
                    "timestamp": index,
                    "estacion": estacion,
                    "pm25": (
                        20.0
                        + 8.0 * np.sin(2 * np.pi * h / 24.0 + i)
                        + 25.0 * (np.sin(2 * np.pi * h / (24.0 * 7.0)) > 0.9)
                    ),
                    "pm10": 30.0 + 12.0 * np.sin(2 * np.pi * h / 24.0 + i),
                    "temp": 10.0 + 6.0 * np.sin(2 * np.pi * h / 24.0 - 0.8),
                    "rhum": 70.0 + 10.0 * np.sin(2 * np.pi * h / 24.0 + 1.1),
                    "pres": 1005.0 + 3.0 * np.cos(2 * np.pi * h / 24.0),
                    "wspd": 2.0 + np.sin(2 * np.pi * h / 24.0 + 0.3),
                }
            )
        )
    store = Store(str(data_root))
    write_sinca(store, "validated", pd.concat(partes, ignore_index=True))
    write_open_meteo(
        store,
        "validated",
        pd.DataFrame(
            {
                "timestamp": index,
                "boundary_layer_height": 300.0
                + 200.0 * np.sin(2 * np.pi * h / 24.0),
            }
        ),
    )


def _operadores(
    modelo: str, frame: zona_frame.ZonaFrame, m: int | None, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    rng = np.random.default_rng(seed)
    dim = H * 6
    if modelo == "dmd_entradas" and frame.meteo is not None:
        dim += (24 if m is None else int(m)) * frame.meteo.shape[1]
    U = np.linalg.qr(rng.normal(size=(dim, R)))[0]
    K = rng.normal(size=(R, R)) * 0.1
    B = None
    if modelo == "dmd_entradas" and frame.calendario is not None:
        B = rng.normal(size=(R, frame.calendario.shape[1])) * 0.1
    return K, U, B


def _crear_campana(
    data_dir: Path,
    nombre: str,
    modelo: str,
    frame: zona_frame.ZonaFrame,
    *,
    entradas: tuple[str, ...] = (),
    transformacion: str = "ninguna",
    m: int | None = None,
    descartada: bool = False,
) -> Path:
    sufijo = "20261221-0000" if descartada else "20261220-0000"
    carpeta = data_dir / f"{nombre}-{sufijo}"
    (carpeta / "zona").mkdir(parents=True)
    params = {"entradas": list(entradas)} if entradas else {}
    if transformacion != "ninguna":
        params["transformacion"] = transformacion
    doc = {"nombre": nombre, "modelo": modelo, "params": params}
    (carpeta / "campaign.json").write_text(json.dumps(doc), encoding="utf-8")
    (carpeta / "descartes.json").write_text(
        json.dumps(
            {
                "campana": (
                    {"motivo": "prueba", "fecha": "2026-12-21"}
                    if descartada
                    else None
                ),
                "runs": {},
            }
        ),
        encoding="utf-8",
    )
    elegida = {"h": H}
    if m is not None:
        elegida["m"] = m
    (carpeta / "zona" / "params.json").write_text(
        json.dumps({"elegida": elegida}), encoding="utf-8"
    )
    ops: dict[str, np.ndarray] = {}
    filas: dict[str, list[pd.DataFrame]] = {
        slug: [] for slug in config.ALL_SERIES
    }
    for i, nombre_ventana in enumerate(VENTANAS):
        ventana = zona_frame.ventana_data(
            frame, nombre_ventana, transformacion=transformacion
        )
        K, U, B = _operadores(modelo, frame, m, seed=100 + i)
        ops[f"{nombre_ventana}_K"] = K
        ops[f"{nombre_ventana}_U"] = U
        if B is not None:
            ops[f"{nombre_ventana}_B"] = B
        ini, fin = ventana.tramos["valid"]
        pred = co.predecir_rango(
            ventana, K, U, H, ini, fin, modelo=modelo, B=B, m=m
        )
        target = np.asarray(ventana.target[ini : fin + 1], dtype=float)
        stamps = ventana.index[ini : fin + 1]
        for s, slug in enumerate(config.ALL_SERIES):
            ok = np.isfinite(target[:, s]) & np.isfinite(pred[:, s])
            filas[slug].append(
                pd.DataFrame(
                    {
                        "ventana": nombre_ventana,
                        "tramo": "valid",
                        "timestamp": stamps[ok],
                        "y_true": target[ok, s],
                        "y_pred": pred[ok, s],
                    }
                )
            )
    np.savez(carpeta / "zona" / "operadores.npz", **ops)
    for slug in config.ALL_SERIES:
        run = carpeta / slug
        run.mkdir()
        pd.concat(filas[slug], ignore_index=True).to_parquet(
            run / "predictions.parquet", index=False
        )
    return carpeta


@pytest.fixture(scope="module")
def entorno_dmd(tmp_path_factory):
    root = tmp_path_factory.mktemp("calibracion_dmd")
    data_root = root / "data"
    _validar(data_root)
    data_dir = data_root / "training"
    data_dir.mkdir(parents=True)
    store = Store(str(data_root))
    frames = {
        (): zona_frame.load(store),
        ("meteo", "calendario"): zona_frame.load(
            store, entradas=("meteo", "calendario")
        ),
        ("meteo",): zona_frame.load(store, entradas=("meteo",)),
    }
    carpetas = {
        "dmd-sin-pesos": _crear_campana(
            data_dir,
            "dmd-sin-pesos",
            "dmd",
            frames[()],
        ),
        "dmd-meteo-cal": _crear_campana(
            data_dir,
            "dmd-meteo-cal",
            "dmd_entradas",
            frames[("meteo", "calendario")],
            entradas=("meteo", "calendario"),
            m=2,
        ),
        "dmda-meteo-log": _crear_campana(
            data_dir,
            "dmda-meteo-log",
            "dmd_entradas",
            frames[("meteo",)],
            entradas=("meteo",),
            transformacion="log1p",
            m=2,
        ),
    }
    return root, data_dir, frames, carpetas


# --- 3.2 Puerta de verificacion ----------------------------------------------
@pytest.mark.parametrize(
    "nombre,entradas",
    [
        ("dmd-sin-pesos", ()),
        ("dmd-meteo-cal", ("meteo", "calendario")),
        ("dmda-meteo-log", ("meteo",)),
    ],
)
def test_verificacion_reconstruccion(entorno_dmd, nombre, entradas):
    _, _, frames, carpetas = entorno_dmd
    modulo = _script()
    dif = modulo.verificar_reconstruccion(
        carpetas[nombre], frames[entradas], VENTANAS
    )
    assert dif <= modulo.TOLERANCIA_RECONSTRUCCION


def test_verificacion_falla_si_no_reproduce(entorno_dmd, tmp_path):
    _, _, frames, carpetas = entorno_dmd
    modulo = _script()
    alterada = tmp_path / "alterada"
    shutil.copytree(carpetas["dmd-meteo-cal"], alterada)
    slug = config.ALL_SERIES[0]
    path = alterada / slug / "predictions.parquet"
    base = pd.read_parquet(path)
    base.loc[0, "y_pred"] = float(base.loc[0, "y_pred"]) + 0.01
    base.to_parquet(path, index=False)

    with pytest.raises(modulo.VerificacionFallida):
        modulo.verificar_reconstruccion(
            alterada, frames[("meteo", "calendario")], VENTANAS
        )


# --- 3.3 Etapa dmd del script -------------------------------------------------
def _contextos_dmd(frame, nombre_campana, transformacion):
    contextos = {}
    for nombre in VENTANAS:
        ventana = zona_frame.ventana_data(
            frame, nombre, transformacion=transformacion
        )
        contextos[nombre] = co.contexto_ventana(ventana)
    return contextos


def _esperada_v241(base, slug, coefs, contextos):
    s = list(config.ALL_SERIES).index(slug)
    salida = np.empty(len(base), dtype=float)
    for nombre in VENTANAS:
        sel = base["ventana"].astype(str).to_numpy() == nombre
        ctx = contextos[nombre]
        idx = pd.DatetimeIndex(base.loc[sel, "timestamp"])
        if idx.tz is None and ctx.index.tz is not None:
            idx = idx.tz_localize(ctx.index.tz)
        pos = ctx.index.get_indexer(idx)
        c = coefs[(nombre, slug)]
        salida[sel] = co.aplicar_v241(
            base.loc[sel, "y_pred"].to_numpy(dtype=float),
            ctx.x_t[pos, s],
            ctx.umbrales[s],
            ctx.mask_gec[pos],
            c["a"],
            c["b"],
            c["c"],
        )
    return salida


@pytest.mark.parametrize(
    "nombre,entradas,transformacion",
    [
        ("dmd-sin-pesos", (), "ninguna"),
        ("dmd-meteo-cal", ("meteo", "calendario"), "ninguna"),
        ("dmda-meteo-log", ("meteo",), "log1p"),
    ],
)
def test_etapa_dmd_salidas_y_reproducible(
    entorno_dmd, nombre, entradas, transformacion
):
    _, _, frames, carpetas = entorno_dmd
    modulo = _script()
    carpeta = carpetas[nombre]
    frame = frames[entradas]

    salidas = modulo.calibrar_dmd(carpeta, frame, VENTANAS)
    assert set(salidas) == {"v0", "v241", "json_v0", "json_v241"}
    docs = {}
    for archivo in ("calibracion_v0.json", "calibracion_v241.json"):
        docs[archivo] = json.loads(
            (carpeta / "zona" / archivo).read_text(encoding="utf-8")
        )
        doc = docs[archivo]
        assert doc["ajuste"] == "dmdc"
        assert doc["alpha"] == pytest.approx(co.ALPHA)
        assert len(doc["filas"]) == len(VENTANAS) * len(config.ALL_SERIES)
        assert all("combo" not in fila for fila in doc["filas"])
        assert {str(fila["ventana"]) for fila in doc["filas"]} == set(VENTANAS)
        assert {str(fila["serie"]) for fila in doc["filas"]} == set(
            config.ALL_SERIES
        )
    assert all("c" not in fila for fila in docs["calibracion_v0.json"]["filas"])
    for fila in docs["calibracion_v241.json"]["filas"]:
        assert fila["a"] <= 0.0
        assert fila["b"] >= 1.0
        assert fila["c"] >= 0.0

    coefs_v0 = {
        (str(f["ventana"]), str(f["serie"])): f
        for f in docs["calibracion_v0.json"]["filas"]
    }
    coefs_v241 = {
        (str(f["ventana"]), str(f["serie"])): f
        for f in docs["calibracion_v241.json"]["filas"]
    }
    contextos = _contextos_dmd(frame, nombre, transformacion)
    for slug in config.ALL_SERIES:
        base = pd.read_parquet(carpeta / slug / "predictions.parquet")
        v0 = pd.read_parquet(carpeta / slug / "predictions_v0.parquet")
        v241 = pd.read_parquet(carpeta / slug / "predictions_v241.parquet")
        assert list(v0.columns) == list(co.COLUMNAS_SALIDA)
        assert list(v241.columns) == list(co.COLUMNAS_SALIDA)
        for alterna in (v0, v241):
            pd.testing.assert_frame_equal(
                alterna[list(co.COLUMNAS_SALIDA)],
                base[list(co.COLUMNAS_SALIDA)].assign(
                    y_pred=alterna["y_pred"].to_numpy()
                ),
            )
            assert (alterna["y_pred"] >= 0.0).all()
            assert not alterna["y_pred"].isna().any()
        assert not (carpeta / slug / "predictions_x5_v0.parquet").exists()
        esperado_v0 = []
        for _, fila in base.iterrows():
            c = coefs_v0[(str(fila["ventana"]), slug)]
            esperado_v0.append(max(0.0, c["a"] + c["b"] * fila["y_pred"]))
        assert v0["y_pred"].to_numpy() == pytest.approx(esperado_v0)
        esperado_v241 = _esperada_v241(base, slug, coefs_v241, contextos)
        assert v241["y_pred"].to_numpy() == pytest.approx(esperado_v241)

    archivos = sorted(
        p
        for p in carpeta.rglob("*")
        if p.is_file()
        and p.name
        in (
            "predictions_v0.parquet",
            "predictions_v241.parquet",
            "calibracion_v0.json",
            "calibracion_v241.json",
        )
    )
    assert len(archivos) == 6 * 2 + 2
    antes = {p.relative_to(carpeta): p.read_bytes() for p in archivos}
    modulo.calibrar_dmd(carpeta, frame, VENTANAS)
    despues = {p.relative_to(carpeta): p.read_bytes() for p in archivos}
    assert antes == despues


def test_etapa_dmd_falla_no_escribe(entorno_dmd, tmp_path):
    _, _, frames, carpetas = entorno_dmd
    modulo = _script()
    alterada = tmp_path / "alterada"
    shutil.copytree(carpetas["dmd-meteo-cal"], alterada)
    for serie in config.ALL_SERIES:
        for archivo in (
            "predictions_v0.parquet",
            "predictions_v241.parquet",
        ):
            ruta = alterada / serie / archivo
            if ruta.exists():
                ruta.unlink()
    for archivo in ("calibracion_v0.json", "calibracion_v241.json"):
        ruta = alterada / "zona" / archivo
        if ruta.exists():
            ruta.unlink()
    slug = config.ALL_SERIES[0]
    path = alterada / slug / "predictions.parquet"
    base = pd.read_parquet(path)
    base.loc[0, "y_pred"] = float(base.loc[0, "y_pred"]) + 0.01
    base.to_parquet(path, index=False)

    with pytest.raises(modulo.VerificacionFallida):
        modulo.calibrar_dmd(
            alterada, frames[("meteo", "calendario")], VENTANAS
        )
    assert not (alterada / slug / "predictions_v0.parquet").exists()
    assert not (alterada / "zona" / "calibracion_v0.json").exists()


def test_main_con_campana_dmd(entorno_dmd, monkeypatch):
    _, data_dir, frames, carpetas = entorno_dmd
    modulo = _script()
    monkeypatch.setattr(modulo, "VENTANAS", VENTANAS)
    monkeypatch.setattr(
        modulo.zona_frame,
        "load",
        lambda store, entradas=(), **kw: frames[tuple(entradas)],
    )
    carpeta = carpetas["dmd-sin-pesos"]
    for archivo in ("predictions_v0.parquet", "zona/calibracion_v0.json"):
        ruta = carpeta / archivo
        if ruta.exists():
            ruta.unlink()
    assert (
        modulo.main(["--data", str(data_dir), "--campana", "dmd-sin-pesos"])
        == 0
    )
    assert (
        carpeta / config.ALL_SERIES[0] / "predictions_v0.parquet"
    ).is_file()
    assert (carpeta / "zona" / "calibracion_v0.json").is_file()


def test_leer_operadores_y_modelo_desconocido() -> None:
    datos = {
        "2023-04_K": np.eye(2),
        "2023-04_U": np.eye(2),
        "2023-04_B": np.ones((2, 1)),
        "2023-05_K": np.eye(2),
        "2023-05_U": np.eye(2),
    }
    K, U, B = co.leer_operadores(datos, "2023-04")
    assert K.shape == (2, 2) and U.shape == (2, 2) and B.shape == (2, 1)
    assert co.leer_operadores(datos, "2023-05")[2] is None
    with pytest.raises(ValueError):
        co.leer_operadores(datos, "2023-06")
    with pytest.raises(ValueError):
        co.predecir_rango(
            Ventana(**_base_ventana()), np.eye(1), np.ones((6, 1)), 1, 0, 1,
            modelo="otro",
        )
