"""Integracion del run multiserie `zona` sobre `validated/` sintetico (3.3).

Cubre la salida completa: 6 carpetas `<slug>/` con el formato de LightGBM (36
ventanas con `train` y `valid`, `test` y `ref`) y `zona/` con la configuracion
elegida y las probadas. El espacio de busqueda se achica para que el test corra
rapido; no cambia el circuito.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sinca.ingest.store import Store, write_open_meteo, write_sinca
from sinca.train import (
    aedmd,
    config,
    dmd,
    dmdc,
    koopman,
    koopman_hp,
    modos,
    partition,
    runner,
    zona,
    zona_frame,
)

ROOT = Path(__file__).resolve().parents[2]

TZ = "America/Santiago"
CAMPANA = "dmd-20260101-0000"
STATIONS = ("Padre Las Casas II", "Nielol", "Las Encinas")
# 48 configuraciones (como el espacio real) con solo dos `h`, para que el test
# corra rapido y cubra el contrato de `configs.json`.
SMALL_CONFIGS = [
    {"h": h, "r": r, "control": control}
    for h in (3, 4)
    for r in (2, 3, 4, 5, 6, 7)
    for control in dmd.CONTROLS
]
METRICAS = {"rmse", "rmse_pond", "mae", "sesgo", "rmse_picos", "sesgo_picos"}


@pytest.fixture(scope="module")
def validated(tmp_path_factory) -> object:
    """`validated/` sintetico de las 3 estaciones, 2021-01 a 2026-11."""
    root = tmp_path_factory.mktemp("zona")
    index = pd.date_range("2021-01-01", "2026-11-22 23:00", freq="h", tz=TZ)
    h = np.arange(len(index), dtype=float)
    parts = []
    for i, estacion in enumerate(STATIONS):
        parts.append(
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
    store = Store(str(root / "data"))
    write_sinca(store, "validated", pd.concat(parts, ignore_index=True))
    write_open_meteo(
        store,
        "validated",
        pd.DataFrame(
            {
                "timestamp": index,
                "boundary_layer_height": 300.0 + 200.0 * np.sin(2 * np.pi * h / 24.0),
            }
        ),
    )
    return root


def _campaign(
    root,
    modelo: str = "dmd",
    params: dict | None = None,
    archivo: str = "campaign.json",
) -> str:
    store = Store(str(root))
    store.write_parquet(runner.PARTITION_FILE, partition.partition_table())
    doc = {
        "campana": CAMPANA,
        "modelo": modelo,
        "params": {"n_boot": 0} if params is None else params,
        "series": config.ZONA,
        "image_tag": "test",
    }
    path = root / archivo
    path.write_text(json.dumps(doc), encoding="utf-8")
    return str(path)


def _tramos_esperados() -> set[tuple[str, str]]:
    return {
        (ventana, tramo)
        for ventana in partition.windows()
        for tramo in ("train", "valid")
    } | {
        (partition.TEST_WINDOW, tramo) for tramo in ("train", "test", "ref")
    }


def test_zona_escribe_las_seis_series_y_su_configuracion(validated, monkeypatch):
    monkeypatch.setattr(dmd, "CONFIGS", SMALL_CONFIGS)
    out = validated / "out"
    code = runner.main(
        [
            "--data", str(validated / "data"),
            "--out", str(out),
            "--campaign", _campaign(validated),
            "--run", config.ZONA,
        ]
    )

    assert code == 0
    base = out / "training" / CAMPANA
    esperados = _tramos_esperados()
    elegida = None
    for slug in config.ALL_SERIES:
        folder = base / slug
        params = json.loads((folder / runner.PARAMS_FILE).read_text(encoding="utf-8"))
        metrics = json.loads((folder / runner.METRICS_FILE).read_text(encoding="utf-8"))
        predictions = pd.read_parquet(folder / runner.PREDICTIONS_FILE)

        # Mismo formato que LightGBM, con la configuracion elegida.
        assert params["serie"] == slug
        assert params["estacion"] == config.SERIES[slug][0]
        assert params["modelo"] == "dmd"
        assert params["sha"]
        assert params["particion"]["origen"] == "campana"
        assert params["params"] == {
            "pesos": False,
            "seed": 0,
            "n_boot": 0,
            "boot_seed": 0,
        }
        if elegida is None:
            elegida = params["config"]
        assert params["config"] == elegida

        # 6 metricas en las 36 ventanas y en `test` / `ref`.
        assert {(row["ventana"], row["tramo"]) for row in metrics["metricas"]} == esperados
        assert len(metrics["metricas"]) == len(esperados) * len(METRICAS)
        assert {row["metrica"] for row in metrics["metricas"]} == METRICAS

        assert list(predictions.columns) == list(runner.PREDICTION_COLUMNS)
        assert set(predictions["tramo"]) == {"valid", "test"}
        assert len(predictions) > 0
        assert not predictions[["y_true", "y_pred"]].isna().any().any()
        # Sin `transformacion` no se escribe la alterna ni `log.json` (7).
        assert not (folder / "predictions_bc.parquet").exists()
        assert not (folder / "metrics_bc.json").exists()

    zona_params = json.loads(
        (base / config.ZONA / runner.PARAMS_FILE).read_text(encoding="utf-8")
    )
    zona_configs = json.loads(
        (base / config.ZONA / "configs.json").read_text(encoding="utf-8")
    )
    assert zona_params["run"] == config.ZONA
    assert zona_params["params"]["pesos"] is False
    assert zona_params["elegida"] == elegida
    assert zona_params["seed"] == 0 and zona_params["boot_seed"] == 0
    assert zona_params["n_boot"] == 0
    assert not (base / config.ZONA / "log.json").exists()
    assert len(zona_configs["configs"]) == len(SMALL_CONFIGS) == 48
    assert sum(row["elegida"] for row in zona_configs["configs"]) == 1
    assert zona_configs["elegida"] == elegida

    # Modos, peso por temporada y operadores de las 37 ventanas.
    zona = base / config.ZONA
    modos_frame = pd.read_parquet(zona / "modos.parquet")
    temporada = pd.read_parquet(zona / "modos_temporada.parquet")
    with np.load(zona / "operadores.npz") as operadores:
        claves = set(operadores.files)

    ventanas = [*partition.windows(), partition.TEST_WINDOW]
    assert set(modos_frame["ventana"]) == set(ventanas)
    assert set(modos_frame["replica"]) == {0}
    assert set(modos_frame["semilla"]) == {0}
    assert set(modos_frame["familia"]) == {"dmd"}
    pesos = modos_frame[[f"peso_{slug}" for slug in config.ALL_SERIES]].to_numpy()
    assert np.allclose(pesos.sum(axis=1), 1.0)
    assert set(temporada["ventana"]) == set(ventanas)
    assert list(temporada.columns) == list(modos.SEASON_COLUMNS)
    for nombre in ventanas:
        for sufijo in ("K", "U", "media", "desv"):
            assert f"{nombre}_{sufijo}" in claves, (nombre, sufijo)
    assert not (base / config.ZONA / "meteo_test.parquet").exists()


def test_zona_requiere_el_run_multiserie():
    doc = {"campana": CAMPANA, "modelo": "dmd", "params": {}, "series": "zona"}
    cfg = config.run_config(doc, config.ZONA)

    assert config.ZONE_MODELS["dmd"] is dmd.model
    assert cfg["modelo"] == "dmd"
    assert "serie" not in cfg


# --- `dmd_entradas`: meteo en el estado y calendario como control (3.3) ------
SMALL_ENTRADAS = [
    {"h": h, "r": r, "control": control}
    for h in (3, 4)
    for r in (2, 3, 4)
    for control in dmdc.CONTROLS
]


def test_zona_dmd_entradas_con_meteo_y_calendario(validated, monkeypatch):
    monkeypatch.setattr(dmdc, "CONFIGS", SMALL_ENTRADAS)
    monkeypatch.setattr(dmdc, "METEO_DELAYS", 3)
    out = validated / "out-entradas"
    code = runner.main(
        [
            "--data", str(validated / "data"),
            "--out", str(out),
            "--campaign", _campaign(
                validated,
                "dmd_entradas",
                {"entradas": ["meteo", "calendario"], "n_boot": 0},
            ),
            "--run", config.ZONA,
        ]
    )

    assert code == 0
    base = out / "training" / CAMPANA
    elegida = None
    for slug in config.ALL_SERIES:
        folder = base / slug
        assert (folder / runner.PARAMS_FILE).exists()
        assert (folder / runner.METRICS_FILE).exists()
        assert (folder / runner.PREDICTIONS_FILE).exists()
        params = json.loads((folder / runner.PARAMS_FILE).read_text(encoding="utf-8"))
        assert params["modelo"] == "dmd_entradas"
        if elegida is None:
            elegida = params["config"]
        assert params["config"] == elegida

    zona = base / config.ZONA
    for nombre in (
        runner.PARAMS_FILE,
        "configs.json",
        "modos.parquet",
        "modos_temporada.parquet",
        "operadores.npz",
    ):
        assert (zona / nombre).exists(), nombre

    zona_params = json.loads(
        (zona / runner.PARAMS_FILE).read_text(encoding="utf-8")
    )
    zona_configs = json.loads((zona / "configs.json").read_text(encoding="utf-8"))
    assert zona_params["entradas"] == ["meteo", "calendario"]
    assert zona_params["dim_estado"] == 6 * elegida["h"] + 5 * 3
    assert zona_params["meteo"] == [
        "Nielol|pres",
        "Nielol|temp",
        "Las Encinas|temp",
        "Las Encinas|wspd",
        "Padre Las Casas II|wspd",
    ]
    assert zona_params["imputacion"] == {
        "metodo": "vecina",
        "causal": True,
        "fit": "train de cada ventana",
    }
    assert zona_params["control"] == [
        "fourier_daily_sin",
        "fourier_daily_cos",
        "dow_sin",
        "dow_cos",
        "is_holiday",
        "gec_window",
    ]
    assert len(zona_configs["configs"]) == len(SMALL_ENTRADAS)
    assert sum(row["elegida"] for row in zona_configs["configs"]) == 1
    assert zona_configs["elegida"] == elegida

    modos_frame = pd.read_parquet(zona / "modos.parquet")
    assert set(modos_frame["familia"]) == {"dmd"}
    with np.load(zona / "operadores.npz") as operadores:
        claves = set(operadores.files)
    for nombre in [*partition.windows(), partition.TEST_WINDOW]:
        for sufijo in ("K", "U", "media", "desv", "B", "cmedia", "cdesv"):
            assert f"{nombre}_{sufijo}" in claves, (nombre, sufijo)

    # Meteo del test guardada: es la misma con que se predijo el test (design 7).
    frame = zona_frame.load(
        Store(str(validated / "data")), entradas=("meteo", "calendario")
    )
    ventana_test = zona_frame.ventana_data(frame, partition.TEST_WINDOW)
    meteo_test = pd.read_parquet(zona / "meteo_test.parquet")
    assert list(meteo_test.columns) == list(frame.meteo.columns)
    assert meteo_test.index.equals(ventana_test.index)
    np.testing.assert_allclose(
        meteo_test.to_numpy(dtype=float), ventana_test.meteo, equal_nan=True
    )
    with np.load(zona / "operadores.npz") as operadores:
        np.testing.assert_allclose(
            operadores["test_meteo_media"], ventana_test.meteo_media
        )
        np.testing.assert_allclose(
            operadores["test_meteo_desv"], ventana_test.meteo_desv
        )


def test_zona_ampliado_con_meteo_y_calendario(validated, monkeypatch):
    """El espacio `ampliado` de punta a punta, con meteo y calendario (design 1-8).

    Los valores del espacio y las ventanas se achican para el test; la forma
    (`72` configs, `control_test`, `seleccion`) es la del job.
    """
    monkeypatch.setattr(dmdc, "DELAYS_AMPLIADO", (3, 4, 5, 6))
    monkeypatch.setattr(dmdc, "METEO_DELAYS_AMPLIADO", (2, 3))
    monkeypatch.setattr(dmdc, "RANKS_AMPLIADO", (2, 3, "completo"))
    monkeypatch.setattr(
        dmdc, "CONTROLS_AMPLIADO", ("ridge-1e-3", "ridge-1e-4", "ridge-1e-5")
    )
    monkeypatch.setattr(partition, "N_WINDOWS", 2)
    out = validated / "out-ampliado"
    code = runner.main(
        [
            "--data", str(validated / "data"),
            "--out", str(out),
            "--campaign", _campaign(
                validated,
                "dmd_entradas",
                {
                    "entradas": ["meteo", "calendario"],
                    "espacio": "ampliado",
                    "n_boot": 0,
                },
            ),
            "--run", config.ZONA,
        ]
    )

    assert code == 0
    base = out / "training" / CAMPANA
    for slug in config.ALL_SERIES:
        folder = base / slug
        for nombre in (
            runner.PARAMS_FILE,
            runner.METRICS_FILE,
            runner.PREDICTIONS_FILE,
        ):
            assert (folder / nombre).exists(), (slug, nombre)

    zona = base / config.ZONA
    for nombre in (
        runner.PARAMS_FILE,
        "configs.json",
        "modos.parquet",
        "modos_temporada.parquet",
        "operadores.npz",
        "meteo_test.parquet",
    ):
        assert (zona / nombre).exists(), nombre

    zona_params = json.loads(
        (zona / runner.PARAMS_FILE).read_text(encoding="utf-8")
    )
    zona_configs = json.loads((zona / "configs.json").read_text(encoding="utf-8"))

    assert zona_params["espacio"] == "ampliado"
    assert zona_params["retardos_meteo"] in (2, 3)
    assert zona_params["retardos_meteo"] == zona_configs["elegida"]["m"]
    assert set(zona_params["seleccion"]) == {
        "criterio",
        "tolerancia",
        "mejor_rmse",
        "n_en_tolerancia",
        "dias",
    }
    assert zona_params["seleccion"]["criterio"] == "f1_en_tolerancia"
    assert zona_params["seleccion"]["tolerancia"] == pytest.approx(0.02)

    assert len(zona_configs["configs"]) == 72
    assert sum(row["elegida"] for row in zona_configs["configs"]) == 1
    assert zona_configs["elegida"] == zona_params["elegida"]
    for row in zona_configs["configs"]:
        assert {
            "config",
            "puntaje",
            "f1",
            "tp",
            "fp",
            "fn",
            "dias",
            "en_tolerancia",
            "r_efectivo",
            "duplicada_de",
            "elegida",
        } <= set(row)

    assert set(zona_configs["control_test"]) == {"mejor_rmse", "elegida"}
    assert (
        zona_configs["control_test"]["elegida"]["config"]
        == zona_configs["elegida"]
    )

    # El SHAP del dashboard lee la meteo guardada y suma exacto con esos retardos.
    from sinca.dashboard.calc import dmd_shap

    shap = dmd_shap.cargar(Store(str(validated / "data")), zona, CAMPANA)
    grupos_meteo = [grupo for grupo in shap.grupos if grupo.tipo == dmd_shap.TIPO_METEO]
    assert len(grupos_meteo) == 5
    assert {grupo.fin for grupo in grupos_meteo} == {
        zona_params["retardos_meteo"] - 1
    }
    np.testing.assert_allclose(shap.suma(), shap.predicho, rtol=0, atol=1e-6)


def test_operadores_sin_calendario_no_traen_b():
    n = 140
    index = pd.date_range("2023-01-01", periods=n, freq="h", tz=TZ)
    horas = np.arange(n, dtype=float)
    raw = np.column_stack(
        [10.0 + 3.0 * np.sin(2 * np.pi * horas / 24.0 + i) for i in range(6)]
    )
    media = raw[:121].mean(axis=0)
    desv = raw[:121].std(axis=0)
    ventana = zona_frame.Ventana(
        nombre="2023-01",
        index=index,
        z=(raw - media) / desv,
        raw=raw,
        observado=np.ones((n, 6), dtype=bool),
        target=raw,
        media=media,
        desv=desv,
        umbrales=np.array([50.0, 150.0, 50.0, 150.0, 50.0, 150.0]),
        tramos={"train": (0, 120), "valid": (121, n - 1)},
    )
    cfg = {"h": 6, "r": 2, "control": "ridge-1e-4"}
    fits = dmdc.window_fits([ventana], cfg)

    _, _, operadores = dmdc.modes_replica(
        [ventana], fits, cfg, config.ALL_SERIES
    )

    sufijos = {clave.split("_", 1)[1] for clave in operadores}
    assert sufijos == {"K", "U", "media", "desv"}


# --- `ae_dmd` de punta a punta: 6 carpetas y `zona/` sin modos (6.2) ---------
AE_CONFIGS = [{"d": 4, "ridge": 1e-3}, {"d": 8, "ridge": 1e-2}]
AE_PARAMS = {
    "entradas": ["meteo", "calendario"],
    "encoder": "mlp",
    "beta": 1,
    "h": 6,
    "m": 24,
    "epocas": 1,
    "semillas": 1,
    "seed": 0,
    "paso_ventanas": 1,
    "pasos_entrenamiento": 6,
}


def test_zona_ae_dmd_escribe_reconstruccion_y_entrenamiento(validated, monkeypatch):
    monkeypatch.setattr(aedmd, "CONFIGS", AE_CONFIGS)
    monkeypatch.setattr(aedmd, "REEMPLAZO_BUSQUEDA", {})  # datos sinteticos: sin reemplazo
    monkeypatch.setattr(partition, "N_WINDOWS", 2)
    out = validated / "out-aedmd"
    code = runner.main(
        [
            "--data", str(validated / "data"),
            "--out", str(out),
            "--campaign", _campaign(validated, "ae_dmd", AE_PARAMS),
            "--run", config.ZONA,
        ]
    )

    assert code == 0
    base = out / "training" / CAMPANA
    for slug in config.ALL_SERIES:
        folder = base / slug
        for nombre in (runner.PARAMS_FILE, runner.METRICS_FILE, runner.PREDICTIONS_FILE):
            assert (folder / nombre).exists(), (slug, nombre)

    zona = base / config.ZONA
    for nombre in (
        runner.PARAMS_FILE,
        "configs.json",
        "reconstruccion.parquet",
        "entrenamiento.json",
    ):
        assert (zona / nombre).exists(), nombre
    for nombre in ("modos.parquet", "modos_temporada.parquet", "operadores.npz"):
        assert not (zona / nombre).exists(), nombre

    zona_params = json.loads((zona / runner.PARAMS_FILE).read_text(encoding="utf-8"))
    zona_configs = json.loads((zona / "configs.json").read_text(encoding="utf-8"))
    assert zona_params["retardos_meteo"] == 24
    assert zona_params["dim_estado"] == 6 * 6 + 5 * 24
    assert zona_params["ae"] == {
        "encoder": "mlp",
        "beta": 1,
        "epocas": 1,
        "semillas": 1,
        "paso_ventanas": 1,
        "pasos_entrenamiento": 6,
        "d": zona_params["elegida"]["d"],
        "ridge": zona_params["elegida"]["ridge"],
    }
    assert zona_params["seleccion"]["criterio"] == "f1_en_tolerancia"
    assert len(zona_params["seleccion"]["ventanas"]) == 2
    assert len(zona_configs["configs"]) == len(AE_CONFIGS)
    assert "control_test" in zona_configs

    reconstruccion = pd.read_parquet(zona / "reconstruccion.parquet")
    assert len(reconstruccion.columns) == 6
    assert len(reconstruccion) > 0

    entrenamiento = json.loads((zona / "entrenamiento.json").read_text(encoding="utf-8"))
    assert entrenamiento["ventana"] == partition.TEST_WINDOW
    assert len(entrenamiento["semillas"]) == 1
    assert len(entrenamiento["semillas"][0]["rec"]) == 1
    assert len(entrenamiento["semillas"][0]["pred"]) == 1


def test_import_run_registra_ae_sin_modos(validated, monkeypatch):
    """`import_run` lee la salida de `ae_dmd` sin `modos.parquet` (6.3)."""
    import importlib.util
    from unittest.mock import MagicMock

    from sinca.train import aggregate

    monkeypatch.setattr(aedmd, "CONFIGS", AE_CONFIGS)
    monkeypatch.setattr(partition, "N_WINDOWS", 2)
    out = validated / "out-import-aedmd"
    campaign = _campaign(validated, "ae_dmd", AE_PARAMS)
    assert runner.main(
        [
            "--data", str(validated / "data"),
            "--out", str(out),
            "--campaign", campaign,
            "--run", config.ZONA,
        ]
    ) == 0
    dest = out / "training" / CAMPANA
    doc = json.loads(Path(campaign).read_text(encoding="utf-8"))

    path = ROOT / "scripts" / "import_run.py"
    spec = importlib.util.spec_from_file_location("import_run_script", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    runs, fallos = script.load_runs(CAMPANA, dest, doc)
    aggregation = aggregate.build(CAMPANA, runs)
    client = MagicMock()
    client.search_runs.return_value = []
    registro = script.register(CAMPANA, dest, doc, aggregation, fallos, client, None)

    assert registro["runs_creados"]
    rutas = [str(call.args[1]) for call in client.log_artifact.call_args_list]
    assert not any(ruta.endswith("modos.parquet") for ruta in rutas)


# --- `ae_dmd` con `busqueda = "gec"`: curvas, test y control (3.3 y 3.4) ----
GEC_CONFIGS = [{"d": 4, "ridge": 1e-4}, {"d": 8, "ridge": 1e-4}]
GEC_PARAMS = {
    "entradas": ["meteo"],
    "encoder": "mlp",
    "beta": 0,
    "h": 6,
    "m": 24,
    "busqueda": "gec",
    "semillas": 1,
    "seed": 0,
    "pasos_entrenamiento": 6,
    "epocas_min": 2,
    "epocas_max": 3,
    "tolerancia": 0.05,
}


@pytest.fixture(scope="module")
def gec_out(validated) -> object:
    """Salida de una campana GEC sintetica con espacio y ventanas reducidos."""
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(aedmd, "CONFIGS_GEC", GEC_CONFIGS)
    monkeypatch.setattr(aedmd, "RIDGES_GEC", (1e-4,))
    monkeypatch.setattr(partition, "N_WINDOWS", 8)
    out = validated / "out-gec"
    try:
        code = runner.main(
            [
                "--data", str(validated / "data"),
                "--out", str(out),
                "--campaign", _campaign(validated, "ae_dmd", GEC_PARAMS),
                "--run", config.ZONA,
            ]
        )
    finally:
        monkeypatch.undo()
    assert code == 0
    (Path(out) / "campaign.json").write_bytes(
        (Path(validated) / "campaign.json").read_bytes()
    )
    return out


def test_zona_ae_dmd_gec_escribe_curvas_y_params(gec_out):
    base = gec_out / "training" / CAMPANA
    for slug in config.ALL_SERIES:
        folder = base / slug
        for nombre in (runner.PARAMS_FILE, runner.METRICS_FILE, runner.PREDICTIONS_FILE):
            assert (folder / nombre).exists(), (slug, nombre)

    zona = base / config.ZONA
    for nombre in (
        runner.PARAMS_FILE,
        "configs.json",
        "reconstruccion.parquet",
        "entrenamiento.json",
        "curvas.json",
    ):
        assert (zona / nombre).exists(), nombre
    for nombre in ("modos.parquet", "modos_temporada.parquet", "operadores.npz"):
        assert not (zona / nombre).exists(), nombre

    zona_params = json.loads((zona / runner.PARAMS_FILE).read_text(encoding="utf-8"))
    zona_configs = json.loads((zona / "configs.json").read_text(encoding="utf-8"))
    ae = zona_params["ae"]
    assert ae["busqueda"] == "gec"
    assert ae["tolerancia"] == pytest.approx(0.05)
    assert "epocas" not in ae and "paso_ventanas" not in ae
    assert ae["epocas_test"] >= 1
    assert "epoca_baja_lr" in ae
    assert set(ae["mejores_epocas"]) == {"n", "min", "mediana", "max"}
    assert ae["mejores_epocas"]["n"] == 8
    assert len(zona_configs["configs"]) == len(GEC_CONFIGS)
    assert set(zona_configs["control_test"]) == {"mejor_rmse", "elegida"}
    assert (
        zona_configs["control_test"]["elegida"]["config"] == zona_configs["elegida"]
    )
    assert len(zona_params["seleccion"]["ventanas"]) == 5

    curvas = json.loads((zona / "curvas.json").read_text(encoding="utf-8"))
    assert set(curvas) == {"busqueda", "reajuste", "test"}
    gec = {f"2023-{mes:02d}" for mes in (4, 5, 6, 7, 8)}
    assert {c["ventana"] for c in curvas["busqueda"]} == gec
    assert len(curvas["busqueda"]) == len(gec) * len(GEC_CONFIGS)
    assert {c["origen"] for c in curvas["reajuste"]} == {"busqueda", "reajuste", "fijo"}
    assert set(curvas["test"]) == {"epocas", "baja_lr_en"}

    reconstruccion = pd.read_parquet(zona / "reconstruccion.parquet")
    assert len(reconstruccion.columns) == 6
    assert len(reconstruccion) > 24 * 30
    entrenamiento = json.loads((zona / "entrenamiento.json").read_text(encoding="utf-8"))
    assert entrenamiento["ventana"] == partition.TEST_WINDOW
    assert len(entrenamiento["semillas"]) == 1
    assert len(entrenamiento["semillas"][0]["rec"]) == ae["epocas_test"]


def test_import_run_registra_ae_gec_y_modelos_lo_lista(gec_out):
    """`import_run` acepta la salida GEC y `listar`/`listar_dmd` la separan."""
    import importlib.util
    from unittest.mock import MagicMock

    from sinca.dashboard.calc import campaigns
    from sinca.train import aggregate

    dest = gec_out / "training" / CAMPANA
    (dest / "resumen.json").write_text(
        json.dumps(
            {"campana": CAMPANA, "corridas": [{"run": config.ZONA, "estado": "SUCCEEDED"}]}
        ),
        encoding="utf-8",
    )
    doc = json.loads((gec_out / "campaign.json").read_text(encoding="utf-8"))

    path = ROOT / "scripts" / "import_run.py"
    spec = importlib.util.spec_from_file_location("import_run_gec", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    runs, fallos = script.load_runs(CAMPANA, dest, doc)
    aggregation = aggregate.build(CAMPANA, runs)
    metricas_path = script.save_metricas(dest, aggregation.tabla)
    client = MagicMock()
    client.search_runs.return_value = []
    registro = script.register(
        CAMPANA, dest, doc, aggregation, fallos, client, metricas_path
    )

    assert registro["runs_creados"]
    rutas = [str(call.args[1]) for call in client.log_artifact.call_args_list]
    assert any(ruta.endswith("configs.json") for ruta in rutas)
    assert not any(ruta.endswith("modos.parquet") for ruta in rutas)

    inventario = {c.nombre for c in campaigns.listar(gec_out).campanas}
    assert CAMPANA in inventario
    dmd = {c.nombre for c in campaigns.listar_dmd(gec_out).campanas}
    assert CAMPANA not in dmd


# --- Salida alterna con `transformacion = "log1p"` (design 7, 4.1) -----------
def _assert_log_files(base, ventanas):
    zona = base / config.ZONA
    log = json.loads((zona / "log.json").read_text(encoding="utf-8"))
    assert log["transformacion"] == "log1p"
    assert set(log["sigma2"]) == set(ventanas)
    assert set(log["n"]) == set(ventanas)
    assert set(log["tope"]) == set(ventanas)
    assert set(log["recortes"]) == set(ventanas)
    for ventana in ventanas:
        for slug in config.ALL_SERIES:
            assert len(log["sigma2"][ventana][slug]) == 24
            assert len(log["n"][ventana][slug]) == 24
            assert isinstance(log["tope"][ventana][slug], float)
        for series in log["recortes"][ventana].values():
            assert set(series) == set(config.ALL_SERIES)
            for datos in series.values():
                assert datos["pasos"] >= datos["recortados"] >= 0
    assert all(isinstance(fila, list) and len(fila) == 3 for fila in log["sin_corregir"])
    return log


def _assert_alterna(base, log):
    """Las 6 carpetas traen la alterna y la principal es la sin correccion."""
    assert any(
        valor > 0
        for ventana in log["sigma2"].values()
        for serie in ventana.values()
        for valor in serie
    )
    for slug in config.ALL_SERIES:
        folder = base / slug
        principal = pd.read_parquet(folder / runner.PREDICTIONS_FILE)
        alterna = pd.read_parquet(folder / "predictions_bc.parquet")
        metrics = json.loads((folder / runner.METRICS_FILE).read_text(encoding="utf-8"))
        metrics_bc = json.loads(
            (folder / "metrics_bc.json").read_text(encoding="utf-8")
        )
        assert list(alterna.columns) == list(principal.columns)
        claves = ["ventana", "tramo", "timestamp", "y_true"]
        pd.testing.assert_frame_equal(
            principal[claves], alterna[claves], check_dtype=False
        )
        assert not alterna["y_pred"].equals(principal["y_pred"])
        assert set(metrics_bc) == set(metrics)
        assert metrics_bc["serie"] == slug
        assert len(metrics_bc["metricas"]) == len(metrics["metricas"])


def test_zona_dmd_log_escribe_la_alterna(validated, monkeypatch):
    import importlib.util

    from sinca.train import aggregate

    monkeypatch.setattr(dmdc, "DELAYS_AMPLIADO", (3, 4))
    monkeypatch.setattr(dmdc, "METEO_DELAYS_AMPLIADO", (2,))
    monkeypatch.setattr(dmdc, "RANKS_AMPLIADO", (2, 3))
    monkeypatch.setattr(dmdc, "CONTROLS_AMPLIADO", ("ridge-1e-3",))
    monkeypatch.setattr(partition, "N_WINDOWS", 2)
    out = validated / "out-log-dmdc"
    campaign = _campaign(
        validated,
        "dmd_entradas",
        {
            "entradas": ["meteo"],
            "espacio": "ampliado",
            "transformacion": "log1p",
            "n_boot": 0,
        },
    )
    code = runner.main(
        [
            "--data", str(validated / "data"),
            "--out", str(out),
            "--campaign", campaign,
            "--run", config.ZONA,
        ]
    )

    assert code == 0
    base = out / "training" / CAMPANA
    ventanas = [*partition.windows(), partition.TEST_WINDOW]
    log = _assert_log_files(base, ventanas)
    assert log["recortes"][ventanas[0]]["train"]
    assert set(log["recortes"][partition.TEST_WINDOW]) == {"train", "test"}
    _assert_alterna(base, log)

    # `import_run` baja la salida completa y arma `metricas.parquet` de la principal.
    path = ROOT / "scripts" / "import_run.py"
    spec = importlib.util.spec_from_file_location("import_run_log", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    dest = script.fetch(Store(str(out)), CAMPANA, validated / "import-log-dmdc")
    for slug in config.ALL_SERIES:
        assert (dest / slug / "predictions_bc.parquet").is_file()
        assert (dest / slug / "metrics_bc.json").is_file()
    assert (dest / config.ZONA / "log.json").is_file()

    doc = json.loads(Path(campaign).read_text(encoding="utf-8"))
    runs, fallos = script.load_runs(CAMPANA, dest, doc)
    aggregation = aggregate.build(CAMPANA, runs)
    slug = config.ALL_SERIES[0]
    principal = json.loads((dest / slug / runner.METRICS_FILE).read_text(encoding="utf-8"))
    item = principal["metricas"][0]
    fila = aggregation.tabla
    fila = fila[
        (fila["serie"] == slug)
        & (fila["ventana"] == item["ventana"])
        & (fila["tramo"] == item["tramo"])
        & (fila["metrica"] == item["metrica"])
    ]
    assert len(fila) == 1
    assert fila["valor"].iloc[0] == pytest.approx(item["valor"])


def test_zona_ae_log_escribe_la_alterna(validated, monkeypatch):
    monkeypatch.setattr(aedmd, "CONFIGS", AE_CONFIGS)
    monkeypatch.setattr(aedmd, "REEMPLAZO_BUSQUEDA", {})
    monkeypatch.setattr(partition, "N_WINDOWS", 2)
    params = dict(AE_PARAMS)
    params.update({"entradas": ["meteo"], "beta": 0, "transformacion": "log1p"})
    out = validated / "out-log-ae"
    code = runner.main(
        [
            "--data", str(validated / "data"),
            "--out", str(out),
            "--campaign", _campaign(validated, "ae_dmd", params),
            "--run", config.ZONA,
        ]
    )

    assert code == 0
    base = out / "training" / CAMPANA
    ventanas = [*partition.windows(), partition.TEST_WINDOW]
    log = _assert_log_files(base, ventanas)
    _assert_alterna(base, log)

# --- `ae_dmd` flujo `fija` (relanzamiento, design 2, 5 y 6) -------------------
AE_FIJA_CONFIG = {
    "entradas": ["meteo", "calendario"],
    "encoder": "mlp",
    "beta": 0,
    "h": 6,
    "m": 2,
    "busqueda": "fija",
    "epocas": 4,
    "cortes": [2],
    "config_fija": {"d": 8, "ridge": 1e-3},
    "semillas": 2,
    "seed": 0,
    "pasos_entrenamiento": 6,
    "calibracion": {"modo": "apartar"},
}


def _ae_fija_monkeypatch(n_windows: int = 2) -> pytest.MonkeyPatch:
    """Ventanas, test y pares reducidos para el flujo `fija` sintetico."""
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(partition, "N_WINDOWS", n_windows)
    if n_windows > 2:
        return monkeypatch
    monkeypatch.setattr(partition, "TEST_INI", "2026-01-01 00:00")
    monkeypatch.setattr(partition, "TEST_FIN", "2026-01-20 23:00")
    monkeypatch.setattr(partition, "TEST_TRAIN_INI", "2025-11-01 00:00")
    monkeypatch.setattr(partition, "REF_INI", "2026-01-05 00:00")
    monkeypatch.setattr(partition, "REF_FIN", "2026-01-10 23:00")
    monkeypatch.setattr(aedmd, "REEMPLAZO_BUSQUEDA", {})
    original = dmdc.train_pairs

    def pocos(ventana, h, m=None):
        pares = original(ventana, h, m=m)
        if len(pares) <= 300:
            return pares
        recorte = slice(0, 300)
        return dmdc.Pares(
            x0=pares.x0[recorte],
            c=None if pares.c is None else pares.c[recorte],
            x1=pares.x1[recorte],
            w=pares.w[recorte],
            pos=pares.pos[recorte],
        )

    monkeypatch.setattr(dmdc, "train_pairs", pocos)

    def prohibido(*args, **kwargs):
        raise AssertionError("busqueda no aplica con busqueda 'fija'")

    monkeypatch.setattr(dmdc, "choose_elegida", prohibido)
    monkeypatch.setattr(aedmd, "search_ae", prohibido)
    return monkeypatch


def _correr_ae_fija(validated, nombre: str, params: dict, n_windows: int = 2):
    """Corre `zona.run` con `busqueda = 'fija'` y anota si hubo `B`."""
    monkeypatch = _ae_fija_monkeypatch(n_windows=n_windows)
    original_ops = aedmd._operadores_de_red
    registro = {"b": []}

    def registrar(net, pares, ridge):
        A, B = original_ops(net, pares, ridge)
        registro["b"].append(B is not None)
        return A, B

    monkeypatch.setattr(aedmd, "_operadores_de_red", registrar)
    try:
        campaign = _campaign(
            validated, "ae_dmd", params, archivo=f"campaign-{nombre}.json"
        )
        out = validated / nombre
        zona.run(
            {
                "campana": CAMPANA,
                "modelo": "ae_dmd",
                "params": dict(params),
                "series": config.ZONA,
                "image_tag": "test",
            },
            str(validated / "data"),
            str(out),
            campaign,
        )
        base = out / "training" / CAMPANA
        (base / "campaign.json").write_text(
            Path(campaign).read_text(encoding="utf-8"), encoding="utf-8"
        )
    finally:
        monkeypatch.undo()
    return out, registro


@pytest.fixture(scope="module")
def ae_fija_out(validated):
    """`zona.run` sintetico con `busqueda = 'fija'`, 2 semillas, 4 epocas y corte 2."""
    return _correr_ae_fija(validated, "out-ae-fija", AE_FIJA_CONFIG)


@pytest.fixture(scope="module")
def ae_fija_meteo_out(validated):
    """Igual al anterior pero con `entradas = ['meteo']` (sin `B`)."""
    params = {**AE_FIJA_CONFIG, "entradas": ["meteo"]}
    return _correr_ae_fija(validated, "out-ae-fija-meteo", params)


def test_zona_ae_fija(ae_fija_out):
    """Relanzamiento (design 2): flujo `fija` sin busqueda ni eleccion."""
    out, registro = ae_fija_out
    base = out / "training" / CAMPANA
    zona_dir = base / config.ZONA

    configs = json.loads((zona_dir / "configs.json").read_text(encoding="utf-8"))
    assert configs["sin_eleccion"] is True
    assert "control_test" not in configs
    assert configs["elegida"] == {"d": 8, "ridge": 1e-3, "corte": 4}
    assert len(configs["configs"]) == 1
    assert all(row["elegida"] is False for row in configs["configs"])
    assert not (zona_dir / "calibracion.json").exists()

    for slug in config.ALL_SERIES:
        folder = base / slug
        for nombre in (
            runner.PREDICTIONS_FILE,
            runner.METRICS_FILE,
            runner.PARAMS_FILE,
        ):
            assert (folder / nombre).is_file(), (slug, nombre)
        assert not (folder / "predictions_ridge.parquet").exists()
        assert not (folder / "predictions_pre.parquet").exists()
        serie = pd.read_parquet(folder / runner.PREDICTIONS_FILE)
        assert set(serie["ventana"]) == {"2023-01", "2023-02", "test"}

    pred = pd.read_parquet(zona_dir / "hp_predicciones.parquet")
    assert list(pred.columns) == [
        "variante",
        "corte",
        "combo",
        "semilla",
        "tramo",
        "ventana",
        "timestamp",
        *config.ALL_SERIES,
    ]
    assert set(pred["variante"]) == {"aprendida"}
    assert pred["combo"].isna().all()
    assert set(pred["corte"]) == {2, 4}
    assert set(pred["tramo"]) == {"valid", "test", "bloques"}
    assert set(pred["ventana"]) == {"2023-01", "2023-02", "test"}
    assert set(pred["semilla"]) == {-1, 0, 1}
    assert registro["b"] and all(registro["b"])

    params = json.loads(
        (zona_dir / runner.PARAMS_FILE).read_text(encoding="utf-8")
    )
    ae = params["ae"]
    assert ae["busqueda"] == "fija"
    assert ae["epocas"] == 4
    assert ae["cortes"] == [2]
    assert ae["semillas"] == 2
    assert ae["d"] == 8
    assert ae["ridge"] == pytest.approx(1e-3)


def test_zona_ae_fija_sin_calendario_no_tiene_b(ae_fija_meteo_out):
    """Sin `calendario`, el ridge de los cortes no arma `B` (None)."""
    out, registro = ae_fija_meteo_out
    zona_dir = out / "training" / CAMPANA / config.ZONA
    assert registro["b"]
    assert not any(registro["b"])
    pred = pd.read_parquet(zona_dir / "hp_predicciones.parquet")
    assert set(pred["tramo"]) == {"valid", "test", "bloques"}
    assert set(pred["corte"]) == {2, 4}


def test_hp_predicciones_ae_fija_semillas_y_ensamble(validated):
    """Spec 'Semillas y ensamble': 3 semillas y 2 cortes; ensamble = media."""
    params = {**AE_FIJA_CONFIG, "semillas": 3}
    out, _ = _correr_ae_fija(validated, "out-ae-fija-pred", params, n_windows=1)
    base = out / "training" / CAMPANA
    zona_dir = base / config.ZONA
    pred = pd.read_parquet(zona_dir / "hp_predicciones.parquet")
    assert set(pred["semilla"]) == {-1, 0, 1, 2}
    assert set(pred["corte"]) == {2, 4}

    claves = ["ventana", "tramo", "corte", "timestamp"]
    cols = list(config.ALL_SERIES)
    por_semilla = pred[pred["semilla"] != -1]
    ensamble = pred[pred["semilla"] == -1]
    assert (por_semilla.groupby(claves)["semilla"].count() == 3).all()
    media = por_semilla.groupby(claves, as_index=False)[cols].mean()
    unido = ensamble.merge(media, on=claves, suffixes=("_ens", "_med"))
    assert len(unido) == len(ensamble)
    for col in cols:
        assert np.allclose(unido[f"{col}_ens"], unido[f"{col}_med"], equal_nan=True)

    final = ensamble[
        (ensamble["corte"] == 4) & (ensamble["tramo"].isin(["valid", "test"]))
    ]
    for slug in config.ALL_SERIES:
        serie = pd.read_parquet(base / slug / runner.PREDICTIONS_FILE)
        unido = serie[["ventana", "tramo", "timestamp", "y_pred"]].merge(
            final[["ventana", "tramo", "timestamp", slug]],
            on=["ventana", "tramo", "timestamp"],
            how="left",
        )
        assert np.allclose(unido["y_pred"], unido[slug], equal_nan=True)


def _ventana_sintetica(validated, nombre: str, entradas=("meteo", "calendario")):
    """Ventana del `validated/` sintetico con las mismas entradas del run."""
    frame = zona_frame.load(Store(str(validated / "data")), entradas=entradas)
    return zona_frame.ventana_data(frame, nombre)


def test_ae_fija_operadores_claves(ae_fija_out):
    """Relanzamiento (design 6): `operadores.npz` con A, B, media y desv."""
    out, _registro = ae_fija_out
    zona_dir = out / "training" / CAMPANA / config.ZONA
    with np.load(zona_dir / "operadores.npz") as operadores:
        claves = set(operadores.files)
        for ventana in ("2023-01", "2023-02", "test"):
            for semilla in (0, 1):
                prefijo = f"{ventana}_s{semilla}"
                for sufijo in ("A", "B", "media", "desv", "cmedia", "cdesv"):
                    assert f"{prefijo}_{sufijo}" in claves, (prefijo, sufijo)
        assert operadores["2023-01_s0_A"].shape == (8, 8)


def test_ae_fija_operadores_sin_calendario(ae_fija_meteo_out):
    """Sin calendario no hay `B`, `cmedia` ni `cdesv` (design 6)."""
    out, _registro = ae_fija_meteo_out
    zona_dir = out / "training" / CAMPANA / config.ZONA
    with np.load(zona_dir / "operadores.npz") as operadores:
        claves = set(operadores.files)
    for sufijo in ("B", "cmedia", "cdesv"):
        assert f"2023-01_s0_{sufijo}" not in claves
    for sufijo in ("A", "media", "desv"):
        assert f"2023-01_s0_{sufijo}" in claves


def test_ae_fija_red_guardada_reproduce_prediccion(ae_fija_out, validated):
    """Spec 'Red guardada': la red final recargada predice igual (1e-5)."""
    pytest.importorskip("torch")
    out, _registro = ae_fija_out
    zona_dir = out / "training" / CAMPANA / config.ZONA
    zonas = list((zona_dir / "redes").glob("*.pt"))
    assert len(zonas) == 3 * 2
    archivo = zona_dir / "redes" / aedmd.nombre_red_ae("2023-01", 0, 4)
    assert archivo.is_file()
    datos = aedmd.cargar_red_ae(archivo.read_bytes())
    meta = datos["meta"]
    for campo in (
        "encoder",
        "h",
        "m",
        "d",
        "ridge",
        "entradas",
        "A",
        "B",
        "media",
        "desv",
    ):
        assert campo in meta, campo
    ventana = _ventana_sintetica(validated, "2023-01")
    ini, fin = ventana.tramos["valid"]
    pred = aedmd.predict_range_ae(
        ventana,
        datos["red"],
        np.asarray(meta["A"], dtype=float),
        np.asarray(meta["B"], dtype=float),
        int(meta["h"]),
        int(meta["m"]),
        ini,
        fin,
    )
    filas = pd.read_parquet(zona_dir / "hp_predicciones.parquet")
    fila = filas[
        (filas["ventana"] == "2023-01")
        & (filas["tramo"] == "valid")
        & (filas["semilla"] == 0)
        & (filas["corte"] == 4)
        & (filas["variante"] == "aprendida")
    ].sort_values("timestamp")
    assert len(fila) == len(pred)
    for i, slug in enumerate(config.ALL_SERIES):
        assert np.allclose(
            pred[:, i], fila[slug].to_numpy(dtype=float), atol=1e-5, equal_nan=True
        )


def test_ae_fija_hp_linealidad(ae_fija_out):
    """Relanzamiento (design 6): formato de Koopman, latente del AE."""
    out, _registro = ae_fija_out
    zona_dir = out / "training" / CAMPANA / config.ZONA
    linealidad = pd.read_parquet(zona_dir / "hp_linealidad.parquet")
    assert {
        "ventana",
        "tramo",
        "semilla",
        "combo",
        "corte",
        "zona",
        "variante",
        "k",
        "num_lin",
        "den_lin",
        "quieto",
        "n",
    } <= set(linealidad.columns)
    assert linealidad["combo"].isna().all()
    assert set(linealidad["variante"]) == {"aprendida"}
    assert set(linealidad["ventana"]) == {"2023-01", "2023-02", "test"}
    assert set(linealidad["tramo"]) == {"valid", "test"}
    assert set(linealidad["semilla"]) == {0, 1}
    assert set(linealidad["corte"]) == {2, 4}
    assert set(linealidad["k"]) == set(range(1, 25))
    assert np.isfinite(linealidad["num_lin"]).all()
    assert np.isfinite(linealidad["den_lin"]).all()
    assert np.isfinite(linealidad["quieto"]).all()


def test_ae_fija_hp_corte_brecha_sin_bloques(ae_fija_out, validated):
    """Spec 'Brecha sin bloques': `n_train` descuenta los bloques."""
    out, _registro = ae_fija_out
    zona_dir = out / "training" / CAMPANA / config.ZONA
    hp_corte = pd.read_parquet(zona_dir / "hp_corte.parquet")
    assert list(hp_corte.columns) == [
        "ventana",
        "tramo",
        "semilla",
        "combo",
        "corte",
        "rmse_train",
        "rmse_eval",
        "n_train",
        "n_eval",
        "recortes",
        "rho_ridge",
    ]
    assert len(hp_corte) == 3 * 2 * 2
    assert hp_corte["combo"].isna().all()
    assert hp_corte["rho_ridge"].isna().all()
    assert set(hp_corte["recortes"]) == {0}
    assert set(hp_corte["ventana"]) == {"2023-01", "2023-02", "test"}
    assert set(hp_corte["tramo"]) == {"valid", "test"}
    assert set(hp_corte["corte"]) == {2, 4}
    assert set(hp_corte["semilla"]) == {0, 1}
    assert np.isfinite(hp_corte["rmse_train"]).all()
    assert np.isfinite(hp_corte["rmse_eval"]).all()

    from sinca.train import calibracion

    ventana = _ventana_sintetica(validated, "2023-01")
    bloques = calibracion.bloques(ventana, 6)
    ini_t, fin_t = ventana.tramos["train"]
    rel = np.arange(0, fin_t - ini_t + 1, aedmd.PASO_RMSE_TRAIN)
    en_bloque = np.zeros(len(ventana.index), dtype=bool)
    for b_ini, b_fin in bloques.rangos:
        en_bloque[b_ini : b_fin + 1] = True
    esperado = int(np.sum(~en_bloque[ini_t + rel]))
    assert 0 < esperado < len(rel)
    fila = hp_corte[
        (hp_corte["ventana"] == "2023-01")
        & (hp_corte["semilla"] == 0)
        & (hp_corte["corte"] == 4)
    ]
    assert len(fila) == 1
    assert int(fila["n_train"].iloc[0]) == esperado


def test_ae_fija_hp_reconstruccion(ae_fija_out, validated):
    """Relanzamiento (design 6): reconstruccion del instante t y ensamble."""
    pytest.importorskip("torch")
    out, _registro = ae_fija_out
    zona_dir = out / "training" / CAMPANA / config.ZONA
    rec = pd.read_parquet(zona_dir / "hp_reconstruccion.parquet")
    assert list(rec.columns) == [
        "variante",
        "corte",
        "combo",
        "semilla",
        "tramo",
        "ventana",
        "timestamp",
        *config.ALL_SERIES,
    ]
    assert set(rec["variante"]) == {"aprendida"}
    assert rec["combo"].isna().all()
    assert set(rec["tramo"]) == {"valid", "test"}
    assert set(rec["corte"]) == {2, 4}
    assert set(rec["semilla"]) == {-1, 0, 1}
    assert set(rec["ventana"]) == {"2023-01", "2023-02", "test"}
    claves = ["ventana", "tramo", "corte", "timestamp"]
    cols = list(config.ALL_SERIES)
    base = rec[rec["semilla"] != -1]
    ens = rec[rec["semilla"] == -1]
    assert (base.groupby(claves)["semilla"].count() == 2).all()
    media = base.groupby(claves, as_index=False)[cols].mean()
    unido = ens.merge(media, on=claves, suffixes=("_ens", "_med"))
    assert len(unido) == len(ens)
    for col in cols:
        assert np.allclose(unido[f"{col}_ens"], unido[f"{col}_med"], equal_nan=True)

    archivo = zona_dir / "redes" / aedmd.nombre_red_ae("2023-01", 0, 4)
    datos = aedmd.cargar_red_ae(archivo.read_bytes())
    meta = datos["meta"]
    ventana = _ventana_sintetica(validated, "2023-01")
    ini, fin = ventana.tramos["valid"]
    esperado, _rmse = aedmd._reconstruccion(
        ventana, datos["red"], int(meta["h"]), int(meta["m"]), ini, fin
    )
    fila = rec[
        (rec["ventana"] == "2023-01")
        & (rec["tramo"] == "valid")
        & (rec["semilla"] == 0)
        & (rec["corte"] == 4)
    ].sort_values("timestamp")
    assert len(fila) == len(esperado)
    for i, slug in enumerate(config.ALL_SERIES):
        assert np.allclose(
            esperado[:, i], fila[slug].to_numpy(dtype=float), equal_nan=True
        )


def test_ae_fija_verificacion(ae_fija_out):
    """Design 9: `verificacion.json` sin faltantes ni vacios; 111/3*... redes."""
    out, _registro = ae_fija_out
    zona_dir = out / "training" / CAMPANA / config.ZONA
    doc = json.loads((zona_dir / "verificacion.json").read_text(encoding="utf-8"))
    assert doc == {"faltan": [], "vacios": []}
    assert len(list((zona_dir / "redes").glob("*.pt"))) == 3 * 2
    for nombre in (
        "operadores.npz",
        "hp_predicciones.parquet",
        "hp_linealidad.parquet",
        "hp_corte.parquet",
        "hp_reconstruccion.parquet",
        "hp_curvas.json",
        "bloques.json",
        "configs.json",
        "params.json",
    ):
        assert (zona_dir / nombre).is_file(), nombre


def test_zona_ae_fija_bloques_y_curvas(ae_fija_out):
    """Relanzamiento (design 1 y 6): `bloques.json` y `hp_curvas.json`."""
    out, _registro = ae_fija_out
    zona_dir = out / "training" / CAMPANA / config.ZONA
    bloques = json.loads((zona_dir / "bloques.json").read_text(encoding="utf-8"))
    assert bloques["h"] == 6
    assert set(bloques["ventanas"]) == {"2023-01", "2023-02", "test"}
    for registro in bloques["ventanas"].values():
        assert {
            "bloques",
            "pares_train",
            "pares_perdidos",
            "pares_perdidos_pct",
            "filas_calibracion",
            "dias_episodio",
        } <= set(registro)
        assert set(registro["filas_calibracion"]) == set(config.ALL_SERIES)
        assert set(registro["dias_episodio"]) == set(config.ALL_SERIES)

    curvas = json.loads((zona_dir / "hp_curvas.json").read_text(encoding="utf-8"))
    assert set(curvas) == {"curvas"}
    assert len(curvas["curvas"]) == 3 * 2
    assert {c["ventana"] for c in curvas["curvas"]} == {"2023-01", "2023-02", "test"}
    assert {c["semilla"] for c in curvas["curvas"]} == {0, 1}
    for c in curvas["curvas"]:
        assert c["combo"] is None
        assert len(c["historial"]) == 4
        assert all({"rec", "pred"} <= set(fila) for fila in c["historial"])


def test_ae_fija_37_ventanas_con_historial(validated):
    """Design 6: `hp_curvas.json` trae la historia de las 37 ventanas x semilla."""
    params = {
        **AE_FIJA_CONFIG,
        "h": 2,
        "m": 1,
        "epocas": 1,
        "cortes": [],
        "config_fija": {"d": 2, "ridge": 1e-3},
        "semillas": 1,
    }
    monkeypatch = _ae_fija_monkeypatch(n_windows=36)
    monkeypatch.setattr(partition, "TEST_INI", "2026-01-01 00:00")
    monkeypatch.setattr(partition, "TEST_FIN", "2026-01-02 23:00")
    monkeypatch.setattr(partition, "TEST_TRAIN_INI", "2025-12-01 00:00")
    monkeypatch.setattr(partition, "REF_INI", "2026-01-02 00:00")
    monkeypatch.setattr(partition, "REF_FIN", "2026-01-02 23:00")
    original = dmdc.train_pairs

    def poquisimos(ventana, h, m=None):
        pares = original(ventana, h, m=m)
        if len(pares) <= 20:
            return pares
        recorte = slice(0, 20)
        return dmdc.Pares(
            x0=pares.x0[recorte],
            c=None if pares.c is None else pares.c[recorte],
            x1=pares.x1[recorte],
            w=pares.w[recorte],
            pos=pares.pos[recorte],
        )

    monkeypatch.setattr(dmdc, "train_pairs", poquisimos)
    try:
        campaign = _campaign(
            validated, "ae_dmd", params, archivo="campaign-ae-fija-37.json"
        )
        out = validated / "out-ae-fija-37"
        zona.run(
            {
                "campana": CAMPANA,
                "modelo": "ae_dmd",
                "params": dict(params),
                "series": config.ZONA,
                "image_tag": "test",
            },
            str(validated / "data"),
            str(out),
            campaign,
        )
    finally:
        monkeypatch.undo()
    zona_dir = out / "training" / CAMPANA / config.ZONA
    curvas = json.loads((zona_dir / "hp_curvas.json").read_text(encoding="utf-8"))
    nombres = [*partition.windows(), partition.TEST_WINDOW]
    assert len(nombres) == 37
    assert len(curvas["curvas"]) == 37
    assert {c["ventana"] for c in curvas["curvas"]} == set(nombres)
    assert all(len(c["historial"]) == 1 for c in curvas["curvas"])
    bloques = json.loads((zona_dir / "bloques.json").read_text(encoding="utf-8"))
    assert set(bloques["ventanas"]) == set(nombres)


# --- `koopman`: 3 variantes y archivos `koopman_*` (tramo 7) ------------------
KOOP_CONFIGS = [{"d": 4}, {"d": 8}]
KOOP_PARAMS = {
    "entradas": ["meteo", "calendario"],
    "encoder": "mlp",
    "h": 6,
    "m": 24,
    "epocas": 1,
    "epocas_pre": 1,
    "w_lin": {"64": 1.0, "128": 1.0},
    "semillas": 1,
    "seed": 0,
    "paso_ventanas": 1,
    "dinamica": "modal",
    "inicio": "precalentado",
    "tolerancia": 0.02,
}


@pytest.fixture(scope="module")
def koop_out(validated) -> object:
    """Salida de una campana `koopman` sintetica (espacio y ventanas reducidos)."""
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(koopman, "CONFIGS_KOOP", KOOP_CONFIGS)
    monkeypatch.setattr(partition, "N_WINDOWS", 2)
    out = validated / "out-koop"
    campaign = _campaign(
        validated, "koopman", KOOP_PARAMS, archivo="campaign-koop.json"
    )
    try:
        cfg = {
            "campana": CAMPANA,
            "modelo": "koopman",
            "params": KOOP_PARAMS,
            "series": config.ZONA,
            "image_tag": "test",
        }
        zona.run(cfg, str(validated / "data"), str(out), campaign)
        yield out, campaign
    finally:
        monkeypatch.undo()


def test_zona_koopman_tres_variantes_y_archivos(koop_out):
    out, _campaign_path = koop_out
    base = out / "training" / CAMPANA
    for slug in config.ALL_SERIES:
        folder = base / slug
        for nombre in (
            runner.PREDICTIONS_FILE,
            "predictions_ridge.parquet",
            "predictions_pre.parquet",
        ):
            assert (folder / nombre).is_file(), (slug, nombre)
        for nombre in ("metrics.json", "metrics_ridge.json", "metrics_pre.json"):
            assert (folder / nombre).is_file(), (slug, nombre)

    zona_dir = base / config.ZONA
    for nombre in (
        runner.PARAMS_FILE,
        "configs.json",
        "koopman_linealidad.parquet",
        "koopman_error.parquet",
        "koopman_modos.parquet",
        "koopman_curvas.json",
    ):
        assert (zona_dir / nombre).is_file(), nombre
    for nombre in ("modos.parquet", "operadores.npz", "reconstruccion.parquet"):
        assert not (zona_dir / nombre).exists(), nombre

    params = json.loads((zona_dir / runner.PARAMS_FILE).read_text(encoding="utf-8"))
    assert params["modelo"] == "koopman"
    assert params["koopman"]["encoder"] == "mlp"
    assert params["koopman"]["entradas"] == ["meteo", "calendario"]
    assert params["koopman"]["d"] == params["elegida"]["d"]
    assert params["koopman"]["epocas"] == 1
    assert params["koopman"]["epocas_pre"] == 1
    assert params["koopman"]["w_lin"] == {"64": 1.0, "128": 1.0}
    assert params["koopman"]["K"] == list(koopman.K_PASOS)
    assert params["koopman"]["dinamica"] == "modal"
    assert params["koopman"]["inicio"] == "precalentado"

    configs = json.loads((zona_dir / "configs.json").read_text(encoding="utf-8"))
    assert len(configs["configs"]) == len(KOOP_CONFIGS)
    assert sum(row["elegida"] for row in configs["configs"]) == 1
    assert "control_test" in configs

    linealidad = pd.read_parquet(zona_dir / "koopman_linealidad.parquet")
    assert {"ventana", "semilla", "k", "zona", "variante"}.issubset(linealidad.columns)
    modos = pd.read_parquet(zona_dir / "koopman_modos.parquet")
    assert set(modos["momento"]) == {"inicio", "final"}
    curvas = json.loads((zona_dir / "koopman_curvas.json").read_text(encoding="utf-8"))
    assert "curvas" in curvas
    assert not (base / config.ALL_SERIES[0] / "predictions_bc.parquet").exists()


def test_import_run_acepta_y_listar_incluye_koopman(koop_out):
    """`import_run` lee la salida sintetica y Modelos lista la campana (7.4)."""
    import importlib.util

    from sinca.dashboard.calc import campaigns
    from sinca.train import aggregate

    out, campaign = koop_out
    dest = out / "training" / CAMPANA
    (dest / "resumen.json").write_text(
        json.dumps(
            {
                "estado": "COMPLETA",
                "corridas": [{"run": config.ZONA, "estado": "SUCCEEDED"}],
            }
        ),
        encoding="utf-8",
    )
    doc = json.loads(Path(campaign).read_text(encoding="utf-8"))

    spec = importlib.util.spec_from_file_location(
        "import_run_koop", ROOT / "scripts" / "import_run.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    runs, fallos = script.load_runs(CAMPANA, dest, doc)
    assert not fallos
    assert set(runs) == set(config.ALL_SERIES)

    tabla = aggregate.build(CAMPANA, runs).tabla
    assert len(tabla)
    script.save_metricas(dest, tabla)

    nombres = {item.nombre for item in campaigns.listar(str(out)).campanas}
    assert CAMPANA in nombres

# --- `koopman_hp`: busqueda y reajuste de punta a punta (tramo 5) -------------
KHP_CONFIG = {
    "entradas": ["meteo", "calendario"],
    "h": 6,
    "m": 2,
    "d": 16,
    "decoder": "lineal",
    "aumentado": False,
    "w_lin_base": 1.0,
    "paso_ventanas": 1,
    "seed": 0,
    "tolerancia": 0.02,
}
KHP_ELEGIDA = {"w_lin_factor": 1, "param_r": "sigmoide", "corte": 2}


@pytest.fixture(scope="module")
def khp_validated(tmp_path_factory) -> object:
    """`validated/` sintetico propio, con el test corto, para `koopman_hp`."""
    root = tmp_path_factory.mktemp("khp")
    index = pd.date_range("2021-01-01", "2026-01-25 23:00", freq="h", tz=TZ)
    h = np.arange(len(index), dtype=float)
    parts = []
    for i, estacion in enumerate(STATIONS):
        parts.append(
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
    store = Store(str(root / "data"))
    write_sinca(store, "validated", pd.concat(parts, ignore_index=True))
    write_open_meteo(
        store,
        "validated",
        pd.DataFrame(
            {
                "timestamp": index,
                "boundary_layer_height": 300.0 + 200.0 * np.sin(2 * np.pi * h / 24.0),
            }
        ),
    )
    return root


def _khp_monkeypatch() -> pytest.MonkeyPatch:
    """Espacio, ventanas y epocas reducidos; `make test` corre en minutos."""
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(partition, "N_WINDOWS", 2)
    monkeypatch.setattr(partition, "TEST_INI", "2026-01-01 00:00")
    monkeypatch.setattr(partition, "TEST_FIN", "2026-01-20 23:00")
    monkeypatch.setattr(partition, "TEST_TRAIN_INI", "2025-11-01 00:00")
    monkeypatch.setattr(partition, "REF_INI", "2026-01-05 00:00")
    monkeypatch.setattr(partition, "REF_FIN", "2026-01-10 23:00")
    monkeypatch.setattr(koopman_hp, "CORTES", (1, 2, 3, 4))
    monkeypatch.setattr(koopman_hp, "E0_HP", 1)
    # Datos sinteticos: la ventana 2023-01 tiene horas (sin reemplazo).
    monkeypatch.setattr(aedmd, "REEMPLAZO_BUSQUEDA", {})
    # Reajuste: 2 valid x 3 semillas en E y el test x 3 semillas x 4 cortes.
    monkeypatch.setattr(koopman_hp, "REDES_ESPERADAS", 18)
    original = dmdc.train_pairs

    def pocos(ventana, h, m=None):
        pares = original(ventana, h, m=m)
        if len(pares) <= 300:
            return pares
        recorte = slice(0, 300)
        return dmdc.Pares(
            x0=pares.x0[recorte],
            c=None if pares.c is None else pares.c[recorte],
            x1=pares.x1[recorte],
            w=pares.w[recorte],
            pos=pares.pos[recorte],
        )

    monkeypatch.setattr(dmdc, "train_pairs", pocos)
    return monkeypatch


@pytest.fixture(scope="module")
def khp_out(khp_validated) -> object:
    """Salida de una busqueda y un reajuste sinteticos de `koopman_hp`."""
    monkeypatch = _khp_monkeypatch()
    try:
        campaign = _campaign(khp_validated, "koopman_hp", KHP_CONFIG)
        out_busqueda = khp_validated / "out-khp-busqueda"
        zona.run(
            {
                "campana": CAMPANA,
                "modelo": "koopman_hp",
                "params": {**KHP_CONFIG, "fase": "busqueda", "semillas": 1},
                "series": config.ZONA,
                "image_tag": "test",
            },
            str(khp_validated / "data"),
            str(out_busqueda),
            campaign,
        )
        out_reajuste = khp_validated / "out-khp-reajuste"
        zona.run(
            {
                "campana": CAMPANA,
                "modelo": "koopman_hp",
                "params": {
                    **KHP_CONFIG,
                    "fase": "reajuste",
                    "semillas": 3,
                    "elegida": dict(KHP_ELEGIDA),
                },
                "series": config.ZONA,
                "image_tag": "test",
            },
            str(khp_validated / "data"),
            str(out_reajuste),
            campaign,
        )
        yield out_busqueda, out_reajuste, campaign
    finally:
        monkeypatch.undo()


def _khp_archivos(base: Path) -> None:
    """6 carpetas con sus 3 predicciones y los archivos hp_* de zona/."""
    for slug in config.ALL_SERIES:
        folder = base / slug
        for nombre in (
            runner.PREDICTIONS_FILE,
            "predictions_ridge.parquet",
            "predictions_pre.parquet",
        ):
            assert (folder / nombre).is_file(), (slug, nombre)
    zona_dir = base / config.ZONA
    for nombre in (
        "hp_curvas.json",
        "hp_linealidad.parquet",
        "hp_error.parquet",
        "hp_modos.parquet",
        "hp_predicciones.parquet",
        "configs.json",
        runner.PARAMS_FILE,
        "verificacion.json",
    ):
        assert (zona_dir / nombre).is_file(), nombre
    verificacion = json.loads(
        (zona_dir / "verificacion.json").read_text(encoding="utf-8")
    )
    assert verificacion == {"faltan": [], "vacios": []}


def test_zona_koopman_hp_busqueda(khp_out):
    out, _reajuste, _campaign_path = khp_out
    base = out / "training" / CAMPANA

    _khp_archivos(base)
    zona_dir = base / config.ZONA
    configs = json.loads((zona_dir / "configs.json").read_text(encoding="utf-8"))
    assert len(configs["configs"]) == 24
    assert sum(row["elegida"] for row in configs["configs"]) == 1
    assert configs["elegida"]["corte"] in (1, 2, 3, 4)
    assert configs["elegida"] == {
        key: configs["elegida"][key]
        for key in ("w_lin_factor", "param_r", "corte")
    }

    params = json.loads((zona_dir / runner.PARAMS_FILE).read_text(encoding="utf-8"))
    hp = params["koopman_hp"]
    assert params["modelo"] == "koopman_hp"
    assert hp["fase"] == "busqueda"
    assert hp["decoder"] == "lineal" and hp["aumentado"] is False
    assert hp["w_lin_base"] == pytest.approx(1.0)
    assert hp["factores"] == list(koopman_hp.FACTORES_W_LIN)
    assert hp["ponderar"] is True
    assert hp["factores_w_lin"] == list(koopman_hp.FACTORES_W_LIN)
    assert hp["params_r"] == list(koopman_hp.PARAMS_R)
    assert hp["semillas_busqueda"] == [0]
    assert hp["E0"] == 1
    assert hp["cortes"] == [1, 2, 3, 4]
    assert hp["K"] == list(koopman_hp.K_PASOS)
    assert hp["d"] == 16
    assert set(hp["tiempos"]) == {"busqueda_s"}
    assert params["entradas"] == ["meteo", "calendario"]
    assert len(params["meteo"]) == 5
    assert params["imputacion"]["metodo"] == "vecina"

    linealidad = pd.read_parquet(zona_dir / "hp_linealidad.parquet")
    assert {"ventana", "tramo", "combo", "corte", "zona", "variante", "k"} <= set(
        linealidad.columns
    )
    assert {"num_lin", "den_lin", "quieto", "n"} <= set(linealidad.columns)
    error = pd.read_parquet(zona_dir / "hp_error.parquet")
    assert {"sse_red", "sse_din", "serie"} <= set(error.columns)
    modos = pd.read_parquet(zona_dir / "hp_modos.parquet")
    assert set(modos["momento"]) >= {"inicio", "1", "4"}
    assert np.isfinite(modos["cond_P"]).all()
    assert "test" in set(modos["ventana"])

    predicciones = pd.read_parquet(zona_dir / "hp_predicciones.parquet")
    assert set(predicciones["variante"]) == {"aprendida", "ridge", "pre"}
    assert predicciones["combo"].nunique() == 6
    assert set(predicciones["corte"].dropna()) == {1.0, 2.0, 3.0, 4.0}
    assert set(config.ALL_SERIES) <= set(predicciones.columns)

    curvas = json.loads((zona_dir / "hp_curvas.json").read_text(encoding="utf-8"))
    assert len(curvas["curvas"]) == 6 * 3

    # Las metricas de cada serie salen de las predicciones del ensamble.
    elegida = configs["elegida"]
    combo = koopman_hp.combo_id(
        {
            "w_lin_factor": elegida["w_lin_factor"],
            "param_r": elegida["param_r"],
        }
    )
    ensamble = predicciones[
        (predicciones["semilla"] == -1)
        & (predicciones["combo"] == combo)
        & (predicciones["corte"] == elegida["corte"])
        & (predicciones["variante"] == "aprendida")
    ]
    assert not ensamble.empty
    for slug in config.ALL_SERIES:
        serie = pd.read_parquet(base / slug / runner.PREDICTIONS_FILE)
        unido = serie[["ventana", "tramo", "timestamp", "y_pred"]].merge(
            ensamble[["ventana", "tramo", "timestamp", slug]],
            on=["ventana", "tramo", "timestamp"],
            how="left",
        )
        assert np.allclose(unido["y_pred"], unido[slug], equal_nan=True)


def test_zona_koopman_hp_reajuste(khp_out):
    _busqueda, out, _campaign_path = khp_out
    base = out / "training" / CAMPANA

    _khp_archivos(base)
    zona_dir = base / config.ZONA
    params = json.loads((zona_dir / runner.PARAMS_FILE).read_text(encoding="utf-8"))
    assert params["koopman_hp"]["fase"] == "reajuste"
    assert set(params["koopman_hp"]["tiempos"]) == {"reajuste_s"}
    configs = json.loads((zona_dir / "configs.json").read_text(encoding="utf-8"))
    assert configs["elegida"] == KHP_ELEGIDA
    assert len(configs["configs"]) == 1 and configs["configs"][0]["elegida"] is True

    redes = sorted((zona_dir / "redes").glob("*.pt"))
    assert len(redes) == 18
    assert {path.name for path in redes} == {
        koopman_hp.nombre_red(ventana, semilla, corte)
        for ventana in ("2023-01", "2023-02")
        for semilla in (0, 1, 2)
        for corte in (2,)
    } | {
        koopman_hp.nombre_red("test", semilla, corte)
        for semilla in (0, 1, 2)
        for corte in (1, 2, 3, 4)
    }

    predicciones = pd.read_parquet(zona_dir / "hp_predicciones.parquet")
    assert set(predicciones["ventana"]) == {"test"}
    assert set(predicciones["corte"]) == {1.0, 2.0, 3.0, 4.0}
    assert set(predicciones["variante"]) == {"aprendida", "ridge"}


def test_zona_koopman_hp_busqueda_l_lin_centrada_y_redes(khp_validated):
    monkeypatch = _khp_monkeypatch()
    try:
        campaign = _campaign(khp_validated, "koopman_hp", KHP_CONFIG)
        out = khp_validated / "out-khp-lin"
        redes = {"ventanas": ["2023-01", "test"], "semillas": [0]}
        zona.run(
            {
                "campana": CAMPANA,
                "modelo": "koopman_hp",
                "params": {
                    **KHP_CONFIG,
                    "fase": "busqueda",
                    "semillas": 1,
                    "factores_w_lin": [1],
                    "params_r": ["sigmoide"],
                    "l_lin": "centrada",
                    "redes_busqueda": redes,
                },
                "series": config.ZONA,
                "image_tag": "test",
            },
            str(khp_validated / "data"),
            str(out),
            campaign,
        )
    finally:
        monkeypatch.undo()

    base = out / "training" / CAMPANA
    _khp_archivos(base)
    zona_dir = base / config.ZONA
    configs = json.loads((zona_dir / "configs.json").read_text(encoding="utf-8"))
    assert len(configs["configs"]) == 4
    params = json.loads((zona_dir / runner.PARAMS_FILE).read_text(encoding="utf-8"))
    assert params["koopman_hp"]["l_lin"] == "centrada"
    assert params["koopman_hp"]["redes_busqueda"] == redes
    archivos_red = sorted((zona_dir / "redes").glob("*.pt"))
    assert {path.name for path in archivos_red} == {
        koopman_hp.nombre_red_busqueda("2023-01", "x1_sigmoide", 0, corte)
        for corte in (1, 2, 3, 4)
    } | {
        koopman_hp.nombre_red_busqueda("test", "x1_sigmoide", 0, corte)
        for corte in (1, 2, 3, 4)
    }
    assert not (zona_dir / "hp_corte.parquet").exists()
    verificacion = json.loads(
        (zona_dir / "verificacion.json").read_text(encoding="utf-8")
    )
    assert verificacion == {"faltan": [], "vacios": []}


def test_zona_ridge_epoca_hp_corte_y_redes(khp_validated):
    monkeypatch = _khp_monkeypatch()
    try:
        campaign = _campaign(khp_validated, "koopman_hp", KHP_CONFIG)
        out = khp_validated / "out-khp-ridge"
        redes = {"ventanas": ["2023-01", "test"], "semillas": [0]}
        zona.run(
            {
                "campana": CAMPANA,
                "modelo": "koopman_hp",
                "params": {
                    **KHP_CONFIG,
                    "fase": "busqueda",
                    "semillas": 1,
                    "factores_w_lin": [1],
                    "params_r": ["sigmoide"],
                    "dinamica": "ridge_epoca",
                    "capas": [16, 16],
                    "cortes": [1, 2],
                    "redes_busqueda": redes,
                },
                "series": config.ZONA,
                "image_tag": "test",
            },
            str(khp_validated / "data"),
            str(out),
            campaign,
        )
    finally:
        monkeypatch.undo()

    base = out / "training" / CAMPANA
    _khp_archivos(base)
    zona_dir = base / config.ZONA
    assert (zona_dir / "hp_corte.parquet").is_file()
    hp_corte = pd.read_parquet(zona_dir / "hp_corte.parquet")
    assert len(hp_corte) == 6
    assert set(hp_corte["tramo"]) == {"valid", "test"}
    assert set(hp_corte["corte"]) == {1, 2}
    assert np.isfinite(hp_corte["rmse_train"]).all()
    assert np.isfinite(hp_corte["rmse_eval"]).all()
    configs = json.loads((zona_dir / "configs.json").read_text(encoding="utf-8"))
    assert len(configs["configs"]) == 2
    params = json.loads((zona_dir / runner.PARAMS_FILE).read_text(encoding="utf-8"))
    hp = params["koopman_hp"]
    assert hp["cortes"] == [1, 2]
    assert hp["dinamica"] == "ridge_epoca"
    assert hp["capas"] == [16, 16]
    assert hp["dropout"] == 0.0 and hp["weight_decay"] == 0.0
    archivos_red = sorted((zona_dir / "redes").glob("*.pt"))
    assert len(archivos_red) == 4
    assert {path.name for path in archivos_red} == {
        koopman_hp.nombre_red_busqueda(ventana, "x1_sigmoide", 0, corte)
        for ventana in ("2023-01", "test")
        for corte in (1, 2)
    }
    verificacion = json.loads(
        (zona_dir / "verificacion.json").read_text(encoding="utf-8")
    )
    assert verificacion == {"faltan": [], "vacios": []}


def test_khp_import_run_acepta_y_listar_incluye(khp_out):
    """`import_run` lee la salida y Modelos lista la campana."""
    import importlib.util

    from sinca.dashboard.calc import campaigns
    from sinca.train import aggregate

    _busqueda, out, campaign = khp_out
    dest = out / "training" / CAMPANA
    (dest / "resumen.json").write_text(
        json.dumps(
            {
                "estado": "COMPLETA",
                "corridas": [{"run": config.ZONA, "estado": "SUCCEEDED"}],
            }
        ),
        encoding="utf-8",
    )
    doc = json.loads(Path(campaign).read_text(encoding="utf-8"))

    spec = importlib.util.spec_from_file_location(
        "import_run_khp", ROOT / "scripts" / "import_run.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    runs, fallos = script.load_runs(CAMPANA, dest, doc)
    assert not fallos
    assert set(runs) == set(config.ALL_SERIES)
    script.save_metricas(dest, aggregate.build(CAMPANA, runs).tabla)

    nombres = {item.nombre for item in campaigns.listar(str(out)).campanas}
    assert CAMPANA in nombres


def test_zona_koopman_hp_calibracion_final_salidas(khp_validated):
    monkeypatch = _khp_monkeypatch()
    try:
        campaign = _campaign(khp_validated, "koopman_hp", KHP_CONFIG)
        out = khp_validated / "out-khp-cal"
        redes = {"ventanas": ["2023-01", "test"], "semillas": [0]}
        params = {
            **KHP_CONFIG,
            "fase": "busqueda",
            "semillas": 1,
            "factores_w_lin": [1],
            "params_r": ["sigmoide"],
            "cortes": [2],
            "redes_busqueda": redes,
            "calibracion": {"modo": "final", "alpha": 0.02, "control": False},
        }
        zona.run(
            {
                "campana": CAMPANA,
                "modelo": "koopman_hp",
                "params": params,
                "series": config.ZONA,
                "image_tag": "test",
            },
            str(khp_validated / "data"),
            str(out),
            campaign,
        )
    finally:
        monkeypatch.undo()

    base = out / "training" / CAMPANA
    _khp_archivos(base)
    zona_dir = base / config.ZONA
    cal = json.loads((zona_dir / "calibracion.json").read_text(encoding="utf-8"))
    assert cal["modo"] == "final"
    assert cal["alpha"] == pytest.approx(0.02)
    assert cal["control"] is False
    assert set(cal["bloques"]) == {"2023-01", "2023-02", "test"}
    for registro in cal["bloques"].values():
        assert registro["pares_train"] > 0
        assert registro["pares_perdidos_pct"] >= 0.0
        assert set(registro["filas_calibracion"]) == set(config.ALL_SERIES)
        assert set(registro["dias_episodio"]) == set(config.ALL_SERIES)
    filas = cal["filas"]
    assert len(filas) == 3 * 1 * 1 * 1 * 6
    assert {
        (f["ventana"], f["semilla"], f["combo"], f["corte"], f["serie"])
        for f in filas
    } == {
        (ventana, 0, "x1_sigmoide", 2, slug)
        for ventana in ("2023-01", "2023-02", "test")
        for slug in config.ALL_SERIES
    }
    for fila in filas:
        assert np.isfinite(fila["a"]) and np.isfinite(fila["b"])
        assert fila["n"] > 0

    bloques_pred = pd.read_parquet(zona_dir / "bloques_predicciones.parquet")
    assert list(bloques_pred.columns) == [
        "ventana",
        "semilla",
        "serie",
        "timestamp",
        "y_true",
        "y_pred",
    ]
    assert set(bloques_pred["ventana"]) == {"2023-01", "2023-02", "test"}
    assert set(bloques_pred["semilla"]) == {0}
    assert set(bloques_pred["serie"]) == set(config.ALL_SERIES)
    conteos = bloques_pred.groupby(["ventana", "serie"]).size().to_dict()
    for fila in filas:
        assert conteos[(fila["ventana"], fila["serie"])] == fila["n"]

    configs = json.loads((zona_dir / "configs.json").read_text(encoding="utf-8"))
    assert len(configs["configs"]) == 1
    assert set(configs["elegida"]) == {"w_lin_factor", "param_r", "corte"}

    archivos_red = sorted((zona_dir / "redes").glob("*.pt"))
    assert len(archivos_red) == 2
    for path in archivos_red:
        cargada = koopman_hp.cargar_red(path.read_bytes())
        assert "a" in cargada["meta"] and "b" in cargada["meta"]
        assert len(cargada["meta"]["a"]) == 6
        assert len(cargada["meta"]["b"]) == 6
        assert all(np.isfinite(cargada["meta"]["a"]))
        assert all(np.isfinite(cargada["meta"]["b"]))

    pred = pd.read_parquet(zona_dir / "hp_predicciones.parquet")
    assert "sin_calibrar" in set(pred["variante"])
    assert {"aprendida", "ridge", "pre", "sin_calibrar"} == set(pred["variante"])


def test_zona_koopman_hp_sin_calibracion_sin_calibracion_json(khp_out):
    busqueda, reajuste, _campaign_path = khp_out
    for out in (busqueda, reajuste):
        zona_dir = out / "training" / CAMPANA / config.ZONA
        assert not (zona_dir / "calibracion.json").exists()
        assert not (zona_dir / "bloques_predicciones.parquet").exists()


def test_zona_koopman_hp_calibracion_epoca_y_control(khp_validated):
    for control in (False, True):
        monkeypatch = _khp_monkeypatch()
        # Test dentro de la temporada GEC (junio) para que la calibracion aplique.
        monkeypatch.setattr(partition, "TEST_INI", "2025-06-01 00:00")
        monkeypatch.setattr(partition, "TEST_FIN", "2025-06-20 23:00")
        monkeypatch.setattr(partition, "TEST_TRAIN_INI", "2024-01-01 00:00")
        monkeypatch.setattr(partition, "REF_INI", "2025-06-05 00:00")
        monkeypatch.setattr(partition, "REF_FIN", "2025-06-10 23:00")
        monkeypatch.setattr(
            koopman_hp,
            "_calibrar_epoca",
            lambda *a, **k: {
                "a": [-1.0] * 6,
                "b": [1.5] * 6,
                "c": [0.2] * 6,
                "n": [10] * 6,
            },
        )
        try:
            campaign = _campaign(khp_validated, "koopman_hp", KHP_CONFIG)
            out = khp_validated / f"out-khp-calep-{int(control)}"
            redes = {"ventanas": ["2023-01", "test"], "semillas": [0]}
            params = {
                **KHP_CONFIG,
                "fase": "busqueda",
                "semillas": 1,
                "factores_w_lin": [1],
                "params_r": ["sigmoide"],
                "cortes": [1, 2],
                "redes_busqueda": redes,
                "calibracion": {
                    "modo": "epoca",
                    "alpha": 0.02,
                    "control": control,
                },
            }
            zona.run(
                {
                    "campana": CAMPANA,
                    "modelo": "koopman_hp",
                    "params": params,
                    "series": config.ZONA,
                    "image_tag": "test",
                },
                str(khp_validated / "data"),
                str(out),
                campaign,
            )
        finally:
            monkeypatch.undo()

        base = out / "training" / CAMPANA
        _khp_archivos(base)
        zona_dir = base / config.ZONA
        assert not (zona_dir / "bloques_predicciones.parquet").exists()
        cal = json.loads(
            (zona_dir / "calibracion.json").read_text(encoding="utf-8")
        )
        assert cal["modo"] == "epoca"
        assert cal["control"] is control
        assert set(cal["bloques"]) == {"2023-01", "2023-02", "test"}
        filas = cal["filas"]
        assert len(filas) == 3 * 1 * 1 * 2 * 6
        assert {
            (f["ventana"], f["semilla"], f["combo"], f["corte"], f["serie"])
            for f in filas
        } == {
            (ventana, 0, "x1_sigmoide", corte, slug)
            for ventana in ("2023-01", "2023-02", "test")
            for corte in (1, 2)
            for slug in config.ALL_SERIES
        }
        for fila in filas:
            assert {"a", "b", "c", "epoca", "n"} <= set(fila)
            assert fila["epoca"] == fila["corte"]
            assert fila["n"] == 10
            # Epocas 1 y 2 quedan en identidad (3 epocas de identidad, design 7).
            assert fila["a"] == 0.0
            assert fila["b"] == 1.0
            assert fila["c"] == 0.0

        configs = json.loads(
            (zona_dir / "configs.json").read_text(encoding="utf-8")
        )
        assert len(configs["configs"]) == 2
        for fila_cfg in configs["configs"]:
            assert {"a", "b", "c", "n", "epoca"} <= set(fila_cfg)
            assert fila_cfg["epoca"] == fila_cfg["corte"]
            assert all(
                np.all(np.isfinite(fila_cfg[k])) for k in ("a", "b", "c")
            )
            assert fila_cfg["a"] == [0.0] * 6
            assert fila_cfg["b"] == [1.0] * 6
            assert fila_cfg["c"] == [0.0] * 6

        archivos_red = sorted((zona_dir / "redes").glob("*.pt"))
        assert len(archivos_red) == 4
        for path in archivos_red:
            meta = koopman_hp.cargar_red(path.read_bytes())["meta"]
            assert {"a", "b", "c", "epoca"} <= set(meta)
            assert meta["epoca"] in (1, 2)
            assert meta["a"] == [0.0] * 6
            assert meta["b"] == [1.0] * 6
            assert meta["c"] == [0.0] * 6

        pred = pd.read_parquet(zona_dir / "hp_predicciones.parquet")
        assert "sin_calibrar" in set(pred["variante"])
        assert {"aprendida", "ridge", "pre", "sin_calibrar"} == set(
            pred["variante"]
        )
        claves = ["ventana", "semilla", "combo", "corte", "timestamp"]
        aprendida = pred[pred["variante"] == "aprendida"].set_index(claves)
        sin_cal = pred[pred["variante"] == "sin_calibrar"].set_index(claves)
        sin_cal = sin_cal.loc[aprendida.index]
        cols = list(config.ALL_SERIES)
        assert np.allclose(
            aprendida[cols].to_numpy(),
            sin_cal[cols].to_numpy(),
            equal_nan=True,
        )

        curvas = json.loads(
            (zona_dir / "hp_curvas.json").read_text(encoding="utf-8")
        )
        assert any(
            {"cal", "a", "b", "c"} <= set(fila)
            for c in curvas["curvas"]
            for fila in c["historial"]
        )


KHP_FIJA_CONFIG = {
    "entradas": ["meteo", "calendario"],
    "h": 6,
    "m": 2,
    "d": 16,
    "decoder": "lineal",
    "aumentado": False,
    "w_lin_base": 1.0,
    "seed": 0,
    "fase": "fija",
    "dinamica": "modal",
    "cortes": [1, 2],
    "factores_w_lin": [1, 5],
    "params_r": ["sigmoide"],
    "semillas_busqueda": [0, 1],
    "redes": "final",
    "calibracion": {"modo": "apartar"},
}


@pytest.fixture(scope="module")
def khp_fija_out(khp_validated):
    """`zona.run` sintetico con `fase = 'fija'`, 2 combos, 2 semillas y cortes (1, 2)."""
    monkeypatch = _khp_monkeypatch()
    original_choose = dmdc.choose_elegida
    original_reemplazo = aedmd.REEMPLAZO_BUSQUEDA
    original_calentar = koopman_hp.calentar_hp

    def prohibido(*args, **kwargs):
        raise AssertionError("choose_elegida no aplica con fase 'fija'")

    conteo = {"pre": 0}

    def contar(*args, **kwargs):
        conteo["pre"] += 1
        return original_calentar(*args, **kwargs)

    dmdc.choose_elegida = prohibido
    aedmd.REEMPLAZO_BUSQUEDA = {"2023-01": "2023-02"}
    koopman_hp.calentar_hp = contar
    try:
        koopman_hp.limpiar_cache_pre()
        koopman_hp.limpiar_cache_v()
        campaign = _campaign(khp_validated, "koopman_hp", KHP_FIJA_CONFIG)
        out = khp_validated / "out-khp-fija"
        zona.run(
            {
                "campana": CAMPANA,
                "modelo": "koopman_hp",
                "params": dict(KHP_FIJA_CONFIG),
                "series": config.ZONA,
                "image_tag": "test",
            },
            str(khp_validated / "data"),
            str(out),
            campaign,
        )
        base = out / "training" / CAMPANA
        (base / "campaign.json").write_text(
            Path(campaign).read_text(encoding="utf-8"), encoding="utf-8"
        )
    finally:
        dmdc.choose_elegida = original_choose
        aedmd.REEMPLAZO_BUSQUEDA = original_reemplazo
        koopman_hp.calentar_hp = original_calentar
    try:
        yield out, conteo
    finally:
        monkeypatch.undo()


def test_zona_koopman_hp_fija(khp_fija_out):
    out, conteo = khp_fija_out
    base = out / "training" / CAMPANA
    zona_dir = base / config.ZONA

    configs = json.loads((zona_dir / "configs.json").read_text(encoding="utf-8"))
    assert configs["sin_eleccion"] is True
    assert configs["elegida"] == {
        "w_lin_factor": 1,
        "param_r": "sigmoide",
        "corte": 2,
    }
    assert len(configs["configs"]) == 2 * 2
    assert all(row["elegida"] is False for row in configs["configs"])
    assert not (zona_dir / "calibracion.json").exists()
    assert not (zona_dir / "w_lin_base.json").exists()
    verificacion = json.loads(
        (zona_dir / "verificacion.json").read_text(encoding="utf-8")
    )
    assert verificacion == {"faltan": [], "vacios": []}
    assert len(list((zona_dir / "redes").glob("*.pt"))) == 3 * 2 * 2

    for slug in config.ALL_SERIES:
        folder = base / slug
        for nombre in (
            runner.PREDICTIONS_FILE,
            runner.METRICS_FILE,
            runner.PARAMS_FILE,
        ):
            assert (folder / nombre).is_file(), (slug, nombre)
        assert not (folder / "predictions_ridge.parquet").exists()
        assert not (folder / "predictions_pre.parquet").exists()
        assert (folder / "predictions_x5.parquet").is_file()
        serie = pd.read_parquet(folder / runner.PREDICTIONS_FILE)
        assert set(serie["ventana"]) == {"2023-01", "2023-02", "test"}

    pred = pd.read_parquet(zona_dir / "hp_predicciones.parquet")
    assert set(pred["variante"]) == {"aprendida"}
    assert set(pred["tramo"]) == {"valid", "test", "bloques"}
    assert set(pred["ventana"]) == {"2023-01", "2023-02", "test"}
    assert set(pred["corte"].dropna()) == {1.0, 2.0}
    assert set(pred["semilla"]) == {-1, 0, 1}
    assert set(pred["combo"].dropna()) == {"x1_sigmoide", "x5_sigmoide"}

    slug = config.ALL_SERIES[0]
    serie = pd.read_parquet(base / slug / runner.PREDICTIONS_FILE)
    ens = pred[
        (pred["variante"] == "aprendida")
        & (pred["semilla"] == -1)
        & (pred["combo"] == "x1_sigmoide")
        & (pred["corte"] == 2)
    ]
    unido = serie[["ventana", "tramo", "timestamp", "y_pred"]].merge(
        ens[["ventana", "tramo", "timestamp", slug]],
        on=["ventana", "tramo", "timestamp"],
        how="left",
    )
    assert np.allclose(unido["y_pred"], unido[slug], equal_nan=True)

    # Precalentado compartido por (ventana, semilla): 3 ventanas x 2 semillas.
    assert conteo["pre"] == 3 * 2
    params = json.loads(
        (zona_dir / runner.PARAMS_FILE).read_text(encoding="utf-8")
    )
    assert params["koopman_hp"]["fase"] == "fija"
    assert params["koopman_hp"]["semillas_busqueda"] == [0, 1]


def test_zona_koopman_hp_fija_hp_reconstruccion(khp_fija_out):
    """Relanzamiento (design 7): `hp_reconstruccion` por combo, corte y ensamble."""
    out, _conteo = khp_fija_out
    zona_dir = out / "training" / CAMPANA / config.ZONA
    rec = pd.read_parquet(zona_dir / "hp_reconstruccion.parquet")
    assert list(rec.columns) == [
        "variante",
        "corte",
        "combo",
        "semilla",
        "tramo",
        "ventana",
        "timestamp",
        *config.ALL_SERIES,
    ]
    assert set(rec["variante"]) == {"aprendida"}
    assert set(rec["tramo"]) == {"valid", "test"}
    assert set(rec["corte"]) == {1, 2}
    assert set(rec["combo"]) == {"x1_sigmoide", "x5_sigmoide"}
    assert set(rec["semilla"]) == {-1, 0, 1}
    assert set(zip(rec["ventana"], rec["tramo"])) == {
        ("2023-01", "valid"),
        ("2023-02", "valid"),
        ("test", "test"),
    }
    claves = ["ventana", "tramo", "combo", "corte", "timestamp"]
    cols = list(config.ALL_SERIES)
    base = rec[rec["semilla"] != -1]
    ens = rec[rec["semilla"] == -1]
    assert (base.groupby(claves)["semilla"].count() == 2).all()
    media = base.groupby(claves, as_index=False)[cols].mean()
    unido = ens.merge(media, on=claves, suffixes=("_ens", "_med"))
    assert len(unido) == len(ens)
    for col in cols:
        assert np.allclose(unido[f"{col}_ens"], unido[f"{col}_med"], equal_nan=True)


def test_zona_koopman_hp_fija_bloques_modos_y_linealidad(khp_fija_out):
    """Relanzamiento (design 1 y 7): `bloques.json` y tablas en cada corte."""
    out, _conteo = khp_fija_out
    zona_dir = out / "training" / CAMPANA / config.ZONA
    bloques = json.loads((zona_dir / "bloques.json").read_text(encoding="utf-8"))
    assert bloques["h"] == 6
    assert set(bloques["ventanas"]) == {"2023-01", "2023-02", "test"}
    for registro in bloques["ventanas"].values():
        assert {
            "bloques",
            "pares_train",
            "pares_perdidos",
            "pares_perdidos_pct",
            "filas_calibracion",
            "dias_episodio",
        } <= set(registro)
        assert set(registro["filas_calibracion"]) == set(config.ALL_SERIES)
        assert set(registro["dias_episodio"]) == set(config.ALL_SERIES)
        assert isinstance(registro["bloques"], list)

    modos = pd.read_parquet(zona_dir / "hp_modos.parquet")
    assert {
        "ventana",
        "semilla",
        "combo",
        "corte",
        "momento",
        "modo",
        "r",
        "theta",
        "cond_P",
    } <= set(modos.columns)
    cortes = modos[modos["momento"] != "inicio"]
    assert set(cortes["corte"]) == {1, 2}
    assert set(cortes["ventana"]) == {"2023-01", "2023-02", "test"}
    assert set(cortes["combo"]) == {"x1_sigmoide", "x5_sigmoide"}
    assert set(cortes["semilla"]) == {0, 1}

    linealidad = pd.read_parquet(zona_dir / "hp_linealidad.parquet")
    assert {
        "ventana",
        "tramo",
        "semilla",
        "combo",
        "corte",
        "zona",
        "variante",
        "k",
        "num_lin",
        "den_lin",
        "quieto",
        "n",
    } <= set(linealidad.columns)
    assert set(linealidad["corte"]) == {1, 2}
    assert set(linealidad["ventana"]) == {"2023-01", "2023-02", "test"}
    assert set(linealidad["combo"]) == {"x1_sigmoide", "x5_sigmoide"}
    assert set(linealidad["tramo"]) == {"valid", "test"}


def test_hp_predicciones_fija_semillas_y_ensamble(khp_validated):
    """Spec 'Semillas y ensamble': 3 semillas y 2 cortes; ensamble = media."""
    monkeypatch = _khp_monkeypatch()
    try:
        monkeypatch.setattr(partition, "N_WINDOWS", 1)
        params = {
            **KHP_FIJA_CONFIG,
            "factores_w_lin": [1],
            "semillas_busqueda": [0, 1, 2],
        }
        campaign = _campaign(khp_validated, "koopman_hp", params)
        out = khp_validated / "out-khp-fija-pred"
        zona.run(
            {
                "campana": CAMPANA,
                "modelo": "koopman_hp",
                "params": params,
                "series": config.ZONA,
                "image_tag": "test",
            },
            str(khp_validated / "data"),
            str(out),
            campaign,
        )
    finally:
        monkeypatch.undo()

    base = out / "training" / CAMPANA
    assert not (base / config.ALL_SERIES[0] / "predictions_x5.parquet").exists()
    pred = pd.read_parquet(base / config.ZONA / "hp_predicciones.parquet")
    assert set(pred["variante"]) == {"aprendida"}
    assert set(pred["combo"]) == {"x1_sigmoide"}
    assert set(pred["semilla"]) == {-1, 0, 1, 2}
    assert set(pred["corte"]) == {1, 2}
    assert set(zip(pred["ventana"], pred["tramo"])) == {
        ("2023-01", "valid"),
        ("2023-01", "bloques"),
        ("test", "test"),
        ("test", "bloques"),
    }
    claves = ["ventana", "tramo", "corte", "timestamp"]
    cols = list(config.ALL_SERIES)
    base = pred[pred["semilla"] != -1]
    ens = pred[pred["semilla"] == -1]
    assert (base.groupby(claves)["semilla"].count() == 3).all()
    media = base.groupby(claves, as_index=False)[cols].mean()
    unido = ens.merge(media, on=claves, suffixes=("_ens", "_med"))
    assert len(unido) == len(ens)
    for col in cols:
        assert np.allclose(unido[f"{col}_ens"], unido[f"{col}_med"], equal_nan=True)


def test_zona_koopman_hp_fija_x5_compare(khp_fija_out):
    """`<campaña>@x5` carga con `compare` y calcula sus metricas al vuelo."""
    from sinca.train import aggregate, compare

    out, _conteo = khp_fija_out
    data_dir = out / "training"
    base = data_dir / CAMPANA
    slug = config.ALL_SERIES[0]
    x5_file = base / slug / "predictions_x5.parquet"
    assert x5_file.is_file()
    for otro in config.ALL_SERIES:
        assert (base / otro / "predictions_x5.parquet").is_file()

    pred = pd.read_parquet(base / config.ZONA / "hp_predicciones.parquet")
    ens5 = pred[
        (pred["variante"] == "aprendida")
        & (pred["semilla"] == -1)
        & (pred["combo"] == "x5_sigmoide")
        & (pred["corte"] == 2)
    ]
    serie = pd.read_parquet(x5_file)
    unido = serie[["ventana", "tramo", "timestamp", "y_pred"]].merge(
        ens5[["ventana", "tramo", "timestamp", slug]],
        on=["ventana", "tramo", "timestamp"],
        how="left",
    )
    assert np.allclose(unido["y_pred"], unido[slug], equal_nan=True)

    alt = compare.load_campaign(
        data_dir, CAMPANA, alterna="x5", nombre=f"{CAMPANA}@x5"
    )
    assert alt.alterna is True and alt.metricas is None
    assert set(alt.predictions["serie"]) == set(config.ALL_SERIES)

    runs = {}
    for nombre in config.ALL_SERIES:
        params_doc = json.loads(
            (base / nombre / runner.PARAMS_FILE).read_text(encoding="utf-8")
        )
        metrics_doc = json.loads(
            (base / nombre / runner.METRICS_FILE).read_text(encoding="utf-8")
        )
        runs[nombre] = aggregate.RunData(
            metricas=metrics_doc,
            pollutant=params_doc.get("pollutant"),
            predictions=pd.read_parquet(base / nombre / runner.PREDICTIONS_FILE),
        )
    aggregate.build(CAMPANA, runs).tabla.to_parquet(
        base / "metricas.parquet", index=False
    )
    comparison = compare.build(
        [CAMPANA, f"{CAMPANA}@x5"], data_dir=data_dir, nombre="x5"
    )
    assert comparison.campanas == (CAMPANA, f"{CAMPANA}@x5")
    assert (comparison.tabla["campana"] == f"{CAMPANA}@x5").any()
    assert comparison.comunes > 0


W_LIN_BASE_WINDOWS = ("2023-07", "2024-01", "2024-10", "2025-04")


def test_zona_koopman_hp_fija_mide_w_lin_base(khp_validated):
    """Relanzamiento (design 8): `w_lin_base` medido y su archivo."""
    monkeypatch = _khp_monkeypatch()
    original_calentar = koopman_hp.calentar_hp
    original_fit = koopman_hp.fit_hp
    conteo = {"pre": 0}
    w_lin = []

    def ventanas():
        return list(W_LIN_BASE_WINDOWS)

    def calentar(*args, **kwargs):
        conteo["pre"] += 1
        return original_calentar(*args, **kwargs)

    def fit(*args, **kwargs):
        w_lin.append(float(kwargs.get("w_lin", 1.0)))
        return original_fit(*args, **kwargs)

    monkeypatch.setattr(partition, "windows", ventanas)
    monkeypatch.setattr(koopman_hp, "calentar_hp", calentar)
    monkeypatch.setattr(koopman_hp, "fit_hp", fit)
    koopman_hp.limpiar_cache_pre()
    koopman_hp.limpiar_cache_v()
    params = {
        **KHP_FIJA_CONFIG,
        "entradas": ["meteo"],
        "d": 8,
        "capas": [16, 16],
        "cortes": [1],
        "semillas_busqueda": [0],
    }
    params.pop("w_lin_base")
    try:
        campaign = _campaign(khp_validated, "koopman_hp", params)
        out = khp_validated / "out-khp-fija-wlin"
        zona.run(
            {
                "campana": CAMPANA,
                "modelo": "koopman_hp",
                "params": params,
                "series": config.ZONA,
                "image_tag": "test",
            },
            str(khp_validated / "data"),
            str(out),
            campaign,
        )
    finally:
        monkeypatch.undo()

    base = out / "training" / CAMPANA
    zona_dir = base / config.ZONA
    doc = json.loads((zona_dir / "w_lin_base.json").read_text(encoding="utf-8"))
    assert doc["mediana_de"] == list(W_LIN_BASE_WINDOWS)
    assert set(doc["por_ventana"]) == set(W_LIN_BASE_WINDOWS)
    assert doc["semilla"] == 0
    assert doc["valor"] == pytest.approx(
        float(np.median([doc["por_ventana"][n] for n in W_LIN_BASE_WINDOWS]))
    )
    assert doc["valor"] > 0
    params_doc = json.loads(
        (zona_dir / runner.PARAMS_FILE).read_text(encoding="utf-8")
    )
    assert params_doc["koopman_hp"]["w_lin_base"] == pytest.approx(doc["valor"])
    verificacion = json.loads(
        (zona_dir / "verificacion.json").read_text(encoding="utf-8")
    )
    assert verificacion == {"faltan": [], "vacios": []}
    # 4 precalentados de la medicion + el del test; los 4 quedan en cache.
    assert conteo["pre"] == 5
    assert len(w_lin) == 10
    assert sorted(w_lin) == pytest.approx(
        sorted([doc["valor"]] * 5 + [5.0 * doc["valor"]] * 5)
    )


def test_zona_ae_dmd_gec_calibracion_final_guarda_bloques(validated):
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(aedmd, "CONFIGS_GEC", GEC_CONFIGS)
    monkeypatch.setattr(aedmd, "RIDGES_GEC", (1e-4,))
    monkeypatch.setattr(partition, "N_WINDOWS", 8)
    out = validated / "out-gec-cal"
    params = {
        **GEC_PARAMS,
        "calibracion": {"modo": "final", "alpha": 0.02, "control": False},
    }
    try:
        code = runner.main(
            [
                "--data", str(validated / "data"),
                "--out", str(out),
                "--campaign", _campaign(validated, "ae_dmd", params),
                "--run", config.ZONA,
            ]
        )
    finally:
        monkeypatch.undo()
    assert code == 0
    zona_dir = out / "training" / CAMPANA / config.ZONA
    cal = json.loads((zona_dir / "calibracion.json").read_text(encoding="utf-8"))
    bloques_pred = pd.read_parquet(zona_dir / "bloques_predicciones.parquet")
    assert list(bloques_pred.columns) == [
        "ventana",
        "semilla",
        "serie",
        "timestamp",
        "y_true",
        "y_pred",
    ]
    assert len(bloques_pred) > 0
    assert set(bloques_pred["serie"]) == set(config.ALL_SERIES)
    conteos = bloques_pred.groupby(["ventana", "serie"]).size().to_dict()
    for fila in cal["filas"]:
        assert conteos[(fila["ventana"], fila["serie"])] == fila["n"]


def test_zona_ae_dmd_gec_calibracion_epoca_y_control(validated):
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(aedmd, "CONFIGS_GEC", GEC_CONFIGS)
    monkeypatch.setattr(aedmd, "RIDGES_GEC", (1e-4,))
    monkeypatch.setattr(partition, "N_WINDOWS", 8)
    try:
        for control in (False, True):
            out = validated / f"out-gec-calep-{int(control)}"
            params = {
                **GEC_PARAMS,
                "config_fija": {"d": 4, "ridge": 1e-4},
                "calibracion": {
                    "modo": "epoca",
                    "alpha": 0.02,
                    "control": control,
                },
            }
            code = runner.main(
                [
                    "--data",
                    str(validated / "data"),
                    "--out",
                    str(out),
                    "--campaign",
                    _campaign(validated, "ae_dmd", params),
                    "--run",
                    config.ZONA,
                ]
            )
            assert code == 0
            zona_dir = out / "training" / CAMPANA / config.ZONA
            cal = json.loads(
                (zona_dir / "calibracion.json").read_text(encoding="utf-8")
            )
            assert cal["modo"] == "epoca"
            assert cal["control"] is control
            assert cal["filas"]
            for fila in cal["filas"]:
                assert {"a", "b", "c", "epoca", "n"} <= set(fila)
                assert fila["n"] > 0
                assert fila["a"] <= 0
                assert fila["b"] >= 1
                assert fila["c"] >= 0
                if control:
                    assert fila["a"] == 0.0
                    assert fila["b"] == 1.0
                    assert fila["c"] == 0.0
            for slug in config.ALL_SERIES:
                assert (
                    out / "training" / CAMPANA / slug / runner.PREDICTIONS_FILE
                ).exists()
            assert not (zona_dir / "bloques_predicciones.parquet").exists()
            curvas = json.loads(
                (zona_dir / "curvas.json").read_text(encoding="utf-8")
            )
            assert any(
                "cal" in fila
                for c in curvas["busqueda"]
                for fila in c["curvas"]
            )
            zona_params = json.loads(
                (zona_dir / runner.PARAMS_FILE).read_text(encoding="utf-8")
            )
            assert zona_params["ae"]["d"] == 4
            assert zona_params["ae"]["ridge"] == pytest.approx(1e-4)
            configs = json.loads(
                (zona_dir / "configs.json").read_text(encoding="utf-8")
            )
            fila_cfg = configs["configs"][0]
            assert {"a", "b", "c", "n", "epoca"} <= set(fila_cfg)
            assert all(np.all(np.isfinite(fila_cfg[k])) for k in ("a", "b", "c"))
            assert fila_cfg["epoca"] >= 1
            if control:
                assert fila_cfg["a"] == [0.0] * 6
                assert fila_cfg["b"] == [1.0] * 6
                assert fila_cfg["c"] == [0.0] * 6
            else:
                assert all(v <= 0 for v in fila_cfg["a"])
                assert all(v >= 1 for v in fila_cfg["b"])
                assert all(v >= 0 for v in fila_cfg["c"])
    finally:
        monkeypatch.undo()
