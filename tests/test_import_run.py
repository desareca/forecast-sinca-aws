"""Tests de `scripts/import_run.py` con un Store local y MLflow en carpeta temporal."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from sinca.ingest.store import Store
from sinca.train.config import ALL_SERIES

ROOT = Path(__file__).resolve().parents[1]
TZ = "America/Santiago"
CAMPANA = "persistencia-20260101-0000"
FAILED = "pm10-plc2"


def _load_script():
    path = ROOT / "scripts" / "import_run.py"
    spec = importlib.util.spec_from_file_location("import_run", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _metric_rows(index: int) -> list[dict]:
    return [
        {"ventana": "2023-01", "tramo": "valid", "metrica": "rmse_pond", "valor": 10.0 + index, "n": 5},
        {"ventana": "2023-02", "tramo": "valid", "metrica": "rmse_pond", "valor": 12.0 + index, "n": 5},
        {"ventana": "test", "tramo": "test", "metrica": "rmse_pond", "valor": 30.0 + index, "n": 5},
        {"ventana": "test", "tramo": "ref", "metrica": "rmse_pond", "valor": 31.0 + index, "n": 5},
    ]


def _write_campaign(store: Store, series=ALL_SERIES, fallos=()):
    store.write_json(
        f"training/{CAMPANA}/campaign.json",
        {
            "campana": CAMPANA,
            "modelo": "persistencia",
            "params": {},
            "series": "todas" if list(series) == list(ALL_SERIES) else list(series),
            "image_tag": "abc123def456",
            "sha": "abc123def456",
        },
    )
    for index, serie in enumerate(series):
        pollutant = "pm25" if serie.startswith("pm25") else "pm10"
        store.write_json(
            f"training/{CAMPANA}/{serie}/params.json",
            {
                "campana": CAMPANA,
                "serie": serie,
                "estacion": "Nielol",
                "pollutant": pollutant,
                "modelo": "persistencia",
                "params": {},
                "image_tag": "abc123def456",
                "sha": "abc123def456",
                "particion": {"origen": "campana", "filas": 75},
            },
        )
        store.write_json(
            f"training/{CAMPANA}/{serie}/metrics.json",
            {"campana": CAMPANA, "serie": serie, "metricas": _metric_rows(index)},
        )
        stamp = pd.Timestamp("2026-02-10 23:00", tz=TZ)
        store.write_parquet(
            f"training/{CAMPANA}/{serie}/predictions.parquet",
            pd.DataFrame(
                {
                    "ventana": ["test"],
                    "tramo": ["test"],
                    "timestamp": [stamp],
                    "y_true": [200.0],
                    "y_pred": [200.0],
                }
            ),
        )
        store.put(f"training/{CAMPANA}/{serie}/model.tar.gz", b"modelo")

    store.put(f"training/{CAMPANA}/_sagemaker/job/output/model.tar.gz", b"modelo")
    store.write_json(
        f"training/{CAMPANA}/resumen.json",
        {
            "campana": CAMPANA,
            "corridas": [
                {
                    "run": serie,
                    "estado": "FAILED" if serie in fallos else "SUCCEEDED",
                    "job": f"sinca-{CAMPANA}-{serie}",
                    "error": "ValidationException" if serie in fallos else None,
                    "causa": "campo 'modelo': 'inexistente' no existe" if serie in fallos else None,
                }
                for serie in series
            ],
        },
    )


def _write_zona(
    store: Store,
    estado: str = "SUCCEEDED",
    error=None,
    causa=None,
    modelo: str = "dmd",
    params: dict | None = None,
    extra: dict | None = None,
):
    """Campaña multiserie: `campaign.json`, `zona/` y, si termino, 6 carpetas."""
    params = dict(params or {"pesos": False, "seed": 0, "n_boot": 0, "boot_seed": 0})
    store.write_json(
        f"training/{CAMPANA}/campaign.json",
        {
            "campana": CAMPANA,
            "modelo": modelo,
            "params": params,
            "series": "zona",
            "image_tag": "abc123def456",
            "sha": "abc123def456",
        },
    )
    store.write_json(
        f"training/{CAMPANA}/zona/params.json",
        {
            "campana": CAMPANA,
            "run": "zona",
            "modelo": modelo,
            "params": params,
            "elegida": {"h": 72, "r": 128, "control": "exacto"},
            "seed": 0,
            "boot_seed": 0,
            "n_boot": 0,
            **(extra or {}),
        },
    )
    store.write_json(
        f"training/{CAMPANA}/zona/configs.json",
        {"elegida": {"h": 72, "r": 128, "control": "exacto"}, "configs": []},
    )
    store.write_parquet(
        f"training/{CAMPANA}/zona/modos.parquet",
        pd.DataFrame({"ventana": ["2023-01"], "k": [0]}),
    )
    store.put(f"training/{CAMPANA}/zona/operadores.npz", b"npz")
    if estado == "SUCCEEDED":
        for index, serie in enumerate(ALL_SERIES):
            pollutant = "pm25" if serie.startswith("pm25") else "pm10"
            store.write_json(
                f"training/{CAMPANA}/{serie}/params.json",
                {
                    "campana": CAMPANA,
                    "serie": serie,
                    "estacion": "Nielol",
                    "pollutant": pollutant,
                    "modelo": modelo,
                    "params": params,
                    "image_tag": "abc123def456",
                    "sha": "abc123def456",
                },
            )
            store.write_json(
                f"training/{CAMPANA}/{serie}/metrics.json",
                {"campana": CAMPANA, "serie": serie, "metricas": _metric_rows(index)},
            )
            store.write_parquet(
                f"training/{CAMPANA}/{serie}/predictions.parquet",
                pd.DataFrame(
                    {
                        "ventana": ["test"],
                        "tramo": ["test"],
                        "timestamp": [pd.Timestamp("2026-02-10 23:00", tz=TZ)],
                        "y_true": [200.0],
                        "y_pred": [200.0],
                    }
                ),
            )
    store.write_json(
        f"training/{CAMPANA}/resumen.json",
        {
            "campana": CAMPANA,
            "estado": "COMPLETA" if estado == "SUCCEEDED" else "FALLIDA",
            "corridas": [
                {
                    "run": "zona",
                    "estado": estado,
                    "job": f"sinca-{CAMPANA}-zona",
                    "error": error,
                    "causa": causa,
                }
            ],
        },
    )


def _write_descartes(store: Store, campana=None, runs=()):
    fecha = "2026-11-28T12:00:00"
    store.write_json(
        f"training/{CAMPANA}/descartes.json",
        {
            "campana": {"motivo": "timeout", "fecha": fecha} if campana else None,
            "runs": {run: {"motivo": "timeout", "fecha": fecha} for run in runs},
        },
    )


def _client(tmp_path) -> MlflowClient:
    return MlflowClient(tracking_uri=(tmp_path / "mlruns").as_uri())


def _runs(client, campana=CAMPANA):
    experiment = client.get_experiment_by_name(campana)
    return client.search_runs([experiment.experiment_id])


def _runs_all(client, campana=CAMPANA):
    from mlflow.entities import ViewType

    experiment = client.get_experiment_by_name(campana)
    return client.search_runs([experiment.experiment_id], run_view_type=ViewType.ALL)


def _keys(runs) -> set[str]:
    return {run.data.tags["sinca.run_key"] for run in runs}


def test_import_completo_e_idempotente(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _write_campaign(store)
    dest = tmp_path / "local" / CAMPANA
    client = _client(tmp_path)

    first = script.import_campaign(CAMPANA, store=store, dest=dest, client=client)

    assert first["s3"] == "escrito"
    assert len(first["runs_creados"]) == 7
    assert (dest / script.METRICAS_FILE).is_file()
    assert not (dest / "_sagemaker").exists()
    assert not (dest / "pm25-plc2" / "model.tar.gz").exists()

    runs = _runs(client)
    assert len(runs) == 7
    tags = {run.data.tags["sinca.run_key"] for run in runs}
    assert tags == {f"{CAMPANA}/{serie}" for serie in ALL_SERIES} | {f"{CAMPANA}/_campana"}
    metricas = pd.read_parquet(dest / script.METRICAS_FILE)
    assert set(metricas["serie"]) >= {"pm25-plc2", "_campana", "icap_zona"}

    second = script.import_campaign(CAMPANA, store=store, dest=dest, client=client)

    assert second["runs_creados"] == []
    assert len(second["runs_omitidos"]) == 7
    assert second["s3"] == "sin_cambios"
    assert len(_runs(client)) == 7


def test_corrida_fallida_queda_como_run_failed(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    series = ["pm25-plc2", FAILED]
    _write_campaign(store, series=series, fallos={FAILED})
    client = _client(tmp_path)

    result = script.import_campaign(
        CAMPANA, store=store, dest=tmp_path / "local" / CAMPANA, client=client
    )

    assert len(result["runs_creados"]) == 3
    runs = {run.data.tags["sinca.run_key"]: run for run in _runs(client)}
    failed = runs[f"{CAMPANA}/{FAILED}"]
    assert failed.info.status == "FAILED"
    assert failed.data.tags["error"] == "ValidationException"
    assert "inexistente" in failed.data.tags["causa"]

    campana_run = runs[f"{CAMPANA}/_campana"]
    assert FAILED in campana_run.data.tags["incompleta"]
    assert not [run for run in runs if run.startswith(f"{CAMPANA}/icap_zona")]


def test_metricas_distintas_fallan_sin_forzar(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    table = pd.DataFrame(
        {
            "campana": [CAMPANA],
            "serie": ["pm25-plc2"],
            "ventana": ["test"],
            "tramo": ["test"],
            "metrica": ["rmse"],
            "valor": [1.0],
            "n": [5],
        }
    )
    store.write_parquet(f"training/{CAMPANA}/{script.METRICAS_FILE}", table)
    other = table.assign(valor=[2.0])

    with pytest.raises(script.ImportRunError, match="forzar"):
        script.upload_metricas(store, CAMPANA, other)

    assert script.upload_metricas(store, CAMPANA, table) == "sin_cambios"
    assert script.upload_metricas(store, CAMPANA, other, forzar=True) == "sobrescrito"
    stored = store.read_parquet(f"training/{CAMPANA}/{script.METRICAS_FILE}")
    assert stored["valor"].iloc[0] == 2.0


def test_resumen_escapado_por_step_functions(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _write_campaign(store, series=["pm25-plc2", FAILED], fallos={FAILED})
    doc = store.read_json(f"training/{CAMPANA}/resumen.json")
    store.put(f"training/{CAMPANA}/resumen.json", json.dumps(json.dumps(doc)).encode())
    client = _client(tmp_path)

    result = script.import_campaign(
        CAMPANA, store=store, dest=tmp_path / "local" / CAMPANA, client=client
    )

    assert len(result["runs_creados"]) == 3
    runs = {run.data.tags["sinca.run_key"]: run for run in _runs(client)}
    assert runs[f"{CAMPANA}/{FAILED}"].info.status == "FAILED"


# --- Multiserie (Tramo 5) ----------------------------------------------------
def test_load_runs_expande_zona_en_las_seis_carpetas(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _write_zona(store)
    dest = script.fetch(store, CAMPANA, tmp_path / "local" / CAMPANA)
    doc = script.read_json(dest / script.CAMPAIGN_FILE)

    runs, fallos = script.load_runs(CAMPANA, dest, doc)

    assert set(runs) == set(ALL_SERIES)
    assert fallos == {}
    assert all(run.pollutant for run in runs.values())


def test_import_zona_crea_seis_runs_y_artefactos_en_campana(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _write_zona(store)
    dest = tmp_path / "local" / CAMPANA
    client = _client(tmp_path)

    first = script.import_campaign(CAMPANA, store=store, dest=dest, client=client)

    assert len(first["runs_creados"]) == 7
    runs = {run.data.tags["sinca.run_key"]: run for run in _runs(client)}
    assert set(runs) == {f"{CAMPANA}/{slug}" for slug in ALL_SERIES} | {
        f"{CAMPANA}/_campana"
    }
    campana_run = runs[f"{CAMPANA}/_campana"]
    assert campana_run.data.params["series"] == "6"
    artifacts = {item.path for item in client.list_artifacts(campana_run.info.run_id)}
    assert {"modos.parquet", "configs.json"} <= artifacts

    second = script.import_campaign(CAMPANA, store=store, dest=dest, client=client)

    assert second["runs_creados"] == []
    assert len(second["runs_omitidos"]) == 7
    assert len(_runs(client)) == 7


def test_import_dmd_entradas_carga_las_seis_y_deja_operadores_en_data(tmp_path):
    """`dmd_entradas`: 6 carpetas, `operadores.npz` queda en `data/` sin MLflow."""
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    params = {"entradas": ["meteo", "calendario"], "pesos": False, "seed": 0, "n_boot": 0, "boot_seed": 0}
    _write_zona(
        store,
        modelo="dmd_entradas",
        params=params,
        extra={"entradas": ["meteo", "calendario"], "dim_estado": 696},
    )
    dest = tmp_path / "local" / CAMPANA
    client = _client(tmp_path)

    result = script.import_campaign(CAMPANA, store=store, dest=dest, client=client)

    assert len(result["runs_creados"]) == 7
    assert (dest / "zona" / "operadores.npz").is_file()
    runs = {run.data.tags["sinca.run_key"]: run for run in _runs(client)}
    campana_run = runs[f"{CAMPANA}/_campana"]
    artifacts = {item.path for item in client.list_artifacts(campana_run.info.run_id)}
    assert {"modos.parquet", "configs.json"} <= artifacts
    assert "operadores.npz" not in artifacts
    assert campana_run.data.params["modelo"] == "dmd_entradas"


def test_zona_fallida_deja_run_zona_failed_y_campana_incompleta(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _write_zona(
        store,
        estado="FAILED",
        error="ValidationException",
        causa="campo 'params.pesos': debe ser booleano",
    )
    client = _client(tmp_path)

    result = script.import_campaign(
        CAMPANA, store=store, dest=tmp_path / "local" / CAMPANA, client=client
    )

    assert len(result["runs_creados"]) == 2
    runs = {run.data.tags["sinca.run_key"]: run for run in _runs(client)}
    assert set(runs) == {f"{CAMPANA}/zona", f"{CAMPANA}/_campana"}
    failed = runs[f"{CAMPANA}/zona"]
    assert failed.info.status == "FAILED"
    assert failed.data.tags["error"] == "ValidationException"
    assert "pesos" in failed.data.tags["causa"]
    assert "faltan series" in runs[f"{CAMPANA}/_campana"].data.tags["incompleta"]


def test_campana_sin_objetos_falla(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))

    with pytest.raises(script.ImportRunError, match="no existe"):
        script.fetch(store, "no-existe-20260101-0000", tmp_path / "local")


# --- Descartes (D24) ---------------------------------------------------------
def test_descartes_local_vacio_cuando_s3_no_lo_tiene(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _write_campaign(store)
    dest = tmp_path / "local" / CAMPANA

    script.import_campaign(CAMPANA, store=store, dest=dest, client=_client(tmp_path))

    local = json.loads((dest / script.DESCARTES_FILE).read_text(encoding="utf-8"))
    assert local == {"campana": None, "runs": {}}
    assert store.get(f"training/{CAMPANA}/{script.DESCARTES_FILE}") is None


def test_campana_descartada_borra_experimento_y_no_toca_metricas(tmp_path, monkeypatch):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _write_campaign(store)
    dest = tmp_path / "local" / CAMPANA
    client = _client(tmp_path)
    script.import_campaign(CAMPANA, store=store, dest=dest, client=client)
    antes = store.get(f"training/{CAMPANA}/{script.METRICAS_FILE}")

    _write_descartes(store, campana=True)
    monkeypatch.setattr(
        script, "save_metricas", lambda *a, **k: pytest.fail("no debe guardar metricas")
    )
    monkeypatch.setattr(
        script, "upload_metricas", lambda *a, **k: pytest.fail("no debe subir metricas")
    )

    result = script.import_campaign(CAMPANA, store=store, dest=dest, client=client)

    assert result["descartada"] is True
    assert result["experimento_borrado"] is True
    assert result["runs_creados"] == []
    assert client.get_experiment_by_name(CAMPANA).lifecycle_stage == "deleted"
    assert store.get(f"training/{CAMPANA}/{script.METRICAS_FILE}") == antes


def test_campana_descartada_nunca_importada_no_crea_nada(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _write_campaign(store)
    _write_descartes(store, campana=True)
    dest = tmp_path / "local" / CAMPANA
    client = _client(tmp_path)

    result = script.import_campaign(CAMPANA, store=store, dest=dest, client=client)

    assert result["descartada"] is True
    assert result["experimento_borrado"] is False
    assert client.get_experiment_by_name(CAMPANA) is None
    assert store.get(f"training/{CAMPANA}/{script.METRICAS_FILE}") is None
    assert not (dest / script.METRICAS_FILE).exists()


def test_flag_restaura_experimento_sin_duplicar_runs(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _write_campaign(store)
    dest = tmp_path / "local" / CAMPANA
    client = _client(tmp_path)
    script.import_campaign(CAMPANA, store=store, dest=dest, client=client)
    _write_descartes(store, campana=True)
    script.import_campaign(CAMPANA, store=store, dest=dest, client=client)

    result = script.import_campaign(
        CAMPANA, store=store, dest=dest, client=client, incluir_descartes=True
    )

    assert result["descartada"] is False
    assert client.get_experiment_by_name(CAMPANA).lifecycle_stage == "active"
    assert len(_runs(client)) == 7
    assert len(_runs_all(client)) == 7


def test_run_descartado_borra_el_run_y_oculta_la_campana(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _write_campaign(store)
    dest = tmp_path / "local" / CAMPANA
    client = _client(tmp_path)
    script.import_campaign(CAMPANA, store=store, dest=dest, client=client)

    descartado = ALL_SERIES[0]
    _write_descartes(store, runs=[descartado])
    result = script.import_campaign(CAMPANA, store=store, dest=dest, client=client)

    runs = _runs(client)
    assert len(runs) == 5
    assert f"{CAMPANA}/{descartado}" not in _keys(runs)
    assert f"{CAMPANA}/_campana" not in _keys(runs)
    assert descartado in result["runs_borrados"]
    assert script.CAMPANA_RUN in result["runs_borrados"]
    assert len(_runs_all(client)) == 7


def test_flag_restaura_runs_y_campana(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _write_campaign(store)
    dest = tmp_path / "local" / CAMPANA
    client = _client(tmp_path)
    script.import_campaign(CAMPANA, store=store, dest=dest, client=client)
    descartado = ALL_SERIES[0]
    _write_descartes(store, runs=[descartado])
    script.import_campaign(CAMPANA, store=store, dest=dest, client=client)

    script.import_campaign(
        CAMPANA, store=store, dest=dest, client=client, incluir_descartes=True
    )

    runs = _runs(client)
    assert len(runs) == 7
    assert f"{CAMPANA}/{descartado}" in _keys(runs)
    assert f"{CAMPANA}/_campana" in _keys(runs)
    assert len(_runs_all(client)) == 7


def test_quitar_el_descarte_restaura_al_reimportar(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _write_campaign(store)
    dest = tmp_path / "local" / CAMPANA
    client = _client(tmp_path)
    script.import_campaign(CAMPANA, store=store, dest=dest, client=client)
    descartado = ALL_SERIES[0]
    _write_descartes(store, runs=[descartado])
    script.import_campaign(CAMPANA, store=store, dest=dest, client=client)

    _write_descartes(store)
    script.import_campaign(CAMPANA, store=store, dest=dest, client=client)

    runs = _runs(client)
    assert len(runs) == 7
    assert f"{CAMPANA}/{descartado}" in _keys(runs)
    assert f"{CAMPANA}/_campana" in _keys(runs)
    assert len(_runs_all(client)) == 7


# --- Redes de campana: solo con `--con-redes` (design 9) -----------------------
def _redes(store: Store, n: int = 3) -> list[str]:
    nombres = [f"2023-{mes:02d}_s0_c15.pt" for mes in range(1, n + 1)]
    for nombre in nombres:
        store.put(f"training/{CAMPANA}/zona/redes/{nombre}", b"red")
    return nombres


def test_redes_fuera_del_import_por_defecto(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _write_zona(store)
    _redes(store)
    dest = tmp_path / "local" / CAMPANA

    script.fetch(store, CAMPANA, dest)

    assert not (dest / "zona" / "redes").exists()
    assert (dest / "zona" / "configs.json").is_file()
    assert (dest / ALL_SERIES[0] / script.PREDICTIONS_FILE).is_file()


def test_redes_con_la_bandera(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _write_zona(store)
    nombres = _redes(store)
    dest = tmp_path / "local" / CAMPANA

    script.fetch(store, CAMPANA, dest, con_redes=True)

    redes = sorted(path.name for path in (dest / "zona" / "redes").iterdir())
    assert redes == sorted(nombres)
    assert (dest / "zona" / "configs.json").is_file()


def test_fetch_no_pisa_los_archivos_calibrados(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _write_zona(store)
    dest = tmp_path / "local" / CAMPANA
    script.fetch(store, CAMPANA, dest)

    run = dest / ALL_SERIES[0]
    calibrada = run / "predictions_v0.parquet"
    calibrada.write_bytes(b"predictions_v0 calibrada")
    json_calibrado = dest / "zona" / "calibracion_v0.json"
    json_calibrado.write_text('{"modo": "v0"}', encoding="utf-8")
    job_local = run / "predictions.parquet"
    job_local.write_bytes(b"copia vieja")

    script.fetch(store, CAMPANA, dest)

    assert calibrada.read_bytes() == b"predictions_v0 calibrada"
    assert json_calibrado.read_text(encoding="utf-8") == '{"modo": "v0"}'
    key = f"training/{CAMPANA}/{ALL_SERIES[0]}/predictions.parquet"
    assert job_local.read_bytes() == store.get(key)


def test_import_con_redes_llega_al_destino(tmp_path):
    script = _load_script()
    store = Store(str(tmp_path / "data"))
    _write_zona(store)
    _redes(store)
    dest = tmp_path / "local" / CAMPANA

    script.import_campaign(
        CAMPANA, store=store, dest=dest, client=_client(tmp_path), con_redes=True
    )

    assert len(list((dest / "zona" / "redes").iterdir())) == 3


# --- Relanzamiento: salida de los flujos `fija` (7.2) -------------------------
def _write_fija(store: Store, campana: str, modelo: str) -> None:
    """Carpeta S3 sintética de un flujo `fija` (AE o Koopman) con sus `hp_*`."""
    params = {"busqueda": "fija"} if modelo == "ae_dmd" else {"fase": "fija"}
    store.write_json(
        f"training/{campana}/campaign.json",
        {
            "campana": campana,
            "modelo": modelo,
            "params": params,
            "series": "zona",
            "image_tag": "abc123def456",
            "sha": "abc123def456",
        },
    )
    store.write_json(
        f"training/{campana}/resumen.json",
        {
            "campana": campana,
            "estado": "COMPLETA",
            "corridas": [{"run": "zona", "estado": "SUCCEEDED", "job": "j"}],
        },
    )
    zona = f"training/{campana}/zona"
    parquet_hp = {
        "hp_predicciones": pd.DataFrame({"ventana": ["2023-01"], "semilla": [0]}),
        "hp_linealidad": pd.DataFrame({"ventana": ["2023-01"], "k": [0]}),
        "hp_corte": pd.DataFrame({"ventana": ["2023-01"], "corte": [2]}),
        "hp_reconstruccion": pd.DataFrame({"ventana": ["2023-01"], "semilla": [0]}),
    }
    for nombre, tabla in parquet_hp.items():
        store.write_parquet(f"{zona}/{nombre}.parquet", tabla)
    store.put(f"{zona}/operadores.npz", b"npz")
    for nombre, contenido in (
        ("hp_curvas.json", {"curvas": []}),
        ("bloques.json", {"h": 144, "ventanas": {}}),
        ("configs.json", {"elegida": {}, "configs": [], "sin_eleccion": True}),
        ("params.json", {"campana": campana, "params": params}),
        ("verificacion.json", {"faltan": [], "vacios": []}),
    ):
        store.write_json(f"{zona}/{nombre}", contenido)
    if modelo == "koopman_hp":
        store.write_json(f"{zona}/w_lin_base.json", {"valor": 1.0})
    store.put(f"{zona}/redes/2023-01_s0_c4.pt", b"red")
    for index, serie in enumerate(ALL_SERIES):
        pollutant = "pm25" if serie.startswith("pm25") else "pm10"
        store.write_json(
            f"training/{campana}/{serie}/params.json",
            {
                "campana": campana,
                "serie": serie,
                "estacion": "Nielol",
                "pollutant": pollutant,
                "modelo": modelo,
                "params": params,
                "image_tag": "abc123def456",
                "sha": "abc123def456",
            },
        )
        store.write_json(
            f"training/{campana}/{serie}/metrics.json",
            {"campana": campana, "serie": serie, "metricas": _metric_rows(index)},
        )
        pred = pd.DataFrame(
            {
                "ventana": ["test"],
                "tramo": ["test"],
                "timestamp": [pd.Timestamp("2026-02-10 23:00", tz=TZ)],
                "y_true": [200.0],
                "y_pred": [200.0],
            }
        )
        store.write_parquet(f"training/{campana}/{serie}/predictions.parquet", pred)
        if modelo == "koopman_hp":
            store.write_parquet(
                f"training/{campana}/{serie}/predictions_x5.parquet", pred
            )


@pytest.mark.parametrize("modelo", ["ae_dmd", "koopman_hp"])
def test_import_acepta_salida_fija(tmp_path, modelo):
    script = _load_script()
    campana = f"rl-{modelo.replace('_', '')}-20261219-1200"
    store = Store(str(tmp_path / "data"))
    _write_fija(store, campana, modelo)
    dest = tmp_path / "local" / campana
    client = _client(tmp_path)

    primero = script.import_campaign(campana, store=store, dest=dest, client=client)

    assert primero["s3"] == "escrito"
    assert primero["filas"] > 0
    assert len(primero["runs_creados"]) == 7
    assert (dest / script.METRICAS_FILE).is_file()
    for nombre in (
        "operadores.npz",
        "hp_predicciones.parquet",
        "hp_linealidad.parquet",
        "hp_corte.parquet",
        "hp_reconstruccion.parquet",
        "hp_curvas.json",
        "bloques.json",
        "verificacion.json",
    ):
        assert (dest / "zona" / nombre).read_bytes() == store.get(
            f"training/{campana}/zona/{nombre}"
        ), nombre
    if modelo == "koopman_hp":
        assert (dest / "zona" / "w_lin_base.json").is_file()
        for serie in ALL_SERIES:
            assert (dest / serie / "predictions_x5.parquet").read_bytes() == store.get(
                f"training/{campana}/{serie}/predictions_x5.parquet"
            )
    else:
        assert not (dest / ALL_SERIES[0] / "predictions_x5.parquet").exists()
    assert len(_runs(client, campana)) == 7
