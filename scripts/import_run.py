"""Importa una campana de S3 a MLflow (design 12 y D24).

`python scripts/import_run.py <campana> [--forzar] [--incluir-descartes]`:

1. baja `training/<campana>/` a `data/training/<campana>/` (sin `_sagemaker/`
   ni `model.tar.gz`); el `descartes.json` se baja si existe y, si no, se deja
   uno vacio solo en `data/` (no se sube);
2. calcula `metricas.parquet` con `sinca.train.aggregate` y lo sube a S3: si
   ya existe y es igual no escribe, y si difiere falla salvo `--forzar`
   (sobrescribir es del operador);
3. registra en MLflow el experimento de la campana, un run por serie y el run
   `_campana` (idempotente por el tag `sinca.run_key`), y un run `FAILED` por
   cada corrida fallida de `resumen.json`.

Descartes: sin `--incluir-descartes`, una campana descartada borra su
experimento y no calcula nada, y un run descartado se borra de MLflow (con sus
runs descartados, tampoco se publica `_campana`). Con el flag, lo borrado por
descarte se restaura. `metricas.parquet` se calcula siempre con todos los runs.

Corre en el contenedor dev: lee S3 con las llaves de `sinca-local` y usa el
`MLFLOW_TRACKING_URI` de `.env` (`http://mlflow:5000`).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
DEFAULT_BUCKET = "sinca-data"
DEFAULT_MLFLOW = "http://mlflow:5000"

CAMPAIGN_FILE = "campaign.json"
SUMMARY_FILE = "resumen.json"
DESCARTES_FILE = "descartes.json"
PARAMS_FILE = "params.json"
METRICS_FILE = "metrics.json"
PREDICTIONS_FILE = "predictions.parquet"
METRICAS_FILE = "metricas.parquet"
MODOS_FILE = "modos.parquet"
CONFIGS_FILE = "configs.json"

RUN_KEY_TAG = "sinca.run_key"
CAMPANA_RUN = "_campana"
SKIP_PREFIXES = ("_sagemaker/",)
# Redes de campaña (`zona/redes/`): 0,6 GB, solo con `--con-redes` (design 9).
REDES_PREFIX = "zona/redes/"
SKIP_SUFFIXES = ("model.tar.gz",)
PARAM_MAX = 500


class ImportRunError(RuntimeError):
    """Falla del import (campana inexistente, `metricas.parquet` distinto)."""


# --- S3 ----------------------------------------------------------------------
def default_store():
    from sinca.ingest.store import Store

    bucket = os.environ.get("DATA_BUCKET", DEFAULT_BUCKET)
    return Store(f"s3://{bucket}")


def fetch(store, campana: str, dest: Path, con_redes: bool = False) -> Path:
    """Baja `training/<campana>/` sin `_sagemaker/`, `model.tar.gz` ni redes.

    `zona/redes/` (las 120 redes del reajuste) se baja solo con `con_redes`
    (design 9). Si S3 no tiene `descartes.json`, deja uno vacio solo en
    `dest/` (no se sube): sirve para que `compare` distinga "sin descartes" de
    "copia vieja".
    """
    from sinca.train import descartes

    prefix = f"training/{campana}/"
    keys = store.list(prefix)
    if not keys:
        raise ImportRunError(f"no existe {prefix} en el almacen")
    dest = Path(dest)
    for key in keys:
        relative = key[len(prefix):]
        if not relative or relative.startswith(SKIP_PREFIXES):
            continue
        if not con_redes and relative.startswith(REDES_PREFIX):
            continue
        if relative.endswith(SKIP_SUFFIXES):
            continue
        data = store.get(key)
        if data is None:
            continue
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    if f"{prefix}{DESCARTES_FILE}" not in keys:
        target = dest / DESCARTES_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(descartes.empty(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return dest


def read_json(path: Path, default=None):
    path = Path(path)
    if not path.is_file():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


# --- Carga -------------------------------------------------------------------
def load_runs(campana: str, dest: Path, campaign_doc: dict):
    """`RunData` de las corridas OK y los fallos declarados en `resumen.json`.

    En una campana multiserie el run `zona` se expande en las 6 carpetas de
    serie y el estado de todas sale de la corrida `zona` del resumen; si `zona`
    fallo, queda un solo fallo con ese nombre.
    """
    from sinca.train import aggregate, config

    summary = read_json(dest / SUMMARY_FILE, {}) or {}
    if isinstance(summary, str):
        # Step Functions deja el cuerpo de `resumen.json` como string JSON escapado.
        summary = json.loads(summary)
    estados = {item.get("run"): item for item in summary.get("corridas") or []}
    zona_info = estados.get(config.ZONA) or {}
    if zona_info.get("estado") == "FAILED":
        return {}, {config.ZONA: zona_info}

    runs: dict[str, aggregate.RunData] = {}
    fallos: dict[str, dict] = {}
    for item in config.series_runs(campaign_doc):
        run = item.get("run")
        info = estados.get(run) or zona_info
        if info.get("estado") == "FAILED":
            fallos[run] = info
            continue
        params = read_json(dest / run / PARAMS_FILE)
        metrics_doc = read_json(dest / run / METRICS_FILE)
        if params is None or metrics_doc is None:
            continue
        predictions_path = dest / run / PREDICTIONS_FILE
        predictions = (
            pd.read_parquet(predictions_path)
            if predictions_path.is_file()
            else None
        )
        runs[run] = aggregate.RunData(
            metricas=metrics_doc,
            pollutant=params.get("pollutant"),
            predictions=predictions,
        )
    return runs, fallos


def save_metricas(dest: Path, table: pd.DataFrame) -> Path:
    path = Path(dest) / METRICAS_FILE
    table.to_parquet(path, index=False)
    return path


def _same_table(stored: pd.DataFrame, table: pd.DataFrame) -> bool:
    try:
        left = stored.reset_index(drop=True)
        right = table.reset_index(drop=True)[list(stored.columns)]
        pd.testing.assert_frame_equal(left, right, check_dtype=False)
        return True
    except (AssertionError, KeyError):
        return False


def upload_metricas(store, campana: str, table: pd.DataFrame, forzar: bool = False) -> str:
    """Sube `metricas.parquet` sin sobrescribir; devuelve el estado."""
    key = f"training/{campana}/{METRICAS_FILE}"
    existing = store.get(key)
    if existing is None:
        store.write_parquet(key, table)
        return "escrito"
    stored = pd.read_parquet(io.BytesIO(existing))
    if _same_table(stored, table):
        return "sin_cambios"
    if not forzar:
        raise ImportRunError(
            f"{key} ya existe y difiere: revisa o usa --forzar (operador)"
        )
    store.write_parquet(key, table)
    return "sobrescrito"


# --- MLflow ------------------------------------------------------------------
def default_client():
    import mlflow

    uri = os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_MLFLOW)
    mlflow.set_tracking_uri(uri)
    return mlflow.tracking.MlflowClient(tracking_uri=uri)


def _experiment_id(client, campana: str) -> str:
    experiment = client.get_experiment_by_name(campana)
    if experiment is None:
        return client.create_experiment(campana)
    return experiment.experiment_id


def _find_run(client, experiment_id: str, key: str):
    """Run con el tag `sinca.run_key`, incluidos los borrados; `None` si falta."""
    from mlflow.entities import ViewType

    runs = client.search_runs(
        [experiment_id],
        filter_string=f"tags.`{RUN_KEY_TAG}` = '{key}'",
        run_view_type=ViewType.ALL,
        max_results=1,
    )
    return runs[0] if runs else None


def _log_params(client, run_id: str, values: dict) -> None:
    for name, value in values.items():
        if value is None:
            continue
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        client.log_param(run_id, name, str(value)[:PARAM_MAX])


def _run_params(params_doc: dict) -> dict:
    """Params del run a partir de `params.json`."""
    values = {
        name: params_doc.get(name)
        for name in ("campana", "serie", "estacion", "pollutant", "modelo", "image_tag", "sha")
    }
    if params_doc.get("particion"):
        values["particion"] = params_doc["particion"]
    for name, value in (params_doc.get("params") or {}).items():
        values[f"param.{name}"] = value
    return values


def log_metricas(client, run_id: str, table: pd.DataFrame, prefix: str = "") -> int:
    """Agregados como escalares y cada ventana como serie por paso."""
    from sinca.train import partition

    steps = {name: index for index, name in enumerate(partition.windows())}
    logged = 0
    for row in table.itertuples(index=False):
        if row.valor is None or pd.isna(row.valor):
            continue
        ventana = str(row.ventana)
        if ventana in steps:
            client.log_metric(
                run_id, f"{prefix}{row.tramo}.{row.metrica}", float(row.valor), step=steps[ventana]
            )
        else:
            client.log_metric(
                run_id, f"{prefix}{row.tramo}.{ventana}.{row.metrica}", float(row.valor)
            )
        logged += 1
    return logged


def _create_run(client, experiment_id: str, key: str, campana: str, name: str, tags=None) -> str:
    run = client.create_run(
        experiment_id,
        run_name=name,
        tags={RUN_KEY_TAG: key, "campana": campana, **(tags or {})},
    )
    return run.info.run_id


def registro_runs(campaign_doc: dict, fallos: dict) -> list[dict]:
    """Corridas a registrar: el run `zona` se expande en las 6 series.

    Una corrida fallida entra tal cual, asi que una `zona` fallida da un solo
    run `FAILED` en vez de seis.
    """
    from sinca.train import config

    items: list[dict] = []
    for item in config.campaign_runs(campaign_doc):
        run = item.get("run")
        if run in fallos or run != config.ZONA:
            items.append(item)
            continue
        items.extend({**item, "run": slug} for slug in config.ALL_SERIES)
    return items


def register(
    campana: str,
    dest: Path,
    campaign_doc: dict,
    aggregation,
    fallos: dict,
    client,
    metricas_path: Path | None,
    descartados=None,
    incluir_descartes: bool = False,
) -> dict:
    """Registra los runs de la campana; repetir el import no duplica.

    Sin el flag, los runs descartados se borran y no se registran; con runs
    descartados tampoco se publica `_campana`. Con el flag (o sin descartes),
    lo borrado se restaura y lo que falta se crea.
    """
    from sinca.train import aggregate, config

    descartados = set(descartados or ())
    experiment_id = _experiment_id(client, campana)
    table = aggregation.tabla
    creados: list[str] = []
    omitidos: list[str] = []
    borrados: list[str] = []

    for item in registro_runs(campaign_doc, fallos):
        run = item.get("run")
        key = f"{campana}/{run}"
        found = _find_run(client, experiment_id, key)
        if run in descartados and not incluir_descartes:
            if found is not None and found.info.lifecycle_stage != "deleted":
                client.delete_run(found.info.run_id)
                borrados.append(run)
            else:
                omitidos.append(run)
            continue
        if found is not None:
            if found.info.lifecycle_stage == "deleted":
                client.restore_run(found.info.run_id)
            omitidos.append(run)
            continue
        if run in fallos:
            info = fallos[run]
            run_id = _create_run(
                client,
                experiment_id,
                key,
                campana,
                run,
                tags={
                    "serie": run,
                    "modelo": str(item.get("modelo") or ""),
                    "error": str(info.get("error") or ""),
                    "causa": str(info.get("causa") or ""),
                },
            )
            client.set_terminated(run_id, "FAILED")
            creados.append(run)
            continue

        params_doc = read_json(dest / run / PARAMS_FILE) or {}
        run_id = _create_run(
            client,
            experiment_id,
            key,
            campana,
            run,
            tags={
                "serie": run,
                "modelo": str(params_doc.get("modelo") or item.get("modelo") or ""),
                "sha": str(params_doc.get("sha") or ""),
            },
        )
        _log_params(client, run_id, _run_params(params_doc))
        log_metricas(client, run_id, table[table["serie"] == run])
        if metricas_path is not None:
            client.log_artifact(run_id, str(metricas_path))
        client.set_terminated(run_id, "FINISHED")
        creados.append(run)

    # D17: con un run descartado no hay promedio de las 6 series, asi que el
    # run `_campana` se oculta mientras haya descartes y no venga el flag.
    key = f"{campana}/{CAMPANA_RUN}"
    found = _find_run(client, experiment_id, key)
    ocultar_campana = bool(descartados) and not incluir_descartes
    if ocultar_campana:
        if found is not None and found.info.lifecycle_stage != "deleted":
            client.delete_run(found.info.run_id)
            borrados.append(CAMPANA_RUN)
        else:
            omitidos.append(CAMPANA_RUN)
    elif found is not None:
        if found.info.lifecycle_stage == "deleted":
            client.restore_run(found.info.run_id)
        omitidos.append(CAMPANA_RUN)
    else:
        tags = {"modelo": str(campaign_doc.get("modelo") or "")}
        if aggregation.incompleta:
            tags["incompleta"] = aggregation.incompleta
        if aggregation.sin_icap:
            tags["sin_icap"] = aggregation.sin_icap
        run_id = _create_run(client, experiment_id, key, campana, CAMPANA_RUN, tags=tags)
        _log_params(
            client,
            run_id,
            {
                "campana": campana,
                "modelo": campaign_doc.get("modelo"),
                "image_tag": campaign_doc.get("image_tag"),
                "sha": campaign_doc.get("sha"),
                "series": len(config.series_runs(campaign_doc)),
                "fallos": len(fallos),
            },
        )
        log_metricas(
            client, run_id, table[table["serie"] == aggregate.CAMPANA_SERIES], prefix="campana."
        )
        log_metricas(
            client, run_id, table[table["serie"] == aggregate.ICAP_SERIES], prefix="icap_zona."
        )
        for fname in (MODOS_FILE, CONFIGS_FILE):
            path = Path(dest) / config.ZONA / fname
            if path.is_file():
                client.log_artifact(run_id, str(path))
        if metricas_path is not None:
            client.log_artifact(run_id, str(metricas_path))
        client.set_terminated(run_id, "FINISHED")
        creados.append(CAMPANA_RUN)

    return {
        "runs_creados": creados,
        "runs_omitidos": omitidos,
        "runs_borrados": borrados,
    }


# --- Import ------------------------------------------------------------------
def import_campaign(
    campana: str,
    store=None,
    dest: Path | None = None,
    client=None,
    forzar: bool = False,
    incluir_descartes: bool = False,
    con_redes: bool = False,
) -> dict:
    """Baja, agrega, sube y registra la campana (design 12 y D24)."""
    from sinca.train import aggregate, descartes

    store = store or default_store()
    dest = Path(dest) if dest else DATA_DIR / "training" / campana
    fetch(store, campana, dest, con_redes=con_redes)

    campaign_doc = read_json(dest / CAMPAIGN_FILE)
    if not campaign_doc:
        raise ImportRunError(f"falta {CAMPAIGN_FILE} en {dest}")

    doc_descartes = descartes.load(dest)
    client = client or default_client()

    if descartes.campana_descartada(doc_descartes) and not incluir_descartes:
        experiment = client.get_experiment_by_name(campana)
        borrado = False
        if experiment is not None and experiment.lifecycle_stage != "deleted":
            client.delete_experiment(experiment.experiment_id)
            borrado = True
        return {
            "campana": campana,
            "destino": str(dest),
            "filas": 0,
            "incompleta": None,
            "sin_icap": None,
            "s3": "omitido",
            "descartada": True,
            "experimento_borrado": borrado,
            "runs_creados": [],
            "runs_omitidos": [],
            "runs_borrados": [],
        }

    experiment = client.get_experiment_by_name(campana)
    if experiment is not None and experiment.lifecycle_stage == "deleted":
        client.restore_experiment(experiment.experiment_id)

    runs, fallos = load_runs(campana, dest, campaign_doc)
    aggregation = aggregate.build(campana, runs)
    metricas_path = save_metricas(dest, aggregation.tabla)
    estado_s3 = upload_metricas(store, campana, aggregation.tabla, forzar=forzar)

    registro = register(
        campana,
        dest,
        campaign_doc,
        aggregation,
        fallos,
        client,
        metricas_path,
        descartados=descartes.runs_descartados(doc_descartes),
        incluir_descartes=incluir_descartes,
    )
    return {
        "campana": campana,
        "destino": str(dest),
        "filas": int(len(aggregation.tabla)),
        "incompleta": aggregation.incompleta,
        "sin_icap": aggregation.sin_icap,
        "s3": estado_s3,
        "descartada": False,
        "experimento_borrado": False,
        **registro,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Importa una campana a MLflow.")
    parser.add_argument("campana", help="id de la campana")
    parser.add_argument(
        "--forzar",
        action="store_true",
        help="sobrescribe metricas.parquet en S3 si difiere (operador)",
    )
    parser.add_argument(
        "--incluir-descartes",
        action="store_true",
        help="considera campanas y runs descartados (los restaura en MLflow)",
    )
    parser.add_argument(
        "--con-redes",
        action="store_true",
        help="baja tambien zona/redes/ (las 120 redes del reajuste)",
    )
    args = parser.parse_args(argv)

    try:
        result = import_campaign(
            args.campana,
            forzar=args.forzar,
            incluir_descartes=args.incluir_descartes,
            con_redes=args.con_redes,
        )
    except Exception as exc:  # noqa: BLE001 - reporta y sale 1
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if result["descartada"]:
        estado = "borrado" if result["experimento_borrado"] else "sin cambios"
        print(f"campana {result['campana']} descartada: experimento MLflow {estado}")
        print("nada se calculo ni se subio a S3; usa --incluir-descartes para restaurar")
        return 0

    print(f"campana {result['campana']}: {result['filas']} filas en {METRICAS_FILE} ({result['s3']})")
    print(
        f"MLflow: {len(result['runs_creados'])} runs nuevos, "
        f"{len(result['runs_omitidos'])} omitidos"
    )
    if result["runs_borrados"]:
        print(f"runs borrados por descarte: {', '.join(result['runs_borrados'])}")
    if result["incompleta"]:
        print(f"incompleta: {result['incompleta']}")
    if result["sin_icap"]:
        print(f"sin_icap: {result['sin_icap']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
