"""Runner de una corrida (una serie, un modelo).

Valida la config antes de leer datos, evalua la particion compartida (36
ventanas, test y `ref`) y escribe en `training/<campana>/<run>/`:
`params.json` (config y SHA), `metrics.json` (metricas y filas por tramo) y
`predictions.parquet` (valid y test; `ref` se recorta del test).
"""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from ..ingest.store import Store, is_s3
from . import config, data, metrics, partition as partitions

log = logging.getLogger(__name__)

PARAMS_FILE = "params.json"
METRICS_FILE = "metrics.json"
PREDICTIONS_FILE = "predictions.parquet"
PARTITION_FILE = "partition.parquet"
DIAGNOSTIC_FILE = "diagnostico.json"

PREDICTION_TRAMOS = ("valid", "test")
PREDICTION_COLUMNS = ("ventana", "tramo", "timestamp", "y_true", "y_pred")


# --- Archivos junto al campaign.json ----------------------------------------
def _sibling(location: str, filename: str) -> tuple[Store, str]:
    """Store y clave del archivo en la carpeta/prefijo de la campana."""
    path = config.campaign_location(location)
    if is_s3(path):
        target, key = config.split_s3(path)
        folder = key.rpartition("/")[0]
        return Store(target), f"{folder}/{filename}" if folder else filename
    return Store(str(Path(path).parent)), filename


def load_partition(location: str) -> tuple[pd.DataFrame, str]:
    """`partition.parquet` de la campana; si no existe, la tabla generada."""
    store, key = _sibling(location, PARTITION_FILE)
    if store.get(key) is None:
        log.info("Sin %s en la campana; se usa la particion generada.", PARTITION_FILE)
        return partitions.partition_table(), "generada"
    table = store.read_parquet(key)
    table["ini"] = pd.to_datetime(table["ini"])
    table["fin"] = pd.to_datetime(table["fin"])
    return table, "campana"


# --- Trazabilidad ------------------------------------------------------------
def git_sha() -> str:
    """SHA del commit: `GIT_SHA` del build o `git rev-parse HEAD` en local."""
    sha = os.environ.get("GIT_SHA", "").strip()
    if sha:
        return sha
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip() or "desconocido"
    except (OSError, subprocess.CalledProcessError):
        return "desconocido"


# --- Evaluacion --------------------------------------------------------------
def _block_prediction(
    predictions: dict[tuple[str, str], pd.Series],
    ventana: str,
    tramo: str,
    index: pd.Index,
) -> pd.Series:
    """Prediccion de un tramo; `ref` se recorta del bloque `test`."""
    series = predictions.get((ventana, tramo))
    if series is None and tramo == "ref":
        series = predictions.get((ventana, "test"))
    if series is None:
        return pd.Series(float("nan"), index=index)
    return pd.Series(series).reindex(index).astype(float)


def evaluate_predictions(
    frame: pd.DataFrame,
    table: pd.DataFrame,
    predictions: dict[tuple[str, str], pd.Series],
    pollutant: str,
) -> tuple[list[dict], list[dict], pd.DataFrame]:
    """Metricas por tramo, conteo de filas y predicciones de `valid` y `test`.

    Parte de las predicciones ya hechas, por `(ventana, tramo)`; el modelo no
    interviene.
    """
    metric_rows: list[dict] = []
    count_rows: list[dict] = []
    blocks: list[pd.DataFrame] = []
    for row in table.itertuples(index=False):
        mask = (frame.index >= row.ini) & (frame.index <= row.fin)
        block = frame.loc[mask]
        y_pred = _block_prediction(predictions, row.ventana, row.tramo, block.index)
        values = metrics.evaluate(block["target"], y_pred, pollutant)
        for name, (value, n) in values.items():
            metric_rows.append(
                {
                    "ventana": row.ventana,
                    "tramo": row.tramo,
                    "metrica": name,
                    "valor": None if pd.isna(value) else float(value),
                    "n": int(n),
                }
            )
        count_rows.append(
            {
                "ventana": row.ventana,
                "tramo": row.tramo,
                "total": int(len(pd.date_range(row.ini, row.fin, freq="h"))),
                "evaluadas": int(values["rmse"][1]),
            }
        )
        if row.tramo in PREDICTION_TRAMOS:
            usable = pd.DataFrame(
                {"target": block["target"], "y_pred": y_pred}
            ).dropna()
            if not usable.empty:
                blocks.append(
                    pd.DataFrame(
                        {
                            "ventana": row.ventana,
                            "tramo": row.tramo,
                            "timestamp": usable.index,
                            "y_true": usable["target"].to_numpy(),
                            "y_pred": usable["y_pred"].to_numpy(),
                        }
                    )
                )

    predictions_table = (
        pd.concat(blocks, ignore_index=True)
        if blocks
        else pd.DataFrame(columns=list(PREDICTION_COLUMNS))
    )
    return metric_rows, count_rows, predictions_table


def evaluate(
    frame: pd.DataFrame,
    table: pd.DataFrame,
    model,
    params: dict,
    pollutant: str,
) -> tuple[list[dict], list[dict], pd.DataFrame, dict | None]:
    """Metricas por tramo, conteo de filas, predicciones y diagnostico."""
    predictions, diagnostic = model(frame, table, params, pollutant)
    metric_rows, count_rows, predictions_table = evaluate_predictions(
        frame, table, predictions, pollutant
    )
    return metric_rows, count_rows, predictions_table, diagnostic


def run(
    campaign_doc: dict,
    run: str,
    data_target: str,
    out_target: str,
    location: str,
) -> dict:
    """Ejecuta una corrida y escribe su salida; devuelve el resumen."""
    cfg = config.run_config(campaign_doc, run)  # valida antes de leer datos
    if run == config.ZONA:
        from . import zona  # perezoso: `zona` importa este modulo

        return zona.run(cfg, data_target, out_target, location)
    table, origen = load_partition(location)
    frame = data.load_frame(
        Store(data_target), cfg["estacion"], cfg["pollutant"]
    )
    metric_rows, count_rows, predictions, diagnostic = evaluate(
        frame, table, config.MODELS[cfg["modelo"]], cfg["params"], cfg["pollutant"]
    )

    out = Store(out_target)
    prefix = f"training/{cfg['campana']}/{run}"
    params_doc = {
        "campana": cfg["campana"],
        "run": run,
        "serie": cfg["serie"],
        "estacion": cfg["estacion"],
        "pollutant": cfg["pollutant"],
        "modelo": cfg["modelo"],
        "params": cfg["params"],
        "image_tag": cfg["image_tag"],
        "sha": git_sha(),
        "particion": {"origen": origen, "filas": int(len(table))},
        "creado": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if diagnostic is not None and "features_excluidas" in diagnostic:
        params_doc["features_excluidas"] = diagnostic["features_excluidas"]
    metrics_doc = {
        "campana": cfg["campana"],
        "serie": cfg["serie"],
        "modelo": cfg["modelo"],
        "sha": params_doc["sha"],
        "filas": count_rows,
        "metricas": metric_rows,
    }
    out.write_json(f"{prefix}/{PARAMS_FILE}", params_doc)
    out.write_parquet(f"{prefix}/{PREDICTIONS_FILE}", predictions)
    out.write_json(f"{prefix}/{METRICS_FILE}", metrics_doc)
    if diagnostic is not None:
        out.write_json(f"{prefix}/{DIAGNOSTIC_FILE}", diagnostic)

    log.info(
        "run %s: %s filas de metricas, %s predicciones en %s",
        run,
        len(metric_rows),
        len(predictions),
        prefix,
    )
    return {"params": params_doc, "metricas": metric_rows, "filas": count_rows}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sinca.train")
    parser.add_argument("--data", required=True, help="carpeta o s3:// con validated/")
    parser.add_argument("--out", required=True, help="carpeta o s3:// de salida")
    parser.add_argument("--campaign", required=True, help="campaign.json o prefijo")
    parser.add_argument("--run", required=True, help="slug de la serie")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        doc = config.load_campaign(args.campaign)
        config.run_config(doc, args.run)
    except (config.ConfigError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    run(doc, args.run, args.data, args.out, args.campaign)
    return 0


if __name__ == "__main__":
    sys.exit(main())
