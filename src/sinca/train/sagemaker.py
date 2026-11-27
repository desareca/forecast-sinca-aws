"""Adaptador del contrato de SageMaker Training Job (design 7).

Lee `/opt/ml/input/config/hyperparameters.json` (`campaign_uri` y `run`, con
los valores codificados como JSON), corre el runner y, ante cualquier falla,
escribe el motivo en `/opt/ml/output/failure` y sale con codigo distinto de 0.

`campaign_uri` apunta a `<raiz>/training/<campana>`: la raiz es la que tiene
`validated/` y donde se escribe `training/<campana>/<run>/`.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from . import config, runner

log = logging.getLogger(__name__)

INPUT_FILE = "/opt/ml/input/config/hyperparameters.json"
FAILURE_FILE = "/opt/ml/output/failure"
REQUIRED = ("campaign_uri", "run")


# --- Contrato -----------------------------------------------------------------
def load_hyperparameters(path: str | Path = INPUT_FILE) -> dict:
    """Hiperparametros decodificados; SageMaker los manda como JSON por valor."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise config.ConfigError(f"campo 'hyperparameters': {path} no es un objeto")
    decoded = {}
    for key, value in doc.items():
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass
        decoded[key] = value
    return decoded


def required_hyperparameters(doc: dict) -> tuple[str, str]:
    """`campaign_uri` y `run`, con el nombre del campo si falta alguno."""
    for key in REQUIRED:
        if not doc.get(key):
            raise config.ConfigError(f"campo '{key}': falta en los hiperparametros")
    return str(doc["campaign_uri"]), str(doc["run"])


def data_target(campaign_uri: str) -> str:
    """Raiz con `validated/`: la campana vive en `<raiz>/training/<campana>`."""
    path = config.campaign_location(str(campaign_uri).rstrip("/"))
    folder = path.rpartition("/")[0]  # sin `campaign.json`
    parts = folder.split("/")
    if len(parts) >= 3 and parts[-2] == "training":
        return "/".join(parts[:-2])
    raise config.ConfigError(
        f"campo 'campaign_uri': debe ser <raiz>/training/<campana>, no {campaign_uri!r}"
    )


def write_failure(message: str, path: str | Path = FAILURE_FILE) -> None:
    """Motivo de la falla en el archivo que lee SageMaker."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(f"{message}\n", encoding="utf-8")


# --- Ejecucion ----------------------------------------------------------------
def job(hyperparameters: dict) -> dict:
    """Corre la corrida declarada en los hiperparametros."""
    campaign_uri, run = required_hyperparameters(hyperparameters)
    root = data_target(campaign_uri)
    doc = config.load_campaign(campaign_uri)
    return runner.run(doc, run, root, root, campaign_uri)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sinca.train.sagemaker")
    parser.add_argument("--input", default=INPUT_FILE, help="hyperparameters.json")
    parser.add_argument("--failure", default=FAILURE_FILE, help="archivo de falla")
    args, _ = parser.parse_known_args(argv)  # SageMaker pasa `train`: se ignora
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        job(load_hyperparameters(args.input))
    except Exception as exc:  # noqa: BLE001 - el job reporta el motivo y sale != 0
        log.exception("El job fallo")
        write_failure(str(exc), args.failure)
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
