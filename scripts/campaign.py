"""CLI de campanas de entrenamiento (`build`, `start`, `status`, `lote`).
`ecr-login` entrega el registro o la contrasena de ECR con las llaves de
`sinca-local` (las usa `scripts/push_image.ps1` en el host).

`build` usa solo la libreria estandar: corre en el host, sin dependencias del
proyecto. Construye `sinca-train:<sha>` con `GIT_SHA` y falla si el arbol de
git tiene cambios sin commitear.

`start` y `status` corren en el contenedor dev: leen `validated/` y escriben
en S3 con las llaves de `sinca-local`, y usan la state machine `sinca-campaign`.
El Account ID se arma con `sts get-caller-identity`; nunca se escribe en un
archivo.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

IMAGE = "sinca-train"
DOCKERFILE = "docker/train.Dockerfile"
TAG_LENGTH = 12
ROOT = Path(__file__).resolve().parents[1]

STATE_MACHINE = "sinca-campaign"
LOTE_STATE_MACHINE = "sinca-lote"
DEFAULT_BUCKET = "sinca-data"
DEFAULT_INSTANCE = "ml.m5.large"
DEFAULT_RUNTIME_S = 1800
CAMPAIGN_FILE = "campaign.json"
PARTITION_FILE = "partition.parquet"
LOTE_FILE = "lote.json"
SUMMARY_FILE = "resumen.json"
LOTE_PREFIX = "lotes"
TRAINING_PREFIX = "training"
ID_MAX = 40
JOB_MAX = 63
TZ = "America/Santiago"
STAMP_FORMAT = "%Y%m%d-%H%M"
NAME_PATTERN = re.compile(r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$")
SPEC_FIELDS = (
    "nombre",
    "modelo",
    "params",
    "series",
    "corridas",
    "instancia",
    "spot",
    "max_runtime_s",
)
MISSING_JOB = ("ValidationException",)


class CampaignError(RuntimeError):
    """Falla previa a lanzar o a construir (arbol sucio, id repetido, spec)."""


# --- Build -------------------------------------------------------------------
def git(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return result.stdout.strip()


def head_sha() -> str:
    """SHA corto (12) del HEAD: el tag de la imagen."""
    return git("rev-parse", f"--short={TAG_LENGTH}", "HEAD")


def tree_dirty() -> bool:
    return bool(git("status", "--porcelain"))


def build_command(sha: str) -> list[str]:
    return [
        "docker", "build",
        "-f", DOCKERFILE,
        "--build-arg", f"GIT_SHA={sha}",
        "-t", f"{IMAGE}:{sha}",
        ".",
    ]


def push_command(sha: str) -> str:
    """Comando de push (host, contenedor dev, llaves de `sinca-local`)."""
    return f"pwsh -File scripts/push_image.ps1 {sha}"


def build(sha: str | None = None, dirty: bool | None = None, run=subprocess.run) -> str:
    """Construye la imagen y devuelve el tag; falla con el arbol sucio."""
    sha = sha or head_sha()
    if dirty is None:
        dirty = tree_dirty()
    if dirty:
        raise CampaignError("arbol git sucio: commitea o descarta antes de construir")
    run(build_command(sha), cwd=ROOT, check=True)
    return sha


# --- ECR (design 14) ---------------------------------------------------------
def ecr_login(que: str, ecr_client=None) -> str:
    """Registro o contrasena del token de ECR (una linea; sin archivos)."""
    if que not in ("registro", "password"):
        raise CampaignError("ecr-login: usa --registro o --password")
    try:
        data = (ecr_client or client("ecr")).get_authorization_token()[
            "authorizationData"
        ][0]
        token = base64.b64decode(data["authorizationToken"]).decode("utf-8")
        if que == "registro":
            return str(data["proxyEndpoint"]).replace("https://", "").rstrip("/")
        return token.split(":", 1)[1] if ":" in token else token
    except Exception as exc:  # noqa: BLE001 - el mensaje no lleva el token
        raise CampaignError(f"ecr-login: fallo {type(exc).__name__}") from None


# --- Nombres (D18) -----------------------------------------------------------
def campaign_id(nombre: str, now: datetime | None = None) -> str:
    """Id `<nombre>-<yyyymmdd>-<hhmm>` en hora local; valida largo y caracteres."""
    nombre = str(nombre)
    if not NAME_PATTERN.match(nombre):
        raise CampaignError(
            f"campo 'nombre': {nombre!r} solo admite minusculas, digitos y guiones"
        )
    now = now or datetime.now(ZoneInfo(TZ))
    ident = f"{nombre}-{now.strftime(STAMP_FORMAT)}"
    if len(ident) > ID_MAX:
        raise CampaignError(f"campo 'nombre': {ident!r} supera {ID_MAX} caracteres")
    return ident


def job_name(campana: str, run: str) -> str:
    """`sinca-<campana>-<slug>`; SageMaker admite 63 caracteres."""
    name = f"sinca-{campana}-{run}"
    if len(name) > JOB_MAX:
        raise CampaignError(f"nombre de job {name!r} supera {JOB_MAX} caracteres")
    return name


# --- Spec --------------------------------------------------------------------
def load_spec(path: str | Path) -> dict:
    """Lee `campaigns/<nombre>.json` (solo lectura de configuracion)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise CampaignError(f"campo 'spec': {path} no es un objeto JSON")
    if not doc.get("nombre"):
        raise CampaignError("campo 'nombre': falta en la spec")
    return doc


def _runtime(value) -> int:
    try:
        seconds = int(value if value is not None else DEFAULT_RUNTIME_S)
    except (TypeError, ValueError):
        raise CampaignError(f"campo 'max_runtime_s': {value!r} no es un entero")
    if seconds <= 0:
        raise CampaignError("campo 'max_runtime_s': debe ser mayor que 0")
    return seconds


def spec_corridas(spec: dict) -> list[dict]:
    """Corridas que recibe la state machine, con el largo de job ya validado."""
    from sinca.train import config as train_config

    base = {
        "instancia": spec.get("instancia") or DEFAULT_INSTANCE,
        "spot": bool(spec.get("spot", False)),
        "max_runtime_s": _runtime(spec.get("max_runtime_s")),
    }
    corridas: list[dict] = []
    for item in train_config.campaign_runs(spec):
        run = item.get("run")
        if not run:
            raise CampaignError("campo 'corridas': cada corrida necesita 'run'")
        corridas.append({"run": run, **base})
    if not corridas:
        raise CampaignError("campo 'corridas': la campana no tiene corridas")
    runs = [item["run"] for item in corridas]
    if len(set(runs)) != len(runs):
        raise CampaignError("campo 'corridas': hay series repetidas")
    return corridas


# --- AWS ---------------------------------------------------------------------
def region_name(region: str | None = None) -> str:
    return (
        region
        or os.environ.get("AWS_DEFAULT_REGION")
        or os.environ.get("AWS_REGION")
        or "us-east-1"
    )


def client(name: str, region: str | None = None):
    import boto3

    return boto3.client(name, region_name=region_name(region))


def default_store():
    from sinca.ingest.store import Store

    bucket = os.environ.get("DATA_BUCKET", DEFAULT_BUCKET)
    return Store(f"s3://{bucket}")


def state_machine_arn(
    sts_client, region: str | None = None, name: str = STATE_MACHINE
) -> str:
    """ARN de una state machine; el Account ID sale de `sts`, no de un archivo."""
    account = sts_client.get_caller_identity()["Account"]
    return f"arn:aws:states:{region_name(region)}:{account}:stateMachine:{name}"


def execution_arn(state_arn: str, name: str) -> str:
    return state_arn.replace(":stateMachine:", ":execution:") + f":{name}"


# --- Start -------------------------------------------------------------------
def validated_snapshot(store, runs: list[str]) -> dict:
    """Ultimo timestamp y filas no nulas de cada serie en `validated/`."""
    import pandas as pd

    from sinca.ingest.config import STATIONS
    from sinca.ingest.store import DATA_FILE
    from sinca.train.config import SERIES

    frames: dict = {}
    snapshot: dict = {}
    for run in runs:
        pair = SERIES.get(run)
        if pair is None:
            snapshot[run] = {"ultimo": None, "filas": 0}
            continue
        estacion, pollutant = pair
        if estacion not in frames:
            prefix = f"validated/sinca/estacion={STATIONS[estacion]['slug']}/"
            keys = [key for key in store.list(prefix) if key.endswith(DATA_FILE)]
            parts = [store.read_parquet(key) for key in keys]
            parts = [part for part in parts if not part.empty]
            frames[estacion] = pd.concat(parts, ignore_index=True) if parts else None
        frame = frames[estacion]
        if (
            frame is None
            or pollutant not in frame.columns
            or "timestamp" not in frame.columns
        ):
            snapshot[run] = {"ultimo": None, "filas": 0}
            continue
        values = (
            frame[["timestamp", pollutant]]
            .dropna()
            .drop_duplicates("timestamp", keep="last")
        )
        snapshot[run] = {
            "ultimo": (
                pd.Timestamp(values["timestamp"].max()).isoformat()
                if len(values)
                else None
            ),
            "filas": int(len(values)),
        }
    return snapshot


def write_partition(store, key: str) -> None:
    """Sube la particion compartida (D15); el job no la recalcula."""
    from sinca.train.partition import partition_table

    store.write_parquet(key, partition_table())


def campaign_doc(spec: dict, campana: str, image_tag: str, snapshot: dict) -> dict:
    """`campaign.json` que lee el job: config por corrida, tag y foto de datos."""
    doc = {key: spec[key] for key in SPEC_FIELDS if key in spec}
    doc.update(
        {
            "campana": campana,
            "image_tag": image_tag,
            "sha": image_tag,
            "validated": snapshot,
            "creado": datetime.now(ZoneInfo(TZ)).isoformat(timespec="seconds"),
        }
    )
    return doc


def preparar(
    spec_path: str | Path,
    image_tag: str,
    store=None,
    now: datetime | None = None,
) -> dict:
    """Sube `campaign.json` y `partition.parquet` para una campana.

    Valida la spec, el id y los nombres de job, y rechaza un prefijo existente.
    Devuelve la entrada que recibe la state machine.
    """
    from sinca.train import config as train_config

    spec = load_spec(spec_path)
    campana = campaign_id(spec["nombre"], now=now)
    corridas = spec_corridas(spec)
    for item in corridas:
        job_name(campana, item["run"])

    store = store or default_store()
    prefix = f"{TRAINING_PREFIX}/{campana}/"
    if store.list(prefix):
        raise CampaignError(
            f"el prefijo {prefix} ya existe: espera un minuto antes de reintentar"
        )

    snapshot = validated_snapshot(
        store, [item["run"] for item in train_config.series_runs(spec)]
    )
    store.write_json(
        f"{prefix}{CAMPAIGN_FILE}", campaign_doc(spec, campana, image_tag, snapshot)
    )
    write_partition(store, f"{prefix}{PARTITION_FILE}")
    return {"campana": campana, "image_tag": image_tag, "corridas": corridas}


def start(
    spec_path: str | Path,
    image_tag: str,
    store=None,
    sfn_client=None,
    sts_client=None,
    region: str | None = None,
    now: datetime | None = None,
) -> dict:
    """Prepara una campana e inicia la ejecucion."""
    store = store or default_store()
    preparado = preparar(spec_path, image_tag, store=store, now=now)

    arn = state_machine_arn(sts_client or client("sts", region), region)
    execution = (sfn_client or client("stepfunctions", region)).start_execution(
        stateMachineArn=arn,
        name=preparado["campana"],
        input=json.dumps(preparado, ensure_ascii=False),
    )
    return {
        "campana": preparado["campana"],
        "state_machine": arn,
        "ejecucion": execution.get("executionArn"),
        "corridas": preparado["corridas"],
    }


# --- Lote --------------------------------------------------------------------
def _concurrencia(value) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise CampaignError(f"campo 'concurrencia': {value!r} no es un entero")
    if value < 1:
        raise CampaignError("campo 'concurrencia': debe ser 1 o mas")
    return value


def lote(
    specs: list[str | Path],
    image_tag: str,
    concurrencia: int = 1,
    nombre: str = "lote",
    forzar: bool = False,
    store=None,
    sfn_client=None,
    sts_client=None,
    region: str | None = None,
    now: datetime | None = None,
) -> dict:
    """Prepara cada campana, sube `lote.json` e inicia `sinca-lote` sin esperar."""
    concurrencia = _concurrencia(concurrencia)
    if not specs:
        raise CampaignError("falta al menos una spec")
    store = store or default_store()
    lote_id = campaign_id(nombre, now=now)
    prefix = f"{LOTE_PREFIX}/{lote_id}/"
    if store.list(prefix):
        raise CampaignError(
            f"el prefijo {prefix} ya existe: espera un minuto antes de reintentar"
        )

    docs = [(path, load_spec(path)) for path in specs]
    nombres = [doc["nombre"] for _, doc in docs]
    repetidos = sorted({n for n in nombres if nombres.count(n) > 1})
    if repetidos:
        raise CampaignError(f"nombres repetidos en el lote: {', '.join(repetidos)}")

    # Valida ids, jobs y prefijos de todas antes de subir nada.
    for path, doc in docs:
        campana = campaign_id(doc["nombre"], now=now)
        corridas = spec_corridas(doc)
        for item in corridas:
            job_name(campana, item["run"])
        if store.list(f"{TRAINING_PREFIX}/{campana}/"):
            raise CampaignError(
                f"el prefijo {TRAINING_PREFIX}/{campana}/ ya existe:"
                " espera un minuto antes de reintentar"
            )

    if not forzar:
        en_curso = lotes_en_curso(
            store=store,
            sfn_client=sfn_client,
            sts_client=sts_client,
            region=region,
        )
        if en_curso:
            raise CampaignError(
                f"hay lotes en curso: {', '.join(en_curso)}."
                " Espera a que terminen, detenlos con"
                " `aws stepfunctions stop-execution` o usa --forzar"
            )

    campanas = []
    for path, _ in docs:
        preparado = preparar(path, image_tag, store=store, now=now)
        campanas.append(
            {
                "campana": preparado["campana"],
                "spec": str(path),
                "corridas": preparado["corridas"],
            }
        )

    creado = (now or datetime.now(ZoneInfo(TZ))).isoformat(timespec="seconds")
    store.write_json(
        f"{prefix}{LOTE_FILE}",
        {
            "lote": lote_id,
            "creado": creado,
            "image_tag": image_tag,
            "concurrencia": concurrencia,
            "campanas": campanas,
        },
    )

    arn = state_machine_arn(
        sts_client or client("sts", region), region, name=LOTE_STATE_MACHINE
    )
    payload = {
        "lote": lote_id,
        "concurrencia": concurrencia,
        "campanas": [
            {
                "campana": item["campana"],
                "image_tag": image_tag,
                "corridas": item["corridas"],
            }
            for item in campanas
        ],
    }
    execution = (sfn_client or client("stepfunctions", region)).start_execution(
        stateMachineArn=arn,
        name=lote_id,
        input=json.dumps(payload, ensure_ascii=False),
    )
    return {
        "lote": lote_id,
        "state_machine": arn,
        "ejecucion": execution.get("executionArn"),
        "concurrencia": concurrencia,
        "campanas": campanas,
    }


def lote_status(
    lote_id: str,
    store=None,
    sfn_client=None,
    sagemaker_client=None,
    sts_client=None,
    region: str | None = None,
) -> dict:
    """Estado de la madre, de cada campana (o `en_espera`) y el resumen."""
    store = store or default_store()
    doc = store.read_json(f"{LOTE_PREFIX}/{lote_id}/{LOTE_FILE}")
    if doc is None:
        raise CampaignError(f"no existe {LOTE_PREFIX}/{lote_id}/{LOTE_FILE}")

    arn = state_machine_arn(
        sts_client or client("sts", region), region, name=LOTE_STATE_MACHINE
    )
    sfn = sfn_client or client("stepfunctions", region)
    execution = sfn.describe_execution(executionArn=execution_arn(arn, lote_id))
    sagemaker = sagemaker_client or client("sagemaker", region)

    campanas = []
    for item in doc.get("campanas", []):
        campana = item["campana"]
        try:
            info = status(
                campana,
                store=store,
                sfn_client=sfn,
                sagemaker_client=sagemaker,
                sts_client=sts_client,
                region=region,
            )
            estado = info["estado"]
            corridas = info["corridas"]
        except Exception as exc:  # noqa: BLE001 - solo en cola es esperado
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code != "ExecutionDoesNotExist":
                raise
            estado = "en_espera"
            corridas = [
                {
                    "run": corrida["run"],
                    "job": job_name(campana, corrida["run"]),
                    "estado": "no_iniciado",
                    "tiempo_s": None,
                    "facturable_s": None,
                }
                for corrida in item.get("corridas", [])
            ]
        campanas.append({"campana": campana, "estado": estado, "corridas": corridas})

    return {
        "lote": lote_id,
        "estado": execution.get("status"),
        "campanas": campanas,
        "resumen": store.read_json(f"{LOTE_PREFIX}/{lote_id}/{SUMMARY_FILE}"),
    }


def lotes_en_curso(
    store=None,
    sfn_client=None,
    sts_client=None,
    region: str | None = None,
) -> list[str]:
    """Ids de lotes sin `resumen.json` cuya ejecucion sigue `RUNNING` (D54)."""
    store = store or default_store()
    prefijo = f"{LOTE_PREFIX}/"
    con_lote: set[str] = set()
    con_resumen: set[str] = set()
    for clave in store.list(prefijo):
        partes = clave[len(prefijo):].split("/", 1)
        if len(partes) != 2:
            continue
        lote_id, nombre = partes
        if nombre == LOTE_FILE:
            con_lote.add(lote_id)
        elif nombre == SUMMARY_FILE:
            con_resumen.add(lote_id)
    pendientes = sorted(con_lote - con_resumen)
    if not pendientes:
        return []

    arn = state_machine_arn(
        sts_client or client("sts", region), region, name=LOTE_STATE_MACHINE
    )
    sfn = sfn_client or client("stepfunctions", region)
    en_curso = []
    for lote_id in pendientes:
        try:
            execution = sfn.describe_execution(executionArn=execution_arn(arn, lote_id))
        except Exception as exc:  # noqa: BLE001 - un error raro no deja verificar
            code = getattr(exc, "response", {}).get("Error", {}).get("Code")
            if code == "ExecutionDoesNotExist":
                continue
            raise CampaignError(
                f"no se pudo verificar el lote {lote_id}: {code or exc}"
                " (espera un minuto o usa --forzar)"
            ) from None
        if execution.get("status") == "RUNNING":
            en_curso.append(lote_id)
    return en_curso


# --- Status ------------------------------------------------------------------
def job_status(sagemaker_client, name: str) -> dict:
    """Estado y tiempos del job (`null` si no existe o no ha terminado)."""
    try:
        info = sagemaker_client.describe_training_job(TrainingJobName=name)
    except Exception as exc:
        code = getattr(exc, "response", {}).get("Error", {}).get("Code")
        if code in MISSING_JOB:
            return {"estado": "no_iniciado", "tiempo_s": None, "facturable_s": None}
        raise
    estado = str(info.get("TrainingJobStatus", "desconocido"))
    terminado = estado == "Completed"
    return {
        "estado": estado,
        "tiempo_s": info.get("TrainingTimeInSeconds") if terminado else None,
        "facturable_s": info.get("BillableTimeInSeconds") if terminado else None,
    }


def status(
    campana: str,
    store=None,
    sfn_client=None,
    sagemaker_client=None,
    sts_client=None,
    region: str | None = None,
) -> dict:
    """Estado de la ejecucion y de cada Training Job de la campana."""
    from sinca.train import config as train_config

    store = store or default_store()
    doc = store.read_json(f"training/{campana}/{CAMPAIGN_FILE}")
    if doc is None:
        raise CampaignError(f"no existe training/{campana}/{CAMPAIGN_FILE}")
    runs = [item.get("run") for item in train_config.campaign_runs(doc)]

    arn = state_machine_arn(sts_client or client("sts", region), region)
    execution = (sfn_client or client("stepfunctions", region)).describe_execution(
        executionArn=execution_arn(arn, campana)
    )
    sagemaker = sagemaker_client or client("sagemaker", region)
    corridas = []
    for run in runs:
        name = job_name(campana, run)
        corridas.append({"run": run, "job": name, **job_status(sagemaker, name)})
    return {
        "campana": campana,
        "estado": execution.get("status"),
        "corridas": corridas,
    }


# --- Descartar (D24) ---------------------------------------------------------
def descartar(
    campana: str,
    motivo: str,
    run: str | None = None,
    store=None,
    now: datetime | None = None,
) -> dict:
    """Suma un item a `descartes.json` y escribe solo ese archivo en S3.

    No toca `campaign.json`, `data/` ni MLflow: lo reconcilia `import_run.py`.
    """
    from sinca.train import config as train_config
    from sinca.train import descartes

    if not str(motivo).strip():
        raise CampaignError("falta el motivo del descarte")

    store = store or default_store()
    doc = store.read_json(f"training/{campana}/{CAMPAIGN_FILE}")
    if doc is None:
        raise CampaignError(f"no existe training/{campana}/{CAMPAIGN_FILE}")

    if run is not None:
        if any(
            item.get("run") == train_config.ZONA
            for item in train_config.campaign_runs(doc)
        ):
            raise CampaignError(
                f"la campana {campana} es multiserie: se descarta entera"
            )
        runs = [item.get("run") for item in train_config.campaign_runs(doc)]
        if run not in runs:
            raise CampaignError(f"el run {run!r} no esta en la campana {campana}")

    previo = store.read_json(descartes.key(campana))
    fecha = (now or datetime.now(ZoneInfo(TZ))).isoformat(timespec="seconds")
    try:
        nuevo = descartes.add(previo, run, motivo, fecha)
    except descartes.DescartesError as exc:
        raise CampaignError(str(exc))
    store.write_json(descartes.key(campana), nuevo)
    return {
        "campana": campana,
        "run": run,
        "motivo": str(motivo),
        "fecha": fecha,
    }


# --- CLI ---------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Campanas de entrenamiento.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("build", help="construye sinca-train:<sha> y imprime el push")
    start_parser = sub.add_parser("start", help="lanza una campana en AWS")
    start_parser.add_argument("spec", help="campaigns/<nombre>.json")
    start_parser.add_argument("--image-tag", required=True, help="tag del build")
    status_parser = sub.add_parser("status", help="estado de la ejecucion y sus jobs")
    status_parser.add_argument("campana", help="id de la campana")
    ecr_parser = sub.add_parser(
        "ecr-login", help="registro o contrasena de ECR (sinca-local)"
    )
    flags = ecr_parser.add_mutually_exclusive_group(required=True)
    flags.add_argument("--registro", action="store_true", help="imprime el registro")
    flags.add_argument("--password", action="store_true", help="imprime la contrasena")
    lote_parser = sub.add_parser("lote", help="lanza un lote de campanas en AWS")
    lote_parser.add_argument("specs", nargs="+", help="campaigns/<nombre>.json ...")
    lote_parser.add_argument("--image-tag", required=True, help="tag del build")
    lote_parser.add_argument(
        "--concurrencia", type=int, default=1, help="campanas a la vez (defecto 1)"
    )
    lote_parser.add_argument("--nombre", default="lote", help="nombre del lote")
    lote_parser.add_argument(
        "--forzar", action="store_true", help="lanza aunque haya lotes en curso"
    )
    lote_status_parser = sub.add_parser("lote-status", help="estado de un lote")
    lote_status_parser.add_argument("lote", help="id del lote")
    discard_parser = sub.add_parser(
        "descartar", help="marca una campana o un run como descartado (solo S3)"
    )
    discard_parser.add_argument("campana", help="id de la campana")
    discard_parser.add_argument("--run", help="slug de la corrida (omite: la campana)")
    discard_parser.add_argument("--motivo", required=True, help="por que se descarta")
    args = parser.parse_args(argv)

    try:
        if args.command == "build":
            sha = build()
            print(f"imagen {IMAGE}:{sha}")
            print("push:")
            print(f"  {push_command(sha)}")
        elif args.command == "ecr-login":
            print(ecr_login("registro" if args.registro else "password"))
        elif args.command == "start":
            result = start(args.spec, args.image_tag)
            print(f"campana {result['campana']}")
            print(f"ejecucion {result['ejecucion']}")
        elif args.command == "lote":
            result = lote(
                args.specs,
                args.image_tag,
                concurrencia=args.concurrencia,
                nombre=args.nombre,
                forzar=args.forzar,
            )
            print(f"lote {result['lote']}")
            print(f"concurrencia {result['concurrencia']}")
            print(f"ejecucion {result['ejecucion']}")
            for item in result["campanas"]:
                runs = ", ".join(corrida["run"] for corrida in item["corridas"])
                print(f"{item['campana']}: {runs}")
        elif args.command == "lote-status":
            result = lote_status(args.lote)
            print(f"lote {result['lote']}: {result['estado']}")
            for item in result["campanas"]:
                print(f"{item['campana']}: {item['estado']}")
                for corrida in item["corridas"]:
                    print(
                        f"  {corrida['run']} {corrida['estado']} {corrida['job']}"
                        f" tiempo_s={corrida['tiempo_s']}"
                        f" facturable_s={corrida['facturable_s']}"
                    )
            if result["resumen"]:
                print("resumen:")
                print(json.dumps(result["resumen"], ensure_ascii=False, indent=2))
        elif args.command == "descartar":
            result = descartar(args.campana, args.motivo, run=args.run)
            que = (
                f"run {result['run']} de {result['campana']}"
                if result["run"]
                else f"campana {result['campana']}"
            )
            print(f"descartado {que}: {result['motivo']} ({result['fecha']})")
            print(
                f"corre scripts/import_run.py {result['campana']}"
                " para reconciliar data/ y MLflow"
            )
        else:
            result = status(args.campana)
            print(f"campana {result['campana']}: {result['estado']}")
            for item in result["corridas"]:
                print(
                    f"{item['run']} {item['estado']} {item['job']}"
                    f" tiempo_s={item['tiempo_s']}"
                    f" facturable_s={item['facturable_s']}"
                )
    except Exception as exc:  # noqa: BLE001 - build/start/status reportan y salen 1
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
