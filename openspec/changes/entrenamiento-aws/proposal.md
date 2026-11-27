## Why

Falta el circuito para correr experimentos en AWS sin ocupar el PC y registrarlos en MLflow. Se prueba con el modelo más simple (persistencia) para que 006 (LightGBM) solo agregue un modelo.

## What Changes

- Partición compartida (D15) y métricas en tabla larga (D17), válidas para todos los modelos.
- Runner `src/sinca/train/`: corre en local (`data/`) y en AWS (`s3://sinca-data`). Modelo: persistencia.
- Imagen `sinca-train` (extra `train`, tag = SHA) y `make train-smoke`.
- Step Functions `sinca-campaign`: un Training Job por serie, una falla no tumba la campaña, `resumen.json` sin Lambda.
- `scripts/campaign.py` (build, start, status) y `scripts/import_run.py` (S3 → MLflow, métricas agregadas y `ICAP_zona`).
- Terraform: state machine y su rol, permisos nuevos de `sinca-local`, retención de logs de 30 días.
- Cliente `mlflow` 3.1.0 en dev.

## Capabilities

### New Capabilities
- `particion-metricas`: ventanas, corte de 24 h, test y tramo de referencia; métricas por serie, ventana, campaña e `ICAP_zona`.
- `entrenamiento`: runner, persistencia, salida a S3/local e imagen.
- `campanas`: state machine, `campaign.py`, `import_run.py` e idempotencia en MLflow.

### Modified Capabilities
- `infra-aws`: permisos de `sinca-local` (sin crear jobs, solo la state machine), rol de la state machine y retención de logs.

## Impact

- Código nuevo: `src/sinca/train/`, `scripts/campaign.py`, `scripts/import_run.py`, `docker/train.Dockerfile`, `infra/` (state machine, IAM, log group).
- `pyproject.toml`: extra `train`; `mlflow` en dev.
- Costo: 8 Training Jobs `ml.m5.large` (cuotas revisadas: 20 on-demand, 10 spot).

## Criterio de cierre

1. Campaña de persistencia (6 series) lanzada con un comando; termina sola en AWS.
2. `import_run.py` la deja en MLflow; repetirlo no duplica.
3. `metricas.parquet` en S3 y MLflow con métricas por ventana, agregado, test, tramo de referencia e `ICAP_zona`; cifra del tramo de referencia reportada (31.09 es referencia, no exigencia).
4. Campaña de fallo (1 corrida válida + 1 con modelo inexistente): la válida termina y la inválida figura fallida en `resumen.json`.

## Fuera de alcance

LightGBM, búsqueda, features H1-H3, página Modelos, tuning nativo, Lambda.
