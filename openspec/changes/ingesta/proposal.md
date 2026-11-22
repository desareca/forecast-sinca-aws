## Why

No hay datos. El baseline (004) necesita las 6 series de MP2.5/MP10 en `sinca-data/validated/` desde 2021-01, y una ingesta diaria que las mantenga al día. La infra base (002) ya existe: bucket, ECR `sinca-scraper` y `sinca-local`.

## What Changes

- Paquete `src/sinca/ingest/`: scrapers (SINCA, Open-Meteo, Nager.Date), `icap.py`, validación pandera por fila, `Store` (S3 o carpeta local) con upsert por partición y CLI (`python -m sinca.ingest`). Con tests, sin red.
- Extra `ingest` en `pyproject.toml` e imagen `docker/ingest.Dockerfile`.
- Terraform: cluster ECS, tarea Fargate, roles, log group, SG, schedule diario 01:00 America/Santiago y DLQ SQS. Todo llamado `sinca-scraper`.
- `scripts/estado_datos.py`: estado por serie.
- Backfill desde 2021-01 (`[OPERADOR]`).
- Se corrigen fallas de la referencia: upsert que pisaba el mes, cuarentena sin motivo por fila, política del scheduler (`RunTask` sin `:*`) y permisos S3 demasiado anchos.

## Capabilities

### New Capabilities
- `ingesta`: scraping, validación, persistencia y CLI de los datos públicos.

### Modified Capabilities
- `infra-aws`: agrega ECS, roles de la tarea, schedule y DLQ.

## Criterio de cierre

1. Backfill completo: 6 series en `validated/` desde 2021-01.
2. Cuarentenas explicables (`reason.json` revisados).
3. 2 corridas diarias seguidas del schedule con datos nuevos.
4. DLQ vacía.

## Fuera de alcance

- ICAP, día de semana, ventana GEC y feriado como columnas persistidas (se derivan al consumir, en 004).
- Alarmas o aviso por email (SNS).
- CI/CD, imagen con tag por SHA, VPC propia.
- Modelos, Training Jobs, Step Functions.

## Impact

Código nuevo en `src/sinca/ingest/`, `scripts/`, `docker/` e `infra/`. Datos en `sinca-data` (`raw/`, `validated/`, `quarantine/`). Costo: una tarea Fargate pequeña por día. `decisions.md` §3 se actualiza al cierre.
