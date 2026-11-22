## Why

No hay datos. El baseline (004) necesita las 6 series de MP2.5/MP10 en `sinca-data/validated/` desde 2021-01 y una forma de ponerlas al día antes de entrenar. La infra base (002) ya existe: bucket, ECR `sinca-scraper` y `sinca-local`.

SINCA bloquea las IPs de AWS: la tarea Fargate y CloudShell (us-east-1) reciben 403 con cualquier User-Agent, mientras que desde la IP local da 200. Decisión del operador: la ingesta se corre a mano desde local (contenedor dev → `s3://sinca-data`). La ingesta de producción queda como decisión abierta en `decisions.md`.

## What Changes

- Paquete `src/sinca/ingest/`: scrapers (SINCA, Open-Meteo, Nager.Date), `icap.py`, validación pandera por fila, `Store` (S3 o carpeta local) con upsert por partición y CLI (`python -m sinca.ingest`). Con tests, sin red. (Tramos 1-3, ya hechos.)
- **Nuevo:** el modo incremental retoma desde la última fecha en `validated/` (con 2 días de solape), en vez de una ventana fija de hoy-2.
- **Nuevo:** `scripts/estado_datos.py` también cuenta duplicados por serie.
- **Se quita de AWS** (`[OPERADOR]` apply): cluster ECS, task definition, roles de tarea y ejecución, schedule, rol del scheduler, DLQ, log group y security group. Se mantiene el ECR `sinca-scraper` (con la imagen ya publicada).
- Backfill desde 2021-01 y corrida incremental, ambos desde el contenedor dev (`[OPERADOR]`).
- Se corrigen fallas de la referencia: upsert que pisaba el mes y cuarentena sin motivo por fila.

## Capabilities

### New Capabilities
- `ingesta`: scraping, validación, persistencia y CLI de los datos públicos, corrida manual desde local.

### Modified Capabilities
- Ninguna. El delta de `infra-aws` se elimina: lo que Terraform creó para la ingesta en AWS (tramo 4) se destruye en este mismo change, así que `infra-aws` no cambia.

## Criterio de cierre

1. Backfill completo: 6 series en `validated/` desde 2021-01.
2. Cuarentenas explicables (`reason.json` revisados).
3. El incremental retoma desde la última fecha en `validated/` sin duplicar (`estado_datos` con 0 duplicados y sin pérdida de filas tras repetir la corrida).

## Fuera de alcance

- Ingesta automática o en producción (decisión abierta: GitHub Actions, tarea local o reintentar AWS).
- ICAP, día de semana, ventana GEC y feriado como columnas persistidas (se derivan al consumir, en 004).
- Alarmas, DLQ o aviso por email (SNS).
- CI/CD, imagen con tag por SHA, VPC propia.
- Modelos, Training Jobs, Step Functions.

## Impact

Código en `src/sinca/ingest/` y `scripts/`. Terraform: se borran `ingest.tf`, `iam-ingest.tf`, `schedule.tf` y `variables.tf` y los outputs de ingesta (queda `ecr_scraper_url`). Datos en `sinca-data` (`raw/`, `validated/`, `quarantine/`). Sin costo recurrente en AWS más allá de S3 y ECR. `decisions.md` ya refleja la ingesta local; el cierre solo revisa las notas.
