## Why

Hoy cada campaña se lanza a mano, una por una, y varias en paralelo chocan con la cuota de SageMaker (`ResourceLimitExceeded`): la corrida cae a `FAILED` aunque bastaba esperar. Queremos dejar un lote de campañas en AWS y que se ejecute solo, con una concurrencia que respete la cuota, sin ocupar el PC.

## What Changes

- Step Functions `sinca-lote` (madre, sin Lambda): recibe campañas ya preparadas y lanza cada `sinca-campaign` con `startExecution.sync:2`. Concurrencia por entrada (`MaxConcurrencyPath`). Una campaña que falla no tumba el lote. Escribe `lotes/<lote>/resumen.json` con el estado de cada campaña y un `estado` global.
- `sinca-campaign`: Retry largo ante `SageMaker.ResourceLimitExceededException` (300 s, backoff 1,5, tope 1800 s, 20 intentos). Conserva el `resumen` en la salida de la ejecución para que la madre lo lea.
- `campaign.py lote <spec>... --image-tag T [--concurrencia N] [--nombre X]`: valida todo, prepara cada campaña (`campaign.json`, `partition.parquet`), sube `lotes/<lote>/lote.json`, inicia la madre y vuelve sin esperar. Id del lote con el formato de D18.
- `campaign.py lote-status <lote>`: estado de la madre, de cada campaña y el resumen si existe.
- IAM: rol `sinca-lote`; `sinca-local` puede iniciar y consultar `sinca-lote`.
- Tramo 0 (D45): marca `real` en los tests que leen datos reales (`addopts -m "not real"`), un test real liviano de 009 sin marca y `make test-real`. Para que `make test` baje de ~20 min a menos de 3.

## Capabilities

### New Capabilities
- `lotes`: madre `sinca-lote`, `lote.json`, `resumen.json` del lote y los comandos `lote` y `lote-status`.

### Modified Capabilities
- `campanas`: Retry de cuota en `sinca-campaign` y salida con `resumen`.
- `infra-aws`: rol y state machine `sinca-lote`; permisos de `sinca-local`.

## Impact

- Código: `scripts/campaign.py` (extrae `preparar` de `start`), tests nuevos.
- Infra: `infra/sfn/campaign.asl.json.tftpl`, `infra/sfn/lote.asl.json.tftpl`, `infra/lote.tf`, `infra/iam-local.tf`. Dos `terraform apply` `[OPERADOR]`.
- Datos: prefijo `lotes/` en `sinca-data`, fuera de `training/`.
- Tests: `pyproject.toml`, `Makefile` y los tests con datos reales de `tests/dashboard/` y `tests/train/`.

## Criterio de cierre

1. `lote` con 3 specs vuelve sin esperar y deja `lote.json`, 3 `campaign.json` y la madre `RUNNING`.
2. Con concurrencia 1, entre `lote-a` y `lote-b` el job de `lote-b` se crea después de que termina el de `lote-a`.
3. `lotes/<lote>/resumen.json` es JSON simple: `lote-a` y `lote-b` `COMPLETA`, `fallo-total` `FALLIDA`, `estado` del lote `PARCIAL`.
4. El reintento por cuota se vio en una ejecución real, con el nombre exacto del error.
5. `make test` en verde, sin Lambda ni `*FullAccess`.
6. `make test` en verde y **bajo 3 min** (medido después del Tramo 0; antes, ~20 min por el traspaso de 012); `test-real` existe y `-m real` + `-m "not real"` suman el total contado con `--collect-only`.

## Fuera de alcance

- Importar a MLflow o descartar automáticamente las campañas del lote.
- Lanzar lotes desde el dashboard.
- Reintentar campañas fallidas o redrive.
- Cambiar el cálculo de `estado` de `sinca-campaign`.
