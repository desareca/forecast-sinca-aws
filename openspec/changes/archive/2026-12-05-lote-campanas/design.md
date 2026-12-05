## Context

`sinca-campaign` (D9, 005) corre una campaña: `Map` de hasta 6 `createTrainingJob.sync`, con `Catch` por corrida y `resumen.json`. `campaign.py start` prepara (`campaign.json`, `partition.parquet`) e inicia una campaña; el operador las lanza una a una. Con varias en paralelo la cuota de SageMaker (`ResourceLimitExceeded`) tumba corridas que bastaba esperar. Hoy `EscribirResumen` no tiene `ResultPath`: la salida de la ejecución es la respuesta de S3 y el `resumen` se pierde.

Decisiones vigentes que no cambian: D9 (Step Functions, Lambda solo si hace falta), D16, D18 (ids), D24 (no se borra), D30 (corrida `zona`). **No se agrega Lambda ni servicio AWS nuevo.** Se agrega la decisión D44 al cerrar (la escribe el arquitecto).

## Goals / Non-Goals

**Goals:**
- Dejar un lote de campañas en AWS y que corra solo, con concurrencia configurable.
- Esperar cuota en vez de fallar.
- Un resumen del lote con el estado de cada campaña.

**Non-Goals:** ver "Fuera de alcance" de `proposal.md`.

## Decisiones

1. **Madre `sinca-lote` (Standard, sin Lambda).** Definición en `infra/sfn/lote.asl.json.tftpl`. Entrada: `{lote, concurrencia, campanas:[{campana, image_tag, corridas}]}`; cada item es la misma entrada que hoy recibe `sinca-campaign`.
   - `Map` sobre `$.campanas`, `MaxConcurrencyPath: "$.concurrencia"`. Cuenta campañas, no jobs: el cupo real es campañas × corridas (hasta 6 por campaña; DMD, 1).
   - Dentro, `Task` `arn:aws:states:::states:startExecution.sync:2` con `StateMachineArn` (de Terraform), `Name.$` = `$.campana` (así `status <campaña>` y el prefijo `training/<campaña>/` siguen igual), `Input.$` = el item y `AWS_STEP_FUNCTIONS_STARTED_BY_EXECUTION_ID.$` = `$$.Execution.Id`. `ResultPath: "$.hija"`.
   - `Catch` `States.ALL` → registro `{campana, estado: "ERROR", ejecucion: null, error, causa}`. Éxito → registro `{campana, estado, ejecucion, error: null, causa: null}`, con `estado` = `hija.Output.resumen.estado` (JSONata; si falta, `"ERROR"`). Una campaña con corridas fallidas no hace fallar la ejecución hija (los `Catch` están dentro), así que su estado viene como `PARCIAL` o `FALLIDA`.
   - Al terminar, un `Pass` JSONata calcula el `estado` del lote: `COMPLETA` si todas `COMPLETA`; `FALLIDA` si ninguna `COMPLETA` ni `PARCIAL`; `PARCIAL` en el resto. `EscribirResumen` (`aws-sdk:s3:putObject`) escribe `lotes/<lote>/resumen.json` = `{lote, estado, campanas:[…]}`.
   - **El `Body` debe quedar con una sola codificación** (hallazgo de D26: `resumen.json` de `sinca-campaign` viene doble codificado). Se arma con `$string(...)` de JSONata y un test real decodifica con `json.loads` y espera un `dict`. Si el de `sinca-campaign` es doble por el mismo motivo, **no se corrige aquí**.

2. **`sinca-campaign` conserva la salida y reintenta cuota.**
   - `EscribirResumen` pasa a `ResultPath: "$.s3"`: la salida de la ejecución lleva `resumen`. El archivo `resumen.json` no cambia.
   - En `OnDemand` y `Spot`, un `Retry` nuevo **antes** del actual: `ErrorEquals ["SageMaker.ResourceLimitExceededException"]`, `IntervalSeconds 300`, `BackoffRate 1.5`, `MaxDelaySeconds 1800`, `MaxAttempts 20` (≈ 8,5 h). Agotado, cae al `Catch` y la corrida queda `FAILED`. El nombre sale de la doc de AWS; se confirma en el Tramo 4 con una ejecución real. Si el nombre real es otro, se corrige ahí. Sin `JitterStrategy`.
   - Los reintentos no cuestan en SageMaker (el job no llega a crearse); solo transiciones de estado.

3. **Prefijo `lotes/` (no `training/`).** `import_run`, `compare` y el dashboard listan `training/`; un lote ahí se confundiría con una campaña. Archivos: `lotes/<lote>/lote.json` (lo escribe `campaign.py`) y `lotes/<lote>/resumen.json` (lo escribe la madre). Nunca se borran (D24); un lote no se descarta, se descartan sus campañas.

4. **`campaign.py lote`.**
   - `lote(specs, image_tag, concurrencia=1, nombre="lote")`. Id con `campaign_id(nombre)` (D18; `lote-<yyyymmdd>-<hhmm>`; `lotes/<lote>/` no debe existir).
   - **Valida todo antes de subir nada**: concurrencia entero ≥ 1; specs legibles; `nombre` de cada spec distinto (sin repetidos en el lote); ids y nombres de job válidos.
   - Extrae `preparar(spec_path, image_tag, store, now)` de `start`: sube `campaign.json` y `partition.parquet` y devuelve `{campana, image_tag, corridas}`. `start` llama a `preparar` y sigue igual (tests actuales intactos).
   - Sube `lotes/<lote>/lote.json` (`lote`, `creado`, `image_tag`, `concurrencia`, `campanas` con `campana`, `spec` y `corridas`), luego inicia `sinca-lote` con `name = <lote>` y vuelve. No espera.
   - Si falla la subida de la campaña 2 de 3, la 1 queda en S3 sin ejecución. No se borra (D24); inofensiva, porque no hay `resumen.json` ni run en MLflow.
   - CLI: `lote <spec>... --image-tag T [--concurrencia N] [--nombre X]`. Imprime el id del lote, las campañas y la ejecución.

5. **`campaign.py lote-status <lote>`.** Lee `lotes/<lote>/lote.json`; `describe_execution` de `sinca-lote:<lote>`; por campaña, el `status` existente. Una campaña cuya ejecución aún no existe (en cola por la concurrencia) se reporta `en_espera`, no error. Si existe `resumen.json` del lote, lo incluye.

6. **IAM (mínimo privilegio).**
   - Rol `sinca-lote` (`infra/lote.tf`): `states:StartExecution` sobre `sinca-campaign`; `states:DescribeExecution` y `states:StopExecution` sobre `execution:sinca-campaign:*`; `events:DescribeRule`, `PutRule`, `PutTargets` sobre la regla `StepFunctionsGetEventsForStepFunctionsExecutionRule` (la que exige `.sync`); `s3:PutObject` solo en `lotes/*/resumen.json`.
   - `sinca-local`: `states:StartExecution` sobre `sinca-lote` y `states:DescribeExecution` sobre `execution:sinca-lote:*`. El resto igual. Sin `StopExecution`: detener es del operador con el profile.

7. **Prueba.** Tres specs de `campaigns/`: `lote-a` y `lote-b` (persistencia, 1 serie distinta cada una, `ml.m5.large`, `max_runtime_s` 1800) y el `fallo-total.json` existente. Concurrencia 1, con un tag de imagen que ya esté en ECR (el job no cambia: sin build ni push). Orden de la lista = orden de ejecución con concurrencia 1.
   - Criterio 2: `CreationTime` del job de `lote-b` ≥ `TrainingEndTime` del de `lote-a` (`describe_training_job`; `sinca-local` puede).
   - Criterio 4: spec temporal con una instancia de cuota 0 (el operador la elige y la confirma con `aws service-quotas`; sugerida `ml.p3.2xlarge`) y `max_runtime_s` 120, por si la cuota no fuera 0. El job no se crea. El historial no trae eventos `Retry` ni `Wait`: cada intento es un `TaskFailed`, y el reintento se confirma con 2 `TaskFailed` separados ~300 s, ambos con el nombre del error (espera de ~6 min). El operador detiene la ejecución.
   - Al final, el operador descarta (D24) las 4 campañas de prueba (`retry-cuota`, `lote-a`, `lote-b`, `fallo-total`) con `campaign.py descartar`, y recién entonces se borra la spec `retry-cuota.json` del repo.

8. **Suite liviana (D45, Tramo 0).** La suite tardaba ~20 min por los tests con datos reales (las 8 campañas de 012). Marca `real` en todo test que lea `data/training/` o `data/validated/` (y en las verificaciones sobre todas las campañas reales); `addopts = "-m 'not real'"` los saca de `make test`; `make test-real` (`pytest -q -m real`) los corre. Un test liviano de una campaña de 009 queda sin marca como lectura real mínima. `test-real` **no** se corre al cerrar este change: no toca el dashboard ni el job. Los tests nuevos de este change (`test_sfn_lote.py`, `test_campaign.py`) son sintéticos y no llevan la marca. Sin cambios a `decisions.md` aquí (D45 ya existe).

## Riesgos / Trade-offs

- **Nombre del error de cuota distinto del esperado** → el Tramo 4 lo confirma antes de depender de él.
- **JSONata del `estado` sin prueba local** → los tests revisan estructura y destinos; el cálculo se prueba con el lote real (`PARCIAL`).
- **Child con `estado` ausente** → la madre cae a `"ERROR"` en vez de fallar.
- **Reintento que dura horas con la madre esperando** → es lo pedido; Standard admite hasta 1 año. `lote-status` muestra dónde está.
- **Se aplica una sola vez** (hija, madre e IAM juntos): los tests y `validate-state-machine-definition` van antes del `apply`; el `plan` se revisa en el Tramo 4.
- **Nombre de ejecución hija repetido** (un id de campaña ya usado en `sinca-campaign`) → la hija falla con `ExecutionAlreadyExists`, cae al `Catch` y queda `ERROR`; `preparar` ya rechaza prefijos existentes.
