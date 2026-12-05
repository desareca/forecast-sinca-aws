Change `lote-campanas`: madre `sinca-lote`, Retry de cuota en `sinca-campaign` y `campaign.py lote`/`lote-status`. Detalle en `design.md`; criterio de cierre en `proposal.md`. Tag al cerrar: `lote-campanas`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test`. Terraform y la CLI en el host con `--profile desareca_dev`. Sin Lambda ni `*FullAccess`. Decisión D44 la escribe el arquitecto al cerrar.

## Tramo 1 — Retry de cuota y salida con resumen en `sinca-campaign`

- [ ] 1.1 `infra/sfn/campaign.asl.json.tftpl` (design 2): en `OnDemand` y `Spot`, `Retry` nuevo **antes** del actual: `SageMaker.ResourceLimitExceededException`, `IntervalSeconds` 300, `BackoffRate` 1.5, `MaxDelaySeconds` 1800, `MaxAttempts` 20. El `Retry` actual no cambia.
- [ ] 1.2 `EscribirResumen` con `"ResultPath": "$.s3"`: la salida de la ejecución conserva `resumen`. El `Body` y el archivo no cambian.
- [ ] 1.3 Ampliar `tests/test_sfn_campaign.py`: ambos `Task` traen el Retry de cuota con esos valores y antes del genérico; `EscribirResumen` tiene `ResultPath` `$.s3`; los destinos y el resto de los tests siguen igual.
- [ ] 1.4 `terraform fmt -check` y `validate` (host, `infra/`). `make test` en verde.

> Traspaso:

## Tramo 2 — Madre `sinca-lote` e IAM (solo escritura, sin aplicar)

- [ ] 2.1 `infra/sfn/lote.asl.json.tftpl` (design 1): `Map` sobre `$.campanas` con `MaxConcurrencyPath` `$.concurrencia`; `startExecution.sync:2` con `StateMachineArn`, `Name.$` = `$.campana`, `Input.$` y `AWS_STEP_FUNCTIONS_STARTED_BY_EXECUTION_ID.$`; `ResultPath` `$.hija`; `Catch` `States.ALL` → registro `ERROR`; éxito → registro con `estado` = `hija.Output.resumen.estado` (JSONata; si falta, `"ERROR"`). `Pass` JSONata con el `estado` del lote (`COMPLETA` / `PARCIAL` / `FALLIDA`) y `putObject` de `lotes/<lote>/resumen.json` con una sola codificación (`$string`).
- [ ] 2.2 `infra/lote.tf` (design 6): rol `sinca-lote` con los permisos del design (sin SageMaker, sin `*FullAccess`) y `aws_sfn_state_machine` `sinca-lote` (Standard) que recibe el ARN de `sinca-campaign` y el bucket.
- [ ] 2.3 `infra/iam-local.tf`: `StartExecution` de `sinca-lote` y `DescribeExecution` de `execution:sinca-lote:*`. El resto no cambia; sin `StopExecution`.
- [ ] 2.4 `tests/test_sfn_lote.py` (como `test_sfn_campaign.py`): la plantilla carga; destinos existentes; `MaxConcurrencyPath`; recurso `startExecution.sync:2`; `Catch` a un registro con `estado` `ERROR`; la clave de `resumen.json` es `lotes/…`.
- [ ] 2.5 `terraform fmt`, `validate` y `plan` (host). Revisar: `StartExecution` solo sobre `sinca-campaign` en el rol de la madre, S3 solo `lotes/*/resumen.json`, sin `*FullAccess`. Validar ambas definiciones renderizadas con `aws stepfunctions validate-state-machine-definition --profile desareca_dev` (solo lectura). Pegar el resumen del plan en el traspaso. `make test` en verde.

> Traspaso:

## Tramo 3 — `campaign.py lote` y `lote-status`

- [ ] 3.1 Extraer `preparar(spec_path, image_tag, store, now)` de `start` (design 4): sube `campaign.json` y `partition.parquet` y devuelve `{campana, image_tag, corridas}`. `start` la usa y no cambia; los tests actuales siguen en verde sin tocarlos.
- [ ] 3.2 `lote(specs, image_tag, concurrencia=1, nombre="lote", …)`: valida todo antes de subir (concurrencia entero ≥ 1, specs legibles, nombres de spec no repetidos, ids y jobs válidos, `lotes/<lote>/` libre); prepara cada campaña; sube `lotes/<lote>/lote.json`; inicia `sinca-lote` con `name = <lote>` y la entrada `{lote, concurrencia, campanas}`; vuelve sin esperar.
- [ ] 3.3 CLI: `lote <spec>... --image-tag T [--concurrencia N] [--nombre X]`. Imprime el id del lote, las campañas y la ejecución.
- [ ] 3.4 `lote-status <lote>` (design 5): lee `lote.json`, `describe_execution` de `sinca-lote:<lote>`, `status` por campaña (`en_espera` si su ejecución aún no existe) y el `resumen.json` del lote si existe. CLI.
- [ ] 3.5 Tests con fakes (como `tests/test_campaign.py`): lote de 3 sube todo e inicia una ejecución; entrada de la madre con `concurrencia` 1 por defecto; spec inválida o nombre repetido no sube nada; `lotes/<lote>/` repetido falla; `lote-status` con una campaña en cola. `make test` en verde.

> Traspaso:

## Tramo 4 — Despliegue y prueba del Retry de cuota

- [ ] 4.1 Specs de la prueba: `campaigns/lote-a.json` (nombre `lote-a`, persistencia, `series: ["pm25-plc2"]`) y `campaigns/lote-b.json` (nombre `lote-b`, `series: ["pm10-plc2"]`), ambas `ml.m5.large`, on-demand, `max_runtime_s` 1800 como `persistencia-corta.json`. Spec temporal `campaigns/retry-cuota.json` (nombre `retry-cuota`, persistencia, 1 serie, `max_runtime_s` 120) con la instancia que el operador confirme sin cuota (placeholder `ml.p3.2xlarge`). Commit.
- [ ] 4.2 [OPERADOR] Confirmar la instancia de la prueba de cuota: debe tener cuota 0 para *training job usage*. Si la cuota fuera mayor que 0, el job se crearía y costaría; en ese caso elegir otra. Pasar el tipo elegido:
  ```powershell
  aws service-quotas list-service-quotas --service-code sagemaker --profile desareca_dev --region us-east-1 --query "Quotas[?contains(QuotaName,'training job usage')&&contains(QuotaName,'ml.p3.2xlarge')].[QuotaName,Value]" --output table
  ```
- [ ] 4.3 [OPERADOR] Revisar el plan (altas: rol, política y state machine `sinca-lote`; cambios: `sinca-campaign` y la política de `sinca-local`) y aplicar. Confirmar al terminar:
  ```powershell
  cd infra; terraform plan; terraform apply
  ```
- [ ] 4.4 Con la instancia confirmada, dejar `campaigns/retry-cuota.json` lista y obtener el último tag de imagen de ECR para las pruebas (el job no cambia: sin build ni push):
  ```powershell
  aws ecr describe-images --repository-name sinca-train --profile desareca_dev --region us-east-1 --query "sort_by(imageDetails,&imagePushedAt)[-1].imageTags" --output text
  ```
- [ ] 4.5 [OPERADOR] Lanzar la campaña de cuota, esperar unos 2 minutos, pegar el error del historial y detener la ejecución (`<tag>` = el tag anterior; `<ejecucion>` = el ARN impreso):
  ```powershell
  docker compose run --rm dev python scripts/campaign.py start campaigns/retry-cuota.json --image-tag <tag>
  aws stepfunctions get-execution-history --execution-arn <ejecucion> --profile desareca_dev --region us-east-1 --query "events[?contains(type,'TaskFailed')||contains(type,'Retry')||contains(type,'Wait')].[type,taskFailedEventDetails.error]" --output text
  aws stepfunctions stop-execution --execution-arn <ejecucion> --profile desareca_dev --region us-east-1
  ```
  Debe verse `TaskFailed` con `SageMaker.ResourceLimitExceededException` y un reintento a los 300 s (la ejecución sigue `RUNNING` hasta detenerla). Si el nombre del error es otro, el implementador lo corrige en la plantilla (1.1), con test, y el operador vuelve a aplicar y repetir.
- [ ] 4.6 Quitar `campaigns/retry-cuota.json` del repo. Anotar en el traspaso el nombre real del error. `make test` en verde.

> Traspaso:

## Tramo 5 — Prueba del lote y cierre

- [ ] 5.1 [OPERADOR] Lanzar el lote con concurrencia 1 (el orden de la lista es el de ejecución; `<tag>` = el de 4.4). Confirmar y pasar el id del lote impreso. El comando debe volver sin esperar:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/lote-a.json campaigns/lote-b.json campaigns/fallo-total.json --image-tag <tag> --concurrencia 1
  ```
- [ ] 5.2 Seguir con `lote-status <lote>` hasta que la madre termine (criterios 1 y 3):
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  ```
- [ ] 5.3 Verificar (criterio 2): con `describe_training_job` (`sinca-local` puede), `CreationTime` del job de `lote-b` ≥ `TrainingEndTime` del de `lote-a`. Verificar (criterio 3): `lotes/<lote>/resumen.json` se lee con `json.loads` como objeto; `lote-a` y `lote-b` `COMPLETA`, `fallo-total` `FALLIDA`, `estado` `PARCIAL`. Anotar los tiempos y estados en el traspaso.
- [ ] 5.4 Verificar el criterio de cierre completo y anotarlo en el traspaso: (1) `lote` volvió sin esperar y dejó `lote.json`, 3 `campaign.json` y la madre `RUNNING`; (2) secuencia entre `lote-a` y `lote-b`; (3) resumen del lote; (4) nombre del error de cuota visto en 4.5; (5) `make test` en verde, sin Lambda ni `*FullAccess`. Las campañas del lote no se importan a MLflow.
- [ ] 5.5 [OPERADOR] Confirmar el cierre.
- [ ] 5.6 `/opsx-archive` y tag `lote-campanas`. El arquitecto revisa las notas y escribe D44 en `decisions.md`, ajusta §3, §4 y D9, y actualiza `README.md`.

> Traspaso:

## Notas de implementación
