Change `lote-campanas`: madre `sinca-lote`, Retry de cuota en `sinca-campaign` y `campaign.py lote`/`lote-status`. Detalle en `design.md`; criterio de cierre en `proposal.md`. Tag al cerrar: `lote-campanas`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test`. Terraform y la CLI en el host con `--profile desareca_dev`. Sin Lambda ni `*FullAccess`. Decisión D44 la escribe el arquitecto al cerrar. El Tramo 0 (D45, `AGENTS.md` → Tests) se agregó con 1.1–1.3 ya hechas: se hace primero y el `make test` de 1.4 corre ya con la suite liviana.

## Tramo 0 — Suite liviana (D45)

- [x] 0.1 Contar los tests **sin ejecutar la suite**: `docker compose run --rm dev pytest --collect-only -q`. Anotar en el traspaso el total. Tiempo de referencia "antes": ~20 min (traspaso de 012); no se vuelve a medir. Borrar `_timing_tmp.py` si es un resto de una medición anterior.
- [x] 0.2 `pyproject.toml`, `[tool.pytest.ini_options]`: registrar el marcador `real` (`markers = ["real: lee datos reales de data/training o data/validated; no corre por defecto"]`) y `addopts = "-m 'not real'"`.
- [x] 0.3 Marcar `@pytest.mark.real` todo test que lea `data/training/` o `data/validated/` (hoy detrás de `skipif` por datos reales: `tests/dashboard/test_data.py`, `test_page_meteo.py`, `test_model_summary.py`, `test_model_episodes.py`, `test_page_resumen.py`, `test_page_smoke.py`, `test_dmd_shap.py`, `tests/train/test_entradas.py`; revisar con `grep` por `data/training`, `data/validated` y `RAIZ / "data"` que no quede otro). Incluye las verificaciones sobre las 8 campañas reales. Conservar el `skipif` existente. No marcar tests sintéticos.
- [x] 0.4 Dejar **sin marca** `real` un solo test liviano sobre una campaña de 009 (`dmd-sin-pesos-20261129-0125`, con `skipif` si falta en `data/training/`): el más rápido de los que hoy cargan esa campaña (smoke de una página o carga de la campaña; < 30 s), para que `make test` conserve una lectura real mínima. Anotar cuál y su tiempo.
- [x] 0.5 `Makefile`: target `test-real` (`docker compose run --rm dev pytest -q -m real`) y agregarlo a `.PHONY`. `make test` no cambia.
- [x] 0.6 `make test` en verde y **< 3 min** (se mide solo esta corrida). Comprobar que no se perdió ningún test con `--collect-only -q`: `-m real` + `-m "not real"` = el total de 0.1. No se corre `test-real` (este change no toca el dashboard ni el job). Anotar en el traspaso el tiempo, el conteo de cada grupo y la referencia de ~20 min. Si pasa de 3 min, marcar `real` solo tests que lean datos reales; si no alcanza, detenerse (caso 2).

> Traspaso: Tramo 0 hecho. Total 730 tests: 32 `real` + 698 `not real`. `make test` = 698 passed en 134,7 s (pared 150 s), antes ~20 min. Test real mínimo sin marca: `test_suma_con_datos_reales[dmd-sin-pesos-20261129-0125]` (~27 s). Sigue el Tramo 1: 1.4 (fmt/validate y `make test`).

## Tramo 1 — Retry de cuota y salida con resumen en `sinca-campaign`

- [x] 1.1 `infra/sfn/campaign.asl.json.tftpl` (design 2): en `OnDemand` y `Spot`, `Retry` nuevo **antes** del actual: `SageMaker.ResourceLimitExceededException`, `IntervalSeconds` 300, `BackoffRate` 1.5, `MaxDelaySeconds` 1800, `MaxAttempts` 20. El `Retry` actual no cambia.
- [x] 1.2 `EscribirResumen` con `"ResultPath": "$.s3"`: la salida de la ejecución conserva `resumen`. El `Body` y el archivo no cambian.
- [x] 1.3 Ampliar `tests/test_sfn_campaign.py`: ambos `Task` traen el Retry de cuota con esos valores y antes del genérico; `EscribirResumen` tiene `ResultPath` `$.s3`; los destinos y el resto de los tests siguen igual.
- [x] 1.4 `terraform fmt -check` y `validate` (host, `infra/`). `make test` en verde.

> Traspaso: Tramo 1 hecho. `terraform fmt -check` y `validate` OK; `pytest -q` = 698 passed, 32 deselected, 135,6 s. Retry de cuota en `OnDemand`/`Spot`, `EscribirResumen` con `ResultPath $.s3` y tests de plantilla en verde. Sigue el Tramo 2 (madre `sinca-lote` e IAM, sin aplicar).

## Tramo 2 — Madre `sinca-lote` e IAM (solo escritura, sin aplicar)

- [x] 2.1 `infra/sfn/lote.asl.json.tftpl` (design 1): `Map` sobre `$.campanas` con `MaxConcurrencyPath` `$.concurrencia`; `startExecution.sync:2` con `StateMachineArn`, `Name.$` = `$.campana`, `Input.$` y `AWS_STEP_FUNCTIONS_STARTED_BY_EXECUTION_ID.$`; `ResultPath` `$.hija`; `Catch` `States.ALL` → registro `ERROR`; éxito → registro con `estado` = `hija.Output.resumen.estado` (JSONata; si falta, `"ERROR"`). `Pass` JSONata con el `estado` del lote (`COMPLETA` / `PARCIAL` / `FALLIDA`) y `putObject` de `lotes/<lote>/resumen.json` con una sola codificación (`$string`).
- [x] 2.2 `infra/lote.tf` (design 6): rol `sinca-lote` con los permisos del design (sin SageMaker, sin `*FullAccess`) y `aws_sfn_state_machine` `sinca-lote` (Standard) que recibe el ARN de `sinca-campaign` y el bucket.
- [x] 2.3 `infra/iam-local.tf`: `StartExecution` de `sinca-lote` y `DescribeExecution` de `execution:sinca-lote:*`. El resto no cambia; sin `StopExecution`.
- [x] 2.4 `tests/test_sfn_lote.py` (como `test_sfn_campaign.py`): la plantilla carga; destinos existentes; `MaxConcurrencyPath`; recurso `startExecution.sync:2`; `Catch` a un registro con `estado` `ERROR`; la clave de `resumen.json` es `lotes/…`.
- [x] 2.5 `terraform fmt`, `validate` y `plan` (host). Revisar: `StartExecution` solo sobre `sinca-campaign` en el rol de la madre, S3 solo `lotes/*/resumen.json`, sin `*FullAccess`. Validar ambas definiciones renderizadas con `aws stepfunctions validate-state-machine-definition --profile desareca_dev` (solo lectura). Pegar el resumen del plan en el traspaso. `make test` en verde.

> Traspaso: Tramo 2 hecho (sin aplicar). Plan: 3 altas (rol, política y state machine `sinca-lote`), 2 cambios (`sinca-campaign` y política de `sinca-local`), 0 bajas. `validate` y `validate-state-machine-definition` OK en ambas; `pytest -q` = 704 passed, 32 deselected, 136 s. Sigue el Tramo 3 (`campaign.py lote` y `lote-status`).

## Tramo 3 — `campaign.py lote` y `lote-status`

- [x] 3.1 Extraer `preparar(spec_path, image_tag, store, now)` de `start` (design 4): sube `campaign.json` y `partition.parquet` y devuelve `{campana, image_tag, corridas}`. `start` la usa y no cambia; los tests actuales siguen en verde sin tocarlos.
- [x] 3.2 `lote(specs, image_tag, concurrencia=1, nombre="lote", …)`: valida todo antes de subir (concurrencia entero ≥ 1, specs legibles, nombres de spec no repetidos, ids y jobs válidos, `lotes/<lote>/` libre); prepara cada campaña; sube `lotes/<lote>/lote.json`; inicia `sinca-lote` con `name = <lote>` y la entrada `{lote, concurrencia, campanas}`; vuelve sin esperar.
- [x] 3.3 CLI: `lote <spec>... --image-tag T [--concurrencia N] [--nombre X]`. Imprime el id del lote, las campañas y la ejecución.
- [x] 3.4 `lote-status <lote>` (design 5): lee `lote.json`, `describe_execution` de `sinca-lote:<lote>`, `status` por campaña (`en_espera` si su ejecución aún no existe) y el `resumen.json` del lote si existe. CLI.
- [x] 3.5 Tests con fakes (como `tests/test_campaign.py`): lote de 3 sube todo e inicia una ejecución; entrada de la madre con `concurrencia` 1 por defecto; spec inválida o nombre repetido no sube nada; `lotes/<lote>/` repetido falla; `lote-status` con una campaña en cola. `make test` en verde.

> Traspaso: Tramo 3 hecho. `preparar` extraído de `start` (tests de `start` intactos); `lote` valida todo antes de subir, sube `lote.json` y lanza `sinca-lote` sin esperar; `lote-status` marca `en_espera` y muestra el resumen. 7 tests nuevos; `pytest -q` = 711 passed, 32 deselected, 138 s. Sigue el Tramo 4 (specs de prueba, `[OPERADOR]` de cuota y apply).

## Tramo 4 — Despliegue y prueba del Retry de cuota

- [x] 4.1 Specs de la prueba: `campaigns/lote-a.json` (nombre `lote-a`, persistencia, `series: ["pm25-plc2"]`) y `campaigns/lote-b.json` (nombre `lote-b`, `series: ["pm10-plc2"]`), ambas `ml.m5.large`, on-demand, `max_runtime_s` 1800 como `persistencia-corta.json`. Spec temporal `campaigns/retry-cuota.json` (nombre `retry-cuota`, persistencia, 1 serie, `max_runtime_s` 120) con la instancia que el operador confirme sin cuota (placeholder `ml.p3.2xlarge`). Commit.
- [x] 4.2 [OPERADOR] Confirmar la instancia de la prueba de cuota: debe tener cuota 0 para *training job usage*. Si la cuota fuera mayor que 0, el job se crearía y costaría; en ese caso elegir otra. Pasar el tipo elegido:
  ```powershell
  aws service-quotas list-service-quotas --service-code sagemaker --profile desareca_dev --region us-east-1 --query "Quotas[?contains(QuotaName,'training job usage')&&contains(QuotaName,'ml.p3.2xlarge')].[QuotaName,Value]" --output table
  ```
- [x] 4.3 [OPERADOR] Revisar el plan (altas: rol, política y state machine `sinca-lote`; cambios: `sinca-campaign` y la política de `sinca-local`) y aplicar. Confirmar al terminar:
  ```powershell
  cd infra; terraform plan; terraform apply
  ```
- [x] 4.4 Con la instancia confirmada, dejar `campaigns/retry-cuota.json` lista y obtener el último tag de imagen de ECR para las pruebas (el job no cambia: sin build ni push):
  ```powershell
  aws ecr describe-images --repository-name sinca-train --profile desareca_dev --region us-east-1 --query "sort_by(imageDetails,&imagePushedAt)[-1].imageTags" --output text
  ```
- [x] 4.5 [OPERADOR] Lanzar la campaña de cuota, esperar ~6 min, pegar el timestamp y el error de cada `TaskFailed` del historial y detener la ejecución (`<tag>` = el tag anterior; `<ejecucion>` = el ARN impreso):
  ```powershell
  docker compose run --rm dev python scripts/campaign.py start campaigns/retry-cuota.json --image-tag <tag>
  aws stepfunctions get-execution-history --execution-arn <ejecucion> --profile desareca_dev --region us-east-1 --query "events[?type=='TaskFailed'].[timestamp,taskFailedEventDetails.error]" --output text
  aws stepfunctions stop-execution --execution-arn <ejecucion> --profile desareca_dev --region us-east-1
  ```
  El historial no trae eventos `Retry` ni `Wait`: cada intento aparece como un `TaskFailed`. Se confirma con **2 `TaskFailed` separados ~300 s**, ambos con `SageMaker.ResourceLimitExceededException` (el 3.º vendría ~450 s después; la ejecución sigue `RUNNING` hasta detenerla). Si el nombre del error es otro, el implementador lo corrige en la plantilla (1.1), con test, y el operador vuelve a aplicar y repetir.
- [x] 4.6 Anotar en el traspaso: el error, los timestamps de los `TaskFailed` y el **id de la campaña `retry-cuota`** (se descarta en el Tramo 6). `make test` en verde.

> Traspaso: Tramo 4 hecho. Retry de cuota confirmado con `ml.p3dn.24xlarge` (cuota 0; `ml.p3.2xlarge` no tiene cuota de *training job usage*): 2 `TaskFailed` con `SageMaker.ResourceLimitExceededException` a las 23:41:38 y 23:46:38 (~300 s). Ejecución detenida; campaña `retry-cuota-20261204-2341` (descartar en Tramo 6). Tag ECR `dbb070c46833`; `pytest -q` = 711 passed, 32 deselected, 138,6 s. Sigue el Tramo 5 (lote).

## Tramo 5 — Prueba del lote y cierre

- [x] 5.1 [OPERADOR] Lanzar el lote con concurrencia 1 (el orden de la lista es el de ejecución; `<tag>` = el de 4.4). Confirmar y pasar el id del lote impreso. El comando debe volver sin esperar:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/lote-a.json campaigns/lote-b.json campaigns/fallo-total.json --image-tag <tag> --concurrencia 1
  ```
- [x] 5.2 Seguir con `lote-status <lote>` hasta que la madre termine (criterios 1 y 3):
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  ```
- [x] 5.3 Verificar (criterio 2): con `describe_training_job` (`sinca-local` puede), `CreationTime` del job de `lote-b` ≥ `TrainingEndTime` del de `lote-a`. Verificar (criterio 3): `lotes/<lote>/resumen.json` se lee con `json.loads` como objeto; `lote-a` y `lote-b` `COMPLETA`, `fallo-total` `FALLIDA`, `estado` `PARCIAL`. Anotar los tiempos, los estados y los 3 ids de campaña en el traspaso.

> Traspaso: Tramo 5 hecho. `lote-20261205-0009` (tag `dbb070c46833`): madre `SUCCEEDED`/`PARCIAL`; criterio 2 OK (`lote-b` creado 00:12:33,659 ≥ fin de `lote-a` 00:12:29,145); resumen `json.loads` = dict con `COMPLETA`/`COMPLETA`/`FALLIDA`. Ids: `lote-a-20261205-0009`, `lote-b-20261205-0009`, `fallo-total-20261205-0010`. `pytest -q` = 711 passed, 32 deselected, 129,8 s. Sigue el Tramo 6: además de las 4 de 6.1, hay 6 campañas de los lotes fallidos (2 fixes) a descartar: `lote-a-20261204-2351`, `lote-b-20261204-2352`, `fallo-total-20261204-2352`, `lote-a-20261204-2355`, `lote-b-20261204-2356`, `fallo-total-20261204-2356`.

## Tramo 6 — Descartes y cierre

- [x] 6.1 [OPERADOR] Descartar las 4 campañas de prueba (D24: solo escribe `descartes.json` en S3, no borra nada; `retry-cuota` es el id anotado en 4.6 y los otros 3 los de 5.3). Confirmar al terminar:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py descartar <retry-cuota> --motivo "prueba de Retry de cuota (lote-campanas)"
  docker compose run --rm dev python scripts/campaign.py descartar <lote-a> --motivo "prueba del lote (lote-campanas)"
  docker compose run --rm dev python scripts/campaign.py descartar <lote-b> --motivo "prueba del lote (lote-campanas)"
  docker compose run --rm dev python scripts/campaign.py descartar <fallo-total> --motivo "prueba del lote (lote-campanas)"
  ```
- [x] 6.2 Quitar `campaigns/retry-cuota.json` del repo (después del descarte). Commit.
- [x] 6.3 Verificar el criterio de cierre completo y anotarlo en el traspaso: (1) `lote` volvió sin esperar y dejó `lote.json`, 3 `campaign.json` y la madre `RUNNING`; (2) secuencia entre `lote-a` y `lote-b`; (3) resumen del lote; (4) error de cuota visto en 4.5 con 2 `TaskFailed` ~300 s aparte; (5) `make test` en verde, sin Lambda ni `*FullAccess`; (6) `make test` < 3 min, `test-real` existente y conteo `real` + `not real` = total (Tramo 0). Las campañas del lote no se importan a MLflow.
- [x] 6.4 [OPERADOR] Confirmar el cierre (confirmado).
- [x] 6.5 `/opsx-archive` y tag `lote-campanas`. El arquitecto revisa las notas y escribe D44 en `decisions.md`, ajusta §3, §4 y D9, y actualiza `README.md`.

> Traspaso: Tramo 6 hecho salvo 6.4 y 6.5. 10 descartes con `descartes.json` en S3 (4 de la prueba + 6 de lotes fallidos); `campaigns/retry-cuota.json` quitado. Cierre: (1) `lote.json` 955 B y 3 `campaign.json` en S3, madre `RUNNING` al lanzar; (2) `lote-b` creado 00:12:33 ≥ fin de `lote-a` 00:12:29; (3) `resumen.json` = `COMPLETA`/`COMPLETA`/`FALLIDA`, `PARCIAL`; (4) 2 `TaskFailed` `SageMaker.ResourceLimitExceededException` a las 23:41:38 y 23:46:38.
(5) sin Lambda ni `*FullAccess` en `infra/`; (6) `pytest -q` = 711 passed, 32 deselected (743 total), 126,3 s (pared 141 s); `test-real` en `Makefile`. Campañas del lote no importadas a MLflow. Falta 6.4 [OPERADOR] y 6.5 (archivo y tag).

## Notas de implementación

- El smoke `test_cada_pagina_renderiza` no lleva `real`: el `conftest` autouse del dashboard apunta `SINCA_DATA_DIR` al fixture sintético.
- Tramo 4: `ml.p3.2xlarge` no aparece con cuota de *training job usage* en la cuenta; la prueba usó `ml.p3dn.24xlarge` (cuota 0 explícita).
- Tramo 5: la primera madre falló con `States.Runtime` ("The field AWS_STEP_FUNCTIONS_STARTED_BY_EXECUTION_ID is not supported"): `.sync:2` no lo admite. Se quitó de `Parameters` y el test fija los 3 campos. Lote `lote-20261204-2351` fallido (sin hijos); campañas `lote-a-20261204-2351`, `lote-b-20261204-2352` y `fallo-total-20261204-2352` quedaron preparadas sin ejecución (descartar al cerrar).
- Tramo 5: `lote-20261204-2355` terminó `PARCIAL`; criterio 2 OK (`lote-b` `CreationTime` 23:58:58 ≥ `lote-a` `TrainingEndTime` 23:58:54). El `Body` con `$string(...)` quedó doble codificado (`json.loads` devuelve `str`, mismo defecto que D26): se pasa el objeto `{% $states.input %}`. Falta aplicar y repetir el lote para el criterio 3.
