## Tramo 1 - Partición, métricas y persistencia (funciones puras)

- [x] 1.1 Crear `src/sinca/train/partition.py` (design 2): ventanas mensuales 2023-01 → 2025-12 con train de 24 meses y corte de 24 h, test, ajuste del test, tramo `ref` y `partition_table()` (75 filas). Tests: primera ventana, 36 ventanas, sin fuga (`t + 24 h` ≤ inicio de valid), fin del ajuste del test, `ref` dentro del test.
- [x] 1.2 Crear `src/sinca/train/metrics.py` (design 4): `rmse`, `rmse_pond`, `mae`, `sesgo` con registro extensible; umbral desde `ingest.icap`. Test con el caso del spec (MP2.5, real `[10, 200]`, predicho `[10, 100]`).
- [x] 1.3 Crear `src/sinca/train/persistence.py` (design 3): predicho = promedio de `t−23 … t` sobre grilla horaria con 24 h completas. Tests: predicción completa y hueco (sin predicción).
- [x] 1.4 Correr `make test`.

> Traspaso: Tramo 1 listo: `partition.py` (75 filas, ventanas y corte de 24 h), `metrics.py` (registro, umbral desde `ingest.icap`) y `persistence.py` (ventana de 24 h completas), con 12 tests nuevos en `tests/train/`. Tests completos en verde (172). Host sin `make`: se usó `docker compose run --rm dev pytest -q`. Sigue el Tramo 2 (config, data, runner y prueba local con `pm25-plc2`).

## Tramo 2 - Runner local

- [x] 2.1 Crear `src/sinca/train/config.py`: carga de `campaign.json`, config de una corrida, slugs de serie (D18) y validación (modelo o serie inexistente, mensaje con el campo). Registro de modelos con `persistencia`.
- [x] 2.2 Crear `src/sinca/train/data.py`: lee `validated/` (sinca de la estación, open_meteo, feriados) desde un `Store` y arma las features de la serie con `build_features`.
- [x] 2.3 Crear `src/sinca/train/runner.py` y `__main__.py` (`--data`, `--out`, `--campaign`, `--run`): evalúa 36 ventanas (train y valid), test y `ref`; escribe `params.json` (con SHA), `metrics.json` (filas y conteo de filas evaluadas) y `predictions.parquet` (valid y test). Validar la config antes de leer datos.
- [x] 2.4 Tests de integración con datos sintéticos (fixtures de `tests/features`): salida completa, modelo inexistente falla sin escribir `metrics.json`.
- [x] 2.5 Correr el runner sobre `data/` con `pm25-plc2` (salida local) y anotar en el traspaso el RMSE ponderado del test y del tramo `ref`. Correr `make test`.

> Traspaso: Tramo 2 listo: `config.py` (slugs D18, registro de modelos y validación que nombra el campo), `data.py` (validated → features) y `runner.py`/`__main__.py`; 183 tests en verde. Corrida local `pm25-plc2` en `data/training/local-20261127/`: `rmse_pond` test 30.06 y tramo `ref` 32.31 (31.09 es la referencia de la campaña de 6 series). Sigue el Tramo 3 (extra `train`, adaptador SageMaker, imagen y `campaign.py build`).

## Tramo 3 - Imagen y `campaign.py build`

- [x] 3.1 Agregar el extra `train` a `pyproject.toml` (pandas, numpy, pyarrow, boto3, tzdata; sin pandera ni requests).
- [x] 3.2 Crear `src/sinca/train/sagemaker.py` (design 7): lee `hyperparameters.json` (valores codificados como JSON), corre el runner, escribe `/opt/ml/output/failure` y sale con código ≠ 0 si falla. Tests con rutas temporales.
- [x] 3.3 Crear `docker/train.Dockerfile` (`ARG GIT_SHA`, extra `train`, `ENTRYPOINT` del adaptador) y el target `train-smoke` del `Makefile`: construye y corre la imagen sobre `data/` con un `hyperparameters.json` de prueba y salida local.
- [x] 3.4 Crear `scripts/campaign.py build` (solo librería estándar): falla con árbol sucio, construye `sinca-train:<SHA12>` con `GIT_SHA` e imprime los comandos de push. Test del árbol sucio.
- [x] 3.5 Correr `make train-smoke` (debe terminar con código 0 y dejar la salida de una serie) y `make test`.

> Traspaso: Tramo 3 listo: extra `train`; `sagemaker.py` (hiperparámetros JSON, raíz derivada de `campaign_uri`, `failure` + exit 1); `docker/train.Dockerfile` con `GIT_SHA` y `make train-smoke`; `campaign.py build` (árbol sucio falla, imprime el push). 192 tests en verde. Host sin `make`: se corrieron los mismos comandos docker; la imagen terminó 0 y dejó `data/training/smoke/pm25-plc2/` (`sha` 9441eddb18b9), y una config inválida salió 1 con `/opt/ml/output/failure`. Sigue el Tramo 4 (Terraform: state machine, IAM y logs).

## Tramo 4 - Terraform: state machine, IAM y logs

- [x] 4.1 Crear `infra/sfn/campaign.asl.json.tftpl` (design 10): `Map` (`MaxConcurrency` 6), `Choice` por `spot`, `createTrainingJob.sync` on-demand y spot, `Catch` a `FAILED`, y `putObject` de `resumen.json`. El URI del repo ECR viene de Terraform.
- [x] 4.2 Crear `infra/campaign.tf`: rol de la state machine (permisos del design 10), `aws_sfn_state_machine` `sinca-campaign` (Standard) y el log group `/aws/sagemaker/TrainingJobs` con retención de 30 días.
- [x] 4.3 Ajustar `infra/iam-local.tf` (design 11): quitar `CreateTrainingJob`, `AddTags` y `iam:PassRole`; agregar `StartExecution` y `DescribeExecution` sobre la state machine.
- [x] 4.4 Correr `terraform fmt`, `validate` y `plan` (host). Revisar que no haya `*FullAccess` ni `AdministratorAccess`, que `iam:PassRole` apunte solo a `sinca-training` y que S3 del rol de la state machine sea solo `training/*/resumen.json`. Validar la definición renderizada con `aws stepfunctions validate-state-machine-definition --profile desareca_dev` (solo lectura) y pegar el resumen del plan en el traspaso.
- [x] 4.5 Correr `make test`.

> Traspaso: Tramo 4 listo: `infra/sfn/campaign.asl.json.tftpl` (Map de 6, Choice spot, on-demand y spot `.sync`, Catch por corrida a `FAILED`, `resumen.json`), `infra/campaign.tf` (rol `sinca-campaign`, state machine y log group de 30 días) y `sinca-local` sin crear jobs ni `PassRole`. `fmt`/`validate` OK, `plan`: 4 altas y 1 cambio (política de `sinca-local`), sin `*FullAccess`; `validate-state-machine-definition` = `OK`. 192 tests en verde. Sigue el Tramo 5 (`campaign.py start`/`status`); la entrada de la ejecución es `{campana, image_tag, corridas:[{run, instancia, spot, max_runtime_s}]}`.

## Tramo 5 - `campaign.py start` y `status`

- [x] 5.1 Crear `campaigns/persistencia.json` (6 series, `persistencia`, on-demand, `max_runtime_s` 1800) y `campaigns/fallo.json` (2 corridas explícitas: `pm25-plc2` con `persistencia` y `pm10-plc2` con modelo `inexistente`).
- [x] 5.2 Agregar `start` a `scripts/campaign.py` (design 9): id con fecha y hora, validación de largo y caracteres, rechazo de prefijo existente, `campaign.json` (con último timestamp y filas por serie), `partition.parquet` e inicio de la ejecución (ARN armado con `sts`). Tests con `Store` local y clientes falsos.
- [x] 5.3 Agregar `status` a `scripts/campaign.py`: estado de la ejecución y de cada Training Job. Tests con clientes falsos.
- [x] 5.4 Correr `make test`.

> Traspaso: Tramo 5 listo: `campaigns/persistencia.json` y `fallo.json`; `campaign.py start` (id `<nombre>-<yyyymmdd>-<hhmm>`, rechazo de prefijo, `campaign.json` con `validated` por serie, `partition.parquet` y ejecución) y `status` (ejecución y jobs, `no_iniciado` si aún no existe). 202 tests en verde (host sin `make`: `docker compose run --rm dev pytest -q`). Sigue el Tramo 6 (`aggregate.py`, `ICAP_zona`, `import_run.py`).

## Tramo 6 - `import_run.py`, resúmenes e `ICAP_zona`

- [x] 6.1 Crear `src/sinca/train/aggregate.py` (design 5): resúmenes por serie (`media`/`sd`), por ventana y de campaña (`_campana`), solo con las 6 series; salida en tabla larga de `metricas.parquet`. Tests con métricas sintéticas, incluido el caso de corrida faltante.
- [x] 6.2 Agregar a `aggregate.py` el `ICAP_zona` (design 6): `rmse` horario, y `recall` y `precision` de episodios por día (fila de las 23:00 locales). Tests con casos conocidos (acierto, falso positivo, falso negativo, denominador 0).
- [x] 6.3 Agregar `mlflow==3.1.0` al extra `dev` y reconstruir la imagen (`make build`).
- [x] 6.4 Crear `scripts/import_run.py` (design 12): baja la campaña a `data/training/<campaña>/`, calcula y sube `metricas.parquet` (sin sobrescribir; `--forzar` si difiere), y registra experimento, runs por serie y `_campaña` con el tag `sinca.run_key`; runs `FAILED` desde `resumen.json`. Tests sobre un almacén MLflow en carpeta temporal: idempotencia (dos imports, mismos runs) y corrida fallida.
- [x] 6.5 Correr `make test`.

> Traspaso: Tramo 6 listo: `aggregate.py` (filas base, `media`/`sd` por serie, `_campana` y `ICAP_zona` con rmse y episodios por dia) y `import_run.py` (baja de S3, `metricas.parquet` sin sobrescribir salvo `--forzar`, MLflow idempotente por `sinca.run_key`, runs `FAILED` desde `resumen.json`); `mlflow==3.1.0` en dev. 217 tests en verde (host sin `make`: `docker compose run --rm dev pytest -q`); prueba sobre `data/training/smoke` (1 serie): 316 filas y `_campana` con `incompleta`. Sigue el Tramo 7, casi todo `[OPERADOR]`.

## Tramo 7 - Ejecución en AWS y cierre

- [x] 7.1 [OPERADOR] Aplicar la infraestructura. Confirmar al terminar:
  ```powershell
  cd infra; terraform apply
  ```
- [x] 7.2 Construir la imagen y anotar el tag impreso (`2c996d41ab1d`):
  ```powershell
  python scripts/campaign.py build
  ```
- [x] 7.3 [OPERADOR] Empujar la imagen. Confirmar al terminar:
  ```powershell
  $repo = terraform -chdir=infra output -raw ecr_train_url
  aws ecr get-login-password --region us-east-1 --profile desareca_dev | docker login --username AWS --password-stdin $repo.Split('/')[0]
  docker tag sinca-train:<sha> "${repo}:<sha>"
  docker push "${repo}:<sha>"
  ```
- [x] 7.4 [OPERADOR] Lanzar la campaña de fallo (2 jobs). Confirmar y pasar el id de campaña impreso:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py start campaigns/fallo.json --image-tag <sha>
  ```
  Luego verificar con `status` y `resumen.json` (criterio 4): la corrida válida `SUCCEEDED`, la inválida `FAILED`, ejecución terminada.
- [x] 7.5 [OPERADOR] Lanzar la campaña de persistencia (6 jobs). Confirmar y pasar el id impreso:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py start campaigns/persistencia.json --image-tag <sha>
  ```
  Verificar con `status` que termina sola con 6 `SUCCEEDED` (criterio 1).
- [x] 7.6 [OPERADOR] Importar a MLflow la campaña de persistencia y repetir el comando (el primero escribe `metricas.parquet` en S3). Confirmar al terminar:
  ```powershell
  docker compose up -d mlflow
  docker compose run --rm dev python scripts/import_run.py <campaña>
  docker compose run --rm dev python scripts/import_run.py <campaña>
  ```
  Importar también la campaña de fallo. Verificar 7 runs sin duplicar (criterio 2).
- [x] 7.7 Verificar el criterio de cierre completo y anotar en el traspaso: ejecución terminada sola, runs en MLflow sin duplicar, `metricas.parquet` con ventanas, agregado, test, `ref` e `icap_zona`, cifra de `rmse_pond` promedio del tramo `ref` (referencia informativa: 31.09) y causa si difiere, y la campaña de fallo en `resumen.json`.

> Traspaso: Tramo 7 cerrado. `persistencia-20261127-2232` (imagen `2c996d41ab1d`) terminó sola con 6 `SUCCEEDED`; `fallo-20261127-2210` dejó la válida `SUCCEEDED` y la inválida `FAILED` en `resumen.json`; MLflow con 7 runs y el segundo import sin duplicar (fallo: 3, la inválida `FAILED`). `metricas.parquet` (2242 filas) trae `train`/`valid`/`test`/`ref`, `_campana` e `icap_zona`; `rmse_pond` promedio del `ref` = 26.62.
> Causa de la referencia 31.09: no es persistencia, es el DMD GRU s0 en test con filas comunes; la persistencia del ref da 27.14 (media simple test) y la nuestra 26.62 por diferencias de filas (11 289 vs 10 319). Detalle en `EXPERIMENT-LOG.md`.
> Defectos corregidos: `ResultPath: $.job` y reintento de throttling en la state machine; `import_run.py` desenvuelve el `resumen.json` escapado. 218 tests en verde. Listo para archivar.

## Notas de implementación

- El runner predice la serie completa una vez y recorta cada tramo (la persistencia no ajusta). En 006 el ajuste por ventana deberá ocurrir dentro del modelo.
- Sin `partition.parquet` en la campaña (prueba local) el runner usa `partition_table()` y lo anota en `params.json` (`particion.origen = generada`); el job nunca lo necesita.
- `tests/features/conftest.py` pasó a `tests/conftest.py` para compartir las fixtures con `tests/train`.
- Host sin `make`: los tests se corren con `docker compose run --rm dev pytest -q`.
- `sagemaker.py` deriva la raíz de `validated/` de `campaign_uri` (`<raíz>/training/<campaña>`); `make train-smoke` la prueba con `/app/data` y la campaña `smoke` en `data/training/smoke/` (gitignored).
- La definición arma `campaign_uri` (`s3://<bucket>/training/<campaña>`) y el prefijo `_sagemaker/` desde el bucket de Terraform; la ejecución solo recibe `campana`, `image_tag` y `corridas`.
- `causa` del resumen se corta en el primer salto de línea: JSONPath no tiene truncado por longitud. `error` va sin recortar.
- `campaign.py`: los imports de `sinca` y `boto3` son diferidos para que `build` siga corriendo en el host sin dependencias. `start` no valida modelo ni serie (lo hace el job, para que la campaña de fallo pruebe el circuito real); guarda `validated` por serie (`ultimo`, `filas`) y `sha` = `image_tag`.
- `metricas.parquet` usa nombres ASCII (`campana`, `metrica`; el spec los acentúa) por consistencia con el resto del código.
- En `_campana`, `test` y `ref` van como `ventana = media` (promedio de las 6 series); en los agregados `n` es la cantidad de valores promediados, no las filas evaluadas. Las filas base conservan el `n` del run.
- `import_run.py` compara `metricas.parquet` sin exigir dtypes; si la agregación cambia, el re-import falla y pide `--forzar` (operador). `mlflow` corre con `MLFLOW_TRACKING_URI` y los tests usan un file store en carpeta temporal.
- La definición de la state machine necesitó `ResultPath: $.job` en las tareas `createTrainingJob.sync`: sin eso el resultado del job reemplaza la entrada y `CorridaOk` no veía `$.corrida.run` (la primera campaña de fallo terminó en `States.Runtime`).
- `aws-sdk:s3:putObject` escribe el `Body` como string JSON escapado, así que `resumen.json` queda doblemente codificado; `import_run.py` lo desenvuelve al leer.
- Con 6 `CreateTrainingJob` a la vez SageMaker responde `Rate exceeded` como `SageMaker.AmazonSageMakerException`; la definición reintenta ese error y `SageMaker.ThrottlingException` (4 intentos, espera 10 s con duplicación). Una corrida que nunca creó el job figura `no_iniciado` en `status`.

