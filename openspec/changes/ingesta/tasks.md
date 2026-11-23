## Tramo 1 — Extra `ingest`, config, scrapers e ICAP

- [x] 1.1 Agregar el extra `ingest` a `pyproject.toml` (`pandas>=2.0,<3.0`, `pandera>=0.19,<0.24`, `numpy>=1.26,<3.0`, `requests>=2.31,<3.0`, `boto3>=1.34,<2.0`, `pyarrow>=15.0,<22.0`, `tzdata`). Si las cotas de la referencia no resuelven (por ejemplo, por `awscli`), subirlas y anotarlo en las notas. `docker/dev.Dockerfile` instala `.[dev,ingest]`. Crear `src/sinca/ingest/__init__.py` y `tests/ingest/`. Correr `make build` y `make test` (design 1).
- [x] 1.2 Crear `ingest/config.py` (estaciones, `CAL_VARS`, `MET_VARS`, `VAR_RANGES`, `TARGET_VARS`, URLs, umbrales 5 % / 48 h / 20 %; sin GEC ni bucket por defecto) y `ingest/sinca.py` portado de la referencia con imports relativos (design 1-2). Tests con fixtures y `session` falso: `parse_csv` (decimal con coma, validado/preliminar/no validado, `NA`, encabezado, duplicados), `discover_parameters` (HTML con horarios, diarios, variable desconocida y link repetido) y `scrape_station` (dos variables, un parámetro que falla).
- [x] 1.3 Crear `ingest/open_meteo.py` (parámetro `today`, hora de Santiago) y `ingest/feriados.py`. Tests: corte Archive/Forecast (rango antiguo, reciente y que cruza; sin horas repetidas) y filtro de feriados por `counties` (global, `CL-AR`, otra región).
- [x] 1.4 Crear `ingest/icap.py` portado, sin `add_calendar_features` (design 5). Tests: anclas (MP10 150→100 y 330→500; MP2.5 50→100 y 170→500), clamp 0 y 500, regla de 18 h (17 valores → NaN, 18 → valor) e `icap_zona` (máximo entre estaciones y contaminantes). `make test` en verde.

> Traspaso: Tramo 1 completo con 21 tests en verde (`docker compose run --rm dev pytest -q`). Sigue Tramo 2 (validación y Store). Las cotas del extra `ingest` resolvieron sin cambios; verificado contra SINCA real que `macropath`+`macro` y el corte Archive/Forecast son como los porta el código.

## Tramo 2 — Validación y Store

- [x] 2.1 Crear `ingest/validate.py` (design 6): schema pandera por fila (rango por variable, hora alineada), traducción de fallas a `motivo`, y separación `validated`/`quarantine` (target → cuarentena; covariable → NaN + copia). Incluye Open-Meteo y feriados. Tests por cada regla.
- [x] 2.2 Agregar a `validate.py` las compuertas (design 7): completitud (> 5 %), oportunidad (48 h, solo incremental, con `now` inyectable) y tope de cuarentena por estación. Tests por cada una, incluida la salida esperada (persiste o no persiste).
- [x] 2.3 Crear `ingest/store.py` con el backend de carpeta (design 3-5, 8): `get`/`put`/`list`, layout `raw|validated|quarantine`, upsert por partición (último valor no nulo por columna) y `reason.json` regenerado. Tests con `tmp_path`: layout, idempotencia, corrida de 3 días que no pisa el mes, NaN nuevo que no borra, clave de cuarentena con `motivo`, resumen de motivos tras dos corridas y partición inexistente.
- [x] 2.4 Agregar el backend S3 al `Store`: `get` chequea existencia con `list_objects_v2(Prefix=clave)` (clave exacta) antes del `get`; `list` usa paginación. Tests con un cliente stub (sin moto): clave inexistente → `None` sin llamar a `get_object`, clave existente → bytes, y que el destino sin `s3://` no crea cliente. `make test` en verde.

> Traspaso: Tramo 2 completo (51 tests en verde). `validate.py` separa validated/cuarentena con motivo y trae las compuertas (`evaluate_gates`); `store.py` hace upsert por partición en carpeta y S3. Sigue el Tramo 3 (CLI, `estado_datos.py` y corrida local).

## Tramo 3 — CLI, `estado_datos` y corrida local

- [x] 3.1 Crear `ingest/cli.py` y `ingest/__main__.py` (design 3, 9): `--mode`, `--from`, `--to`, `--out`, selección del Store (`--out` > `INGEST_OUT` > `data/`) y `resolve_range` con `today` inyectable. Tests de `resolve_range` (incremental, backfill, rango inválido) y de la selección de destino. Sin `AWS_PROFILE` implícito: en local solo se usa S3 con `s3://`.
- [x] 3.2 Orquestación en `cli.py`: scrape → raw → validar → validated/quarantine → compuertas → `RESULTADO exit=<n>`. Tests de punta a punta con scrapers falsos y Store local: corrida OK (exit 0), alerta de completitud (persiste, exit 1), oportunidad solo en incremental y tope de cuarentena (sin `validated/`, exit 1).
- [x] 3.3 Crear `scripts/estado_datos.py` (design 11): por serie, primera y última fecha con dato, filas, cuarentenas y motivos; acepta `--out`. Test con un Store local sembrado.
- [x] 3.4 Corrida local de humo a `data/` (confirmar antes que `.env` no define `INGEST_OUT`). Repetir la primera corrida y comprobar que `estado_datos` no cambia. Anotar en el traspaso los exit codes y lo visto en cuarentena. `make test` en verde.
  ```powershell
  docker compose run --rm dev python -m sinca.ingest --mode backfill --from 2026-09-01 --to 2026-10-31
  docker compose run --rm dev python -m sinca.ingest --mode incremental
  docker compose run --rm dev python scripts/estado_datos.py
  ```

> Traspaso: Tramo 3 completo (70 tests en verde). Humo local a `data/`: backfill 2026-09-01→10-31 exit 0 (solo 9 filas `rhum` en cuarentena, Nielol), incremental exit 1 por alerta real de completitud (`Nielol pm10` 45 % nulos: hueco SINCA 20-nov 20:00 a 21-nov 15:00); repetir el backfill deja `estado_datos` idéntico. Sigue el Tramo 4 (imagen y Terraform).

## Tramo 4 — Imagen y Terraform

- [x] 4.1 Crear `docker/ingest.Dockerfile` (`python:3.12-slim`, `pip install ".[ingest]"`, entrypoint `python -m sinca.ingest`). Verificar en el host:
  ```powershell
  docker build -f docker/ingest.Dockerfile -t sinca-scraper:dev .
  docker run --rm sinca-scraper:dev --help
  ```
- [x] 4.2 Crear `infra/variables.tf` (`schedule_expression` con default `cron(0 1 * * ? *)`, `schedule_timezone` con default `America/Santiago`) e `infra/ingest.tf` (VPC y subnets por defecto, cluster, log group 14 días, SG solo egress, task definition, design 12).
- [x] 4.3 Crear `infra/iam-ingest.tf`: rol de tarea y rol de ejecución (design 12).
- [x] 4.4 Crear `infra/schedule.tf`: DLQ con retención 14 días, rol del scheduler (`RunTask` sobre `${arn_without_revision}:*`, `PassRole`, `SendMessage`) y schedule con `dead_letter_config`. Agregar a `infra/outputs.tf`: cluster, subnets, SG y URL de la DLQ.
- [x] 4.5 Correr `terraform fmt -check`, `validate` y `plan` en `infra/`. Revisar: 12 recursos nuevos y ningún cambio ni destrucción; sin `*FullAccess` ni `AdministratorAccess`; sin `DeleteObject`; el único `Resource: "*"` es `ecr:GetAuthorizationToken`; `ListBucket` con `s3:prefix`; la política del scheduler termina en `:*`. `make test` en verde.

> Traspaso: Tramo 4 completo (70 tests en verde). Imagen `sinca-scraper:dev` construida y `--help` responde; `terraform plan` da 12 recursos nuevos, 0 cambios y 0 destrucciones. Las políticas de ejecución y del scheduler quedan como `(known after apply)` en el plan (dependen de ARNs de roles nuevos): re-revisarlas tras el apply de 5.1. Sigue el Tramo 5 (`[OPERADOR]`: apply, push, corrida manual y one-shot).

## Tramo 5 - Quitar la ingesta de AWS

SINCA bloquea las IPs de AWS (ver notas). Se destruye lo que el tramo 4 creó; el ECR `sinca-scraper` se mantiene.

- [x] 5.1 Borrar `infra/ingest.tf`, `infra/iam-ingest.tf`, `infra/schedule.tf` e `infra/variables.tf`, y quitar de `infra/outputs.tf` `scraper_cluster_name`, `scraper_subnet_ids`, `scraper_security_group_id` y `scraper_dlq_url` (queda `ecr_scraper_url`). No tocar `ecr.tf`, `buckets.tf`, `iam-local.tf` ni `iam-training.tf` (design 12).
- [x] 5.2 En `infra/`: `terraform fmt -check`, `validate` y `plan` (con `Set-Location infra`; ver notas). Revisar: **12 a destruir, 0 a crear, 0 a cambiar**; los 12 son cluster, task definition, log group, security group, 2 roles de tarea con sus políticas, DLQ, rol del scheduler con su política y schedule. Dejar el resumen del plan en el traspaso y detenerse.
- [x] 5.3 [OPERADOR] Aplicar. Confirmar al terminar (el segundo plan debe decir "No changes"):
  ```powershell
  cd infra; terraform apply
  terraform plan
  ```
- [x] 5.4 Verificar en solo lectura que no quedan recursos de ingesta y que el ECR sigue con la imagen. `make test` en verde:
  ```powershell
  aws ecs list-clusters --profile desareca_dev --region us-east-1
  aws scheduler list-schedules --profile desareca_dev --region us-east-1
  aws sqs list-queues --profile desareca_dev --region us-east-1
  aws ecr describe-images --repository-name sinca-scraper --profile desareca_dev --region us-east-1 --query 'imageDetails[].imageTags'
  ```

> Traspaso: Tramo 5 completo (70 tests en verde). Plan verificado: 0 add, 0 change, 12 destroy (cluster, task def, log group, SG, roles `scraper_task`/`scraper_execution` con políticas, DLQ, rol del scheduler con política, schedule); el operador aplicó y el segundo plan dio "No changes". Verificación en solo lectura: sin clusters, schedules, colas ni log groups `/sinca`; ECR `sinca-scraper` conserva la imagen `latest`. Sigue el Tramo 6 (incremental desde `validated/`).

## Tramo 6 - Incremental desde `validated/`

- [x] 6.1 Agregar `last_validated_date(store)` a `ingest/store.py` (design 9): por estación, de la partición más nueva a la más vieja, máximo `timestamp` con `pm25` o `pm10` no nulo; devuelve el **mínimo entre las 3 estaciones**, o `None` si no hay datos. Tests con Store local: sin datos → `None`; una estación más atrasada → toma la menor; ignora filas con ambos targets en NaN; salta a la partición anterior si la última no tiene targets.
- [x] 6.2 Cambiar `resolve_range` en `ingest/cli.py` (design 9): recibe `last_validated` (inyectable). Incremental sin `--from` → `last_validated − INCREMENTAL_OVERLAP_DAYS (2)` hasta `--to` o hoy; con `--from` manda `--from`; sin `last_validated` y sin `--from` → `ValueError` con "validated/ vacío: corre backfill" (exit 2). Backfill sin cambios. Reemplazar `INCREMENTAL_DAYS` y actualizar el docstring y el `--help`. Tests: retoma y solape, `--from` explícito, `validated/` vacío, backfill intacto, rango inválido.
- [x] 6.3 En `main`, calcular `last_validated_date(store)` solo en modo incremental sin `--from` y pasarlo a `resolve_range`; el log ya muestra el rango resuelto. Ajustar los tests de `main` y de punta a punta que usaban la ventana hoy-2.
- [x] 6.4 Test de punta a punta de "sin duplicar" (Store local, scrapers falsos): backfill de un rango; incremental que retoma desde la última fecha (2 días de solape y un valor corregido en el solape); repetir el incremental. Debe haber una sola fila por `(estacion, timestamp)`, el valor corregido gana y las filas fuera del solape no cambian.
- [x] 6.5 Agregar la columna `duplicados` a `scripts/estado_datos.py` (design 11) con su test (Store sembrado con una clave repetida → 1; sin repetidos → 0). `make test` en verde.

> Traspaso: Tramo 6 completo (82 tests en verde). `last_validated_date` (mínimo entre estaciones, salta particiones sin targets) y el incremental sin `--from` retoma 2 días antes de esa fecha; `validated/` vacío da exit 2 con "validated/ vacío: corre backfill". `estado_datos` agrega `duplicados` (0). Sigue el Tramo 7 (`[OPERADOR]`: backfill a S3 desde 2021-01-01).

## Tramo 7 - [OPERADOR] Backfill desde local

- [x] 7.1 [OPERADOR] Confirmar que `.env` no define `INGEST_OUT` y lanzar el backfill desde 2021-01-01 hacia S3. Confirmar el `RESULTADO exit=` final. Si falla, relanzar por años (`--from 2021-01-01 --to 2021-12-31`, y así cada año); es idempotente:
  ```powershell
  docker compose run --rm dev python -m sinca.ingest --mode backfill --from 2021-01-01 --out s3://sinca-data
  ```
- [x] 7.2 Correr `estado_datos` y comprobar que las 6 series parten en 2021-01 y que `duplicados` es 0 (si una parte después, detenerse y consultar):
  ```powershell
  docker compose run --rm dev python scripts/estado_datos.py --out s3://sinca-data
  ```
- [x] 7.3 Revisar los `reason.json` de cuarentena y resumir en el traspaso, por estación y motivo, cuántas filas hay y a qué parecen deberse:
  ```powershell
  docker compose run --rm dev aws s3 sync s3://sinca-data/quarantine data/quarantine --exclude "*" --include "*reason.json"
  ```
- [x] 7.4 [OPERADOR] Confirmar los criterios 1 y 2 (backfill completo y cuarentenas explicables). `make test` en verde.

> Traspaso: Tramo 7 completo (82 tests en verde). Backfill 2021-01-01→2026-11-22 a `s3://sinca-data` en una corrida, `RESULTADO exit=0`; `estado_datos` muestra las 6 series desde 2021-01-01, `duplicados` 0 y cuarentena 2.085 filas en 6 motivos, todas `fuera_de_rango` de covariables salvo 2 picos aislados de Las Encinas (pm10 1.203 y pm25 2.000); el operador validó los criterios 1 y 2. Sigue el Tramo 8 (`[OPERADOR]`: incremental y cierre).

## Tramo 8 - [OPERADOR] Incremental y cierre

Conviene correrlo uno o más días después del backfill, para que haya datos nuevos que retomar. Si el operador acepta menos evidencia, se acepta.

- [x] 8.1 [OPERADOR] Correr el incremental sin `--from` y anotar la última fecha por serie antes y después, y el rango del log (`Rango:`, debe partir 2 días antes de la última fecha). `RESULTADO exit=` puede ser 1 si hay una alerta real de SINCA: anotar cuál.
  ```powershell
  docker compose run --rm dev python scripts/estado_datos.py --out s3://sinca-data
  docker compose run --rm dev python -m sinca.ingest --mode incremental --out s3://sinca-data
  docker compose run --rm dev python scripts/estado_datos.py --out s3://sinca-data
  ```
- [x] 8.2 [OPERADOR] Repetir el incremental de inmediato y correr `estado_datos`: `duplicados` = 0, la primera fecha no cambia y las filas no bajan (solo suben por horas nuevas publicadas).
- [x] 8.3 Dejar escrito en el traspaso el criterio de cierre: (1) 6 series en `validated/` desde 2021-01; (2) cuarentenas explicables; (3) el incremental retoma desde la última fecha sin duplicar. `make test` en verde.
- [x] 8.4 [OPERADOR] Confirmar el cierre. Después, el arquitecto revisa las notas y actualiza `README.md`; el implementador corre `/opsx-archive` y crea el tag `003-ingesta`.

> Traspaso: Tramo 8 completo (82 tests en verde). Criterio de cierre: (1) 6 series en `validated/` desde 2021-01-01 ✓; (2) cuarentenas explicables (2 filas `fuera_de_rango` en Las Encinas; `rhum`/`pres`/`temp` del tramo 7 ya aceptadas) ✓; (3) el incremental retoma desde la última fecha con `Rango: 2026-11-19 -> 2026-11-22`, `duplicados` 0 y filas que no bajan al repetir ✓. Sin datos nuevos de SINCA tras 2026-11-21; el `exit=1` es la alerta real `Nielol pm10 31% nulos`. Falta 8.4 (`[OPERADOR]`: confirmar el cierre).

## Notas de implementación

- No hay `make` en el PowerShell del host: build y tests se corren con `docker compose build dev` y `docker compose run --rm dev pytest -q` (equivalentes a `make build` / `make test`).
- Las cotas del extra `ingest` resolvieron sin cambios con `awscli` (boto3/botocore 1.44.9).
- El formato de link de SINCA se verificó contra la página real: `macropath` primero y `macro=<code>.horario.horario`; el scraper construye `macro=./<macropath>/<macro>.ic` y el CGI responde el CSV.
- Tramo 2: la validación de feriados es solo por fila; los duplicados de `fecha` los resuelve el upsert del `Store` (clave `fecha`), así que no hay motivo `fecha:duplicada`.
- Tramo 2: `evaluate_gates(raw, validated, quarantine, mode, now, rate)` recibe las tres tablas para aplicar cada compuerta al marco correcto (completitud sobre raw, oportunidad sobre validated).
- Tramo 3: el CLI imprime `RESULTADO exit=<n>` también ante rango inválido (exit 2) y ante error no capturado (exit 1).
- Tramo 3: el incremental del humo salió 1 por un hueco real de SINCA en Nielol (`pm10`, 20 h), no por un fallo del código; la cuarentena del backfill (9 filas `rhum`) no aparece en `estado_datos` porque no es una serie target.
- Tramo 4: `terraform plan` no puede mostrar el JSON de `aws_iam_role_policy.scraper_execution` ni `.scraper_scheduler` (usan ARNs desconocidos antes del apply). Se revisan los permisos en el código y, tras 5.1, en `terraform plan`/consola.
- Tramo 4: el `Resource: "*"` de `ecr:GetAuthorizationToken` es el único de los archivos nuevos; el rol `sinca-training` de 002 ya tenía `cloudwatch:PutMetricData` en `*` y no se tocó.
- Tramo 4 (host): `terraform plan -out=<archivo>` desde `-chdir=infra` da "Too many command line arguments"; con `Set-Location infra` y `'-out=...'` entrecomillado funciona.
- Tramo 5 original: la corrida manual (5.3) falla con 403 de SINCA en la página de estación. No es UA: desde CloudShell (us-east-1) `curl` con UA propio y con `Mozilla/5.0` da 403 en ambos; desde el host local (IP chilena) los mismos dos UA dan 200. Es bloqueo por IP de origen (rango AWS). Bloqueado hasta que el arquitecto/operador decida cómo sale el scraper a internet.
- Cambio de rumbo (2026-11-22): SINCA bloquea IPs de AWS, así que la ingesta es manual desde local. Los tramos 4 y 5 originales (imagen, Terraform de ECS/schedule/DLQ, apply y push de la imagen) ya se ejecutaron; el apply se revierte en el nuevo tramo 5. Tramo 4 queda como historia; no se reabre.
- El modo incremental ya no usa la ventana fija hoy-2: retoma desde la última fecha en `validated/` (tramo 6).
- Tramo 6: `last_validated_date` devuelve el mínimo de las estaciones que tienen datos; `None` solo si ninguna tiene. Una estación sin datos no fuerza un backfill en el incremental.
- Tramo 6: el `--from` explícito desactiva la lectura de `validated/` (no se paga ese `list`), y `main` sigue imprimiendo `RESULTADO exit=2` cuando no hay datos y no hay `--from`.
- Tramo 8 (8.4): el operador confirmó el cierre; falta la revisión de notas y el `README.md` del arquitecto, y después el archive y el tag `003-ingesta`.
- Tramo 8 (8.2): repetir el incremental de inmediato da tabla idéntica: `duplicados` 0, primera fecha 2021-01-01 y filas iguales (no bajan).
- Tramo 8 (8.1): incremental `Rango: 2026-11-19 -> 2026-11-22` (2 días antes de la última fecha), `RESULTADO exit=1` por alerta real `completitud Nielol: pm10 31% nulos` (hueco SINCA); última fecha 2026-11-21 y filas idénticas antes/después porque SINCA no publicó horas nuevas tras el backfill.
- Tramo 7: todas las cuarentenas son `fuera_de_rango` y explicables: `rhum` 100,001–104,98 (saturación), `pres` 800–888 (Temuco ~1.000), `temp` −39,9 a −30,6 (falla de sensor) y 2 picos de pm en Las Encinas; el operador aceptó los rangos actuales sin cambios.
