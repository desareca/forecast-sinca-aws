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

## Tramo 5 — [OPERADOR] Apply, imagen, corrida manual y prueba one-shot

- [x] 5.1 [OPERADOR] Aplicar. Confirmar al terminar:
  ```powershell
  cd infra; terraform apply
  ```
- [x] 5.2 [OPERADOR] Build y push de la imagen (`:latest`). Confirmar al terminar:
  ```powershell
  $repo = terraform -chdir=infra output -raw ecr_scraper_url
  aws ecr get-login-password --region us-east-1 --profile desareca_dev | docker login --username AWS --password-stdin $repo.Split('/')[0]
  docker build --platform linux/amd64 -f docker/ingest.Dockerfile -t "${repo}:latest" .
  docker push "${repo}:latest"
  ```
- [ ] 5.3 [OPERADOR] Corrida incremental manual (bucket vacío). Confirmar el código de salida:
  ```powershell
  $subnets = (terraform -chdir=infra output -json scraper_subnet_ids | ConvertFrom-Json) -join ','
  $sg = terraform -chdir=infra output -raw scraper_security_group_id
  $net = "awsvpcConfiguration={subnets=[$subnets],securityGroups=[$sg],assignPublicIp=ENABLED}"
  $task = aws ecs run-task --cluster sinca-scraper --task-definition sinca-scraper --launch-type FARGATE --network-configuration $net --profile desareca_dev --region us-east-1 --query 'tasks[0].taskArn' --output text
  aws ecs wait tasks-stopped --cluster sinca-scraper --tasks $task --profile desareca_dev --region us-east-1
  aws ecs describe-tasks --cluster sinca-scraper --tasks $task --profile desareca_dev --region us-east-1 --query 'tasks[0].containers[0].[exitCode,reason]'
  ```
- [ ] 5.4 Verificar la corrida (solo lectura). Debe verse `RESULTADO exit=` y 3 días de datos por serie.
  ```powershell
  aws logs tail /ecs/sinca-scraper --since 1h --profile desareca_dev --region us-east-1
  docker compose run --rm dev python scripts/estado_datos.py --out s3://sinca-data
  ```
- [ ] 5.5 [OPERADOR] Prueba one-shot del schedule: poner una hora de 5 a 10 minutos más adelante (hora de Santiago), aplicar, esperar y verificar que se lanzó una tarea (stream de log nuevo) y que la DLQ está vacía:
  ```powershell
  cd infra; terraform apply -var 'schedule_expression=at(<AAAA-MM-DDTHH:MM:SS>)'
  aws logs describe-log-streams --log-group-name /ecs/sinca-scraper --order-by LastEventTime --descending --max-items 3 --profile desareca_dev --region us-east-1
  aws sqs get-queue-attributes --queue-url (terraform output -raw scraper_dlq_url) --attribute-names ApproximateNumberOfMessages --profile desareca_dev --region us-east-1
  ```
- [ ] 5.6 [OPERADOR] Volver al cron y confirmar que el plan queda limpio. Anotar fecha y hora de este apply (marca el inicio del conteo del Tramo 7). Después, `make test` en verde:
  ```powershell
  cd infra; terraform apply
  terraform plan
  ```

> Traspaso:

## Tramo 6 — [OPERADOR] Backfill

- [ ] 6.1 [OPERADOR] Lanzar el backfill desde 2021-01-01 en una sola tarea:
  ```powershell
  '{"containerOverrides":[{"name":"scraper","command":["--mode","backfill","--from","2021-01-01"]}]}' | Set-Content -Encoding ascii "$env:TEMP\backfill.json"
  $subnets = (terraform -chdir=infra output -json scraper_subnet_ids | ConvertFrom-Json) -join ','
  $sg = terraform -chdir=infra output -raw scraper_security_group_id
  $net = "awsvpcConfiguration={subnets=[$subnets],securityGroups=[$sg],assignPublicIp=ENABLED}"
  $task = aws ecs run-task --cluster sinca-scraper --task-definition sinca-scraper --launch-type FARGATE --network-configuration $net --overrides "file://$env:TEMP/backfill.json" --profile desareca_dev --region us-east-1 --query 'tasks[0].taskArn' --output text
  ```
- [ ] 6.2 [OPERADOR] Esperar y confirmar el resultado. Si `wait` expira (10 min), repetirlo. Si falla, relanzar por años cambiando `command` a `["--mode","backfill","--from","2021-01-01","--to","2021-12-31"]` (y así cada año):
  ```powershell
  aws ecs wait tasks-stopped --cluster sinca-scraper --tasks $task --profile desareca_dev --region us-east-1
  aws ecs describe-tasks --cluster sinca-scraper --tasks $task --profile desareca_dev --region us-east-1 --query 'tasks[0].containers[0].[exitCode,reason]'
  aws logs tail /ecs/sinca-scraper --since 3h --filter-pattern RESULTADO --profile desareca_dev --region us-east-1
  ```
- [ ] 6.3 Correr `estado_datos` y comprobar que las 6 series parten en 2021-01 (si una parte después, detenerse y consultar):
  ```powershell
  docker compose run --rm dev python scripts/estado_datos.py --out s3://sinca-data
  ```
- [ ] 6.4 Revisar los `reason.json` de cuarentena y resumir en el traspaso, por estación y motivo, cuántas filas hay y a qué parecen deberse:
  ```powershell
  docker compose run --rm dev aws s3 sync s3://sinca-data/quarantine data/quarantine --exclude "*" --include "*reason.json"
  ```
- [ ] 6.5 [OPERADOR] Confirmar los criterios 1 y 2 (backfill completo y cuarentenas explicables). `make test` en verde.

> Traspaso:

## Tramo 7 — Verificación de cierre (sesión separada, sin cambios de código)

Esperar 2 crons reales (01:00 de D+1 y D+2, con D = fecha del apply de 5.6). Después del cierre, el arquitecto actualiza `decisions.md` y `README.md`.

- [ ] 7.1 Verificar la corrida de D+1: stream de log con `RESULTADO exit=` y última fecha de las 6 series posterior a la del traspaso del Tramo 6:
  ```powershell
  aws logs tail /ecs/sinca-scraper --since 3d --filter-pattern RESULTADO --profile desareca_dev --region us-east-1
  docker compose run --rm dev python scripts/estado_datos.py --out s3://sinca-data
  ```
- [ ] 7.2 Verificar la corrida de D+2 con los mismos comandos: la última fecha de cada serie avanzó respecto de 7.1 (si una no avanzó, anotar la causa).
- [ ] 7.3 Verificar la DLQ vacía y el plan limpio. `make test` en verde:
  ```powershell
  aws sqs get-queue-attributes --queue-url (terraform -chdir=infra output -raw scraper_dlq_url) --attribute-names ApproximateNumberOfMessages --profile desareca_dev --region us-east-1
  terraform -chdir=infra plan
  ```
- [ ] 7.4 Verificar el criterio de cierre completo y dejarlo escrito en el traspaso: (1) 6 series en `validated/` desde 2021-01; (2) cuarentenas explicables; (3) 2 corridas diarias seguidas del schedule con datos nuevos; (4) DLQ vacía.

> Traspaso:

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
- Tramo 5: la corrida manual (5.3) falla con 403 de SINCA en la página de estación. No es UA: desde CloudShell (us-east-1) `curl` con UA propio y con `Mozilla/5.0` da 403 en ambos; desde el host local (IP chilena) los mismos dos UA dan 200. Es bloqueo por IP de origen (rango AWS). Bloqueado hasta que el arquitecto/operador decida cómo sale el scraper a internet.
