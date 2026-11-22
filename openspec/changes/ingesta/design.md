## Context

002 dejó `sinca-data`, el ECR `sinca-scraper`, `sinca-local` y el backend Terraform. La cuenta no tiene clusters, schedules, SQS ni roles `sinca-*` salvo `sinca-training`. La VPC por defecto existe. Referencia (solo leer): `../forecast-sinca-aws-ref` (`pipeline/`, `docker/scraper.Dockerfile`, `infra/fargate-scraper.tf`, `schedule.tf`, `iam-scraper.tf`). No trae tests de ingesta.

## Goals / Non-Goals

**Goals:** ingesta SINCA + Open-Meteo + Nager.Date con validación, persistencia idempotente, tarea diaria en Fargate, backfill desde 2021-01 y `estado_datos.py`.

**Non-Goals:** ICAP/calendario persistidos, SNS, alarmas, CI/CD, tag por SHA, Step Functions, modelos.

## Decisions

1. **Paquete `src/sinca/ingest/`:** `config.py`, `sinca.py`, `open_meteo.py`, `feriados.py`, `icap.py`, `validate.py`, `store.py`, `cli.py`, `__main__.py`. Imports relativos (la referencia usaba imports planos). Extra `ingest` = `pandas`, `pandera`, `numpy`, `requests`, `boto3`, `pyarrow`, `tzdata` (rangos de la referencia, salvo `beautifulsoup4`, que no se usa). `dev.Dockerfile` instala `.[dev,ingest]`.
2. **Timestamps sin cambios (D8):** hora local `America/Santiago`, `estacion` con el nombre de la referencia (`Padre Las Casas II`, `Nielol`, `Las Encinas`), slug solo en la ruta. Las fechas "de hoy" se calculan en hora de Santiago, no UTC (la referencia usaba `date.today()` en Open-Meteo). `today` y `now` son parámetros con default, para poder testear.
3. **Store (`get`/`put`/`list`):** backend S3 (boto3) y backend de carpeta. `get` de clave inexistente devuelve `None` (S3: solo `NoSuchKey`). Destino: `--out` > `INGEST_OUT` > `data/`; solo `s3://<bucket>` (sin prefijo) activa S3. Sin `--dry-run`: para probar, `data/`. Sin `load_dotenv`: compose ya pasa `.env`.
4. **Upsert por partición (corrige la referencia):** leer la partición, concatenar con lo nuevo y agrupar por clave tomando el último valor no nulo por columna (`groupby(clave).last()`), y reescribir. Clave: `(estacion, timestamp)`; `timestamp` en Open-Meteo; `fecha` en feriados; `(estacion, timestamp, motivo)` en cuarentena. La referencia sobrescribía el mes con 3 días. **Un NaN nuevo no borra un valor existente:** si un parámetro falla en una corrida incremental, la ventana de 48 h no borra lo ya bueno. Es un matiz sobre "lo nuevo gana", para que el operador lo vete.
5. **Qué se persiste:**
   - `raw/`: tabla ancha tal como la entrega SINCA (sin ICAP ni calendario).
   - `validated/`: igual, tras validar.
   - `quarantine/`: filas rechazadas o copias, con `motivo`.
   - ICAP y calendario (día de semana, ventana GEC 1-abr a 15-sep, feriado) se derivan al consumir (004). `icap.py` se porta con tests para ese uso. Feriados quedan en su dataset.
6. **Validación por fila (pandera, `lazy=True`):** el schema de filas revisa rango por variable y hora alineada. Cada falla se traduce a `motivo` = `<variable>:fuera_de_rango` o `timestamp:hora_no_alineada`.
   - Target (`pm25`, `pm10`) o hora mala: la fila sale de `validated/` y va a cuarentena.
   - Covariable fuera de rango: NaN en `validated/` y copia en cuarentena (una por motivo).
   - Open-Meteo y feriados usan el mismo mecanismo (altura ≥ 0; `tipo` válido).
7. **Alertas (persisten y dan exit 1):**
   - Completitud: nulos del target / filas de la corrida de la estación > 5 %.
   - Oportunidad (solo incremental): último timestamp con target válido, por estación, a más de 48 h.
   - Tope: filas distintas en cuarentena / filas de la estación > `MAX_QUARANTINE_RATE` (0,20, por env). No es alerta: esa estación no escribe `validated/` (sí `raw/` y cuarentena) y sale exit 1.
   - Un error no capturado (por ejemplo, SINCA caído) deja exit ≠ 0. El CLI imprime al final `RESULTADO exit=<n>`, que sirve para verificar en logs.
8. **`reason.json`:** `{layer, filas, motivos: {motivo: n}}`, regenerado desde el Parquet mezclado de la partición, no acumulado.
9. **CLI:** `--mode`, `--from`, `--to`, `--out`. Incremental: `hoy-2` a `hoy`. Backfill: `--from` (2021-01-01) a `--to` (hoy).
10. **Backfill en una sola tarea:** `ecs run-task` con override `--mode backfill --from 2021-01-01`. Es idempotente. Si falla, se relanza por años con `--from/--to`. Cabe en 0,5 vCPU / 1 GB (unas 52 mil filas por estación).
11. **`estado_datos.py`:** lee con el `Store` (S3 con llaves de `sinca-local`, o carpeta). Por serie: primera y última fecha con dato, filas con dato, cuarentenas y motivos agregados. Los de `timestamp:` cuentan en las dos series de la estación. Informativo: sale con 0.
12. **Terraform** (todo `sinca-scraper`; archivos `ingest.tf`, `iam-ingest.tf`, `schedule.tf`, `variables.tf`; outputs para subnets, SG, cola y cluster):
    - Cluster, task definition Fargate (X86_64, 512/1024, contenedor `scraper`, `INGEST_OUT=s3://sinca-data`, imagen `:latest`), log group (14 días), SG solo egress, subnets de la VPC por defecto con IP pública.
    - Rol de tarea: `Get`/`Put` en `raw/*`, `validated/*`, `quarantine/*`; `ListBucket` con `s3:prefix` sobre esos prefijos. Sin permisos de logs (los escribe el rol de ejecución). Sin `DeleteObject`.
    - Rol de ejecución: pull de `sinca-scraper`, `GetAuthorizationToken`, logs del grupo.
    - Rol del scheduler: `ecs:RunTask` sobre `${arn_without_revision}:*` (**corrige la referencia**: sin `:*` la política no cubría la revisión que lanza el schedule, causa probable de que nunca corriera), `iam:PassRole` de los dos roles con `PassedToService = ecs-tasks.amazonaws.com`, `sqs:SendMessage` a la DLQ.
    - Schedule: variable `schedule_expression` (default `cron(0 1 * * ? *)`), zona `America/Santiago`, reintentos 2 / 1 h, `dead_letter_config`.
    - DLQ: retención 14 días. Solo atrapa fallos al lanzar la tarea, no tareas que arrancan y se caen (eso lo cubren `estado_datos.py` y el exit code, D5).
    - Fuera: `beautifulsoup4`.
13. **Verificación del schedule sin esperar al cron:** apply con `schedule_expression=at(...)` a pocos minutos, verificar tarea lanzada y DLQ vacía, y apply de vuelta al cron.
14. **Tests (sin red, sin moto):** fixtures de HTML/CSV/JSON y un `session` falso. Store local con `tmp_path`. Cubren: `parse_csv`, `discover_parameters`, corte Open-Meteo, filtro de feriados, ICAP (anclas y regla de 18 h), validación, Store (layout, upsert idempotente, resumen de motivos), `resolve_range`.

**Cambios a `decisions.md` (al cierre, los hace el arquitecto):** §3 gana una línea con el alcance de la DLQ (solo fallos de lanzamiento) y la nota de que ICAP y calendario se derivan al consumir.

## Risks / Trade-offs

- [`GetObject` de clave inexistente podría dar `AccessDenied` con `ListBucket` condicionado por `s3:prefix`] → la primera corrida real lo prueba (bucket vacío). Si ocurre, se detiene y el operador decide (por ejemplo, chequear existencia con `list_objects_v2(Prefix=clave)`).
- [Cuarentena obsoleta: si SINCA corrige un valor, la fila vieja queda] → aceptado; `validated/` trae el valor nuevo y `estado_datos.py` muestra los conteos.
- [SINCA cambia el HTML o el CGI] → lo detectan las alertas de completitud y oportunidad.
- [`awscli` (dev) fija `botocore`] → pip elige un `boto3` compatible; si no resuelve, se anota y se pregunta.
- [Backfill largo] → una sola tarea, idempotente; si falla, por años.
- [Un cron fallido no avisa] → no hay aviso (D5); se mira DLQ, `estado_datos.py` y `RESULTADO exit=` en logs.

## Migration Plan

Código y tests (tramos 1-2) → imagen y Terraform con `plan` (tramo 3) → `apply` y push, corrida manual, prueba one-shot (tramo 4) → backfill (tramo 5) → 2 crons reales y cierre (tramo 6). Rollback: `terraform destroy` es `[OPERADOR]`; los datos de S3 no se tocan.

## Open Questions

Ninguna. Confirmar al revisar: el matiz de la decisión 4 (NaN nuevo no pisa valor existente).
