## Context

002 dejó `sinca-data`, el ECR `sinca-scraper`, `sinca-local` y el backend Terraform. Referencia (solo leer): `../forecast-sinca-aws-ref` (`pipeline/`). No trae tests de ingesta reutilizables.

Los tramos 1-4 construyeron el paquete, los tests y una tarea Fargate con schedule. La tarea corrió y SINCA respondió 403: es bloqueo por IP de origen (rango AWS). Verificado desde CloudShell (us-east-1) con dos User-Agent: 403 en ambos; desde el host local, 200 en ambos. **Decisión del operador:** la ingesta se corre a mano desde local. La ingesta de producción queda abierta (`decisions.md` §7).

## Goals / Non-Goals

**Goals:** ingesta SINCA + Open-Meteo + Nager.Date con validación e idempotencia, corrida manual desde el contenedor dev hacia `s3://sinca-data` (backfill una vez; incremental desde la última fecha en `validated/`), y `estado_datos.py`.

**Non-Goals:** ingesta automática o en AWS, ICAP/calendario persistidos, SNS, alarmas, DLQ, CI/CD, tag por SHA, Step Functions, modelos.

## Decisions

1. **Paquete `src/sinca/ingest/`:** `config.py`, `sinca.py`, `open_meteo.py`, `feriados.py`, `icap.py`, `validate.py`, `store.py`, `cli.py`, `__main__.py`. Imports relativos. Extra `ingest` en `pyproject.toml`; `dev.Dockerfile` instala `.[dev,ingest]`. (Hecho.)
2. **Timestamps sin cambios (D8):** hora local `America/Santiago`, `estacion` con el nombre de la referencia (`Padre Las Casas II`, `Nielol`, `Las Encinas`), slug solo en la ruta. Las fechas "de hoy" se calculan en hora de Santiago. `today` y `now` son parámetros con default, para poder testear.
3. **Store (`get`/`put`/`list`):** backend S3 (boto3) y backend de carpeta. `get` de clave inexistente devuelve `None`. En S3 se mantiene el chequeo previo con `list_objects_v2(Prefix=clave)`: ya no hace falta (se hizo por el `ListBucket` condicionado del rol de tarea, que se quita), pero es inocuo y quitarlo no aporta. Destino: `--out` > `INGEST_OUT` > `data/`; solo `s3://<bucket>` activa S3. Sin `--dry-run`: para probar, `data/`. Sin `load_dotenv`: compose ya pasa `.env`.
4. **Upsert por partición (corrige la referencia):** leer la partición, concatenar con lo nuevo y agrupar por clave tomando el último valor no nulo por columna (`groupby(clave).last()`), y reescribir. Clave: `(estacion, timestamp)`; `timestamp` en Open-Meteo; `fecha` en feriados; `(estacion, timestamp, motivo)` en cuarentena. Un NaN nuevo no borra un valor existente (confirmado por el operador). Esto es lo que hace que repetir una corrida o solapar días no duplique.
5. **Qué se persiste:**
   - `raw/`: tabla ancha tal como la entrega SINCA (sin ICAP ni calendario).
   - `validated/`: igual, tras validar.
   - `quarantine/`: filas rechazadas o copias, con `motivo`.
   - ICAP y calendario se derivan al consumir (004). `icap.py` queda portado con tests para ese uso.
6. **Validación por fila (pandera, `lazy=True`):** rango por variable y hora alineada. Cada falla se traduce a `motivo` = `<variable>:fuera_de_rango` o `timestamp:hora_no_alineada`.
   - Target (`pm25`, `pm10`) o hora mala: la fila sale de `validated/` y va a cuarentena.
   - Covariable fuera de rango: NaN en `validated/` y copia en cuarentena (una por motivo).
   - Open-Meteo y feriados usan el mismo mecanismo.
7. **Alertas (persisten y dan exit 1):**
   - Completitud: nulos del target / filas de la corrida de la estación > 5 %.
   - Oportunidad (solo incremental): último timestamp con target válido, por estación, a más de 48 h. Sirve de chequeo antes de entrenar.
   - Tope: filas distintas en cuarentena / filas de la estación > `MAX_QUARANTINE_RATE` (0,20, por env). Esa estación no escribe `validated/` (sí `raw/` y cuarentena) y sale exit 1.
   - Un error no capturado (p. ej., SINCA caído) deja exit ≠ 0. El CLI imprime al final `RESULTADO exit=<n>`.
8. **`reason.json`:** `{layer, filas, motivos: {motivo: n}}`, regenerado desde el Parquet mezclado de la partición, no acumulado.
9. **CLI y rango (cambia respecto del diseño original):**
   - Flags: `--mode`, `--from`, `--to`, `--out`.
   - **Backfill:** `--from` (por defecto 2021-01-01) a `--to` (por defecto hoy).
   - **Incremental, sin `--from`:** `desde = última fecha en validated/ − INCREMENTAL_OVERLAP_DAYS (2)`, `hasta = --to` o hoy. La fecha de referencia es el **mínimo entre las 3 estaciones** de su última fecha con algún target válido, para no dejar hueco en la estación más atrasada. El solape recoge datos preliminares que SINCA luego valida; el upsert lo hace inocuo.
   - **Incremental con `--from`:** manda `--from`.
   - **Incremental con `validated/` vacío y sin `--from`:** error (exit 2, `RESULTADO exit=2`) con mensaje "validated/ vacío: corre backfill". No arranca un backfill en silencio.
   - `last_validated_date(store)` en `store.py`: por estación, recorre las particiones de `validated/` de la más nueva a la más vieja y toma el máximo `timestamp` con `pm25` o `pm10` no nulo. Devuelve `None` si no hay. `resolve_range` recibe esa fecha como parámetro (inyectable en tests); `main` la calcula desde el Store.
10. **Corrida manual desde el contenedor dev** (llaves `sinca-local` de `.env`, IP local; `[OPERADOR]` porque escribe en S3):
    - Backfill, una vez: `docker compose run --rm dev python -m sinca.ingest --mode backfill --from 2021-01-01 --out s3://sinca-data`. Idempotente; si falla, se relanza por años con `--from/--to`.
    - Incremental, antes de entrenar: `docker compose run --rm dev python -m sinca.ingest --mode incremental --out s3://sinca-data`.
    - Se pasa `--out` explícito (no se toca `.env.example`: `INGEST_OUT` no se define, así el default sigue siendo `data/` para pruebas).
11. **`estado_datos.py`:** lee con el `Store` (S3 con llaves de `sinca-local`, o carpeta). Por serie: primera y última fecha con dato, filas con dato, **duplicados** (filas con `(estacion, timestamp)` repetido en `validated/`; esperado 0), cuarentenas y motivos agregados. Los de `timestamp:` cuentan en las dos series de la estación. Informativo: sale con 0. Los duplicados son la evidencia del criterio 3.
12. **Terraform: se quita la ingesta de AWS.** El tramo 4 la creó y el apply la dejó en la cuenta. Ahora:
    - Se borran `infra/ingest.tf`, `infra/iam-ingest.tf`, `infra/schedule.tf` y `infra/variables.tf` (solo tenía las variables del schedule) y los outputs `scraper_cluster_name`, `scraper_subnet_ids`, `scraper_security_group_id` y `scraper_dlq_url`. Queda `ecr_scraper_url`.
    - Recursos a destruir (12): cluster, task definition, log group, security group, rol de tarea y su política, rol de ejecución y su política, DLQ, rol del scheduler y su política, schedule. El plan no debe mostrar ningún otro cambio.
    - Se mantienen: bucket, `sinca-local`, `sinca-training`, ECR `sinca-scraper` y `sinca-train`. `docker/ingest.Dockerfile` y la imagen `:latest` ya publicada quedan: no cuestan casi nada y sirven si producción vuelve a AWS o a otro runner.
    - El `apply` es `[OPERADOR]`. No hay tareas corriendo ni datos en el bucket que dependan de estos recursos.
13. **Tests (sin red, sin moto):** fixtures de HTML/CSV/JSON y un `session` falso. Store local con `tmp_path`. Los nuevos cubren `last_validated_date`, `resolve_range` incremental desde esa fecha, el caso `validated/` vacío, y una corrida de punta a punta repetida que no duplica.

**`decisions.md` (ya actualizado por el arquitecto):** ingesta local (D10), D5 ajustado, §2, §3 y §7 (producción = decisión abierta O1). Al cierre solo se revisan las notas del implementador.

## Risks / Trade-offs

- [Cuarentena obsoleta: si SINCA corrige un valor, la fila vieja queda] → aceptado; `validated/` trae el valor nuevo y `estado_datos.py` muestra los conteos.
- [SINCA cambia el HTML o el CGI] → lo detectan las alertas de completitud y oportunidad.
- [Sin automatización, nadie corre el incremental] → es manual por decisión; la alerta de oportunidad (48 h) avisa antes de entrenar con datos viejos.
- [Una estación atrasada arrastra el rango de todas] → aceptado: el rango se amplía, el upsert lo absorbe; la alerta de oportunidad la señala.
- [Backfill largo desde local] → idempotente; si falla, por años.
- [Producción sin definir] → abierta (`decisions.md` O1). GitHub Actions también podría estar bloqueado (rangos de nube): probar antes de elegir.

## Migration Plan

Hecho: código y tests (tramos 1-3), imagen y Terraform de AWS (tramo 4), apply y push de imagen. Sigue: quitar la ingesta de AWS (tramo 5) → incremental desde `validated/` (tramo 6) → backfill local (tramo 7) → verificación del incremental y cierre (tramo 8). Rollback del tramo 5: volver a aplicar el commit anterior de `infra/` (`[OPERADOR]`); los datos de S3 no se tocan.

## Open Questions

Ninguna para este change. Abierta fuera de él: ingesta de producción (`decisions.md` O1).
