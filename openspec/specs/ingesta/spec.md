# ingesta Specification

## Purpose
TBD - created by archiving change ingesta. Update Purpose after archive.
## Requirements
### Requirement: Scraper SINCA por estación
El scraper SHALL descubrir los parámetros horarios de cada estación desde su página, descargar el CSV de cada uno y entregar una tabla ancha por estación (`estacion`, `timestamp` y una columna por variable). Los timestamps SHALL ser horarios en `America/Santiago`, tal como los entrega SINCA. Para cada hora SHALL elegir el valor validado, si no el preliminar, si no el no validado.

#### Scenario: Descubrimiento de parámetros
- **GIVEN** una página de estación de ejemplo con links horarios y diarios
- **WHEN** se descubren los parámetros
- **THEN** solo quedan los horarios, clasificados por variable (por ejemplo `pm25`, `temp`)

#### Scenario: CSV con decimal con coma y estados
- **GIVEN** un CSV con `;` y decimal `,`, una hora con valor validado, otra solo preliminar y otra `NA`
- **WHEN** se parsea
- **THEN** cada hora trae su valor y estado, y la hora `NA` queda como NaN

### Requirement: Fuentes auxiliares
La ingesta SHALL obtener la altura de capa límite de Open-Meteo (Archive hasta 5 días atrás, Forecast para lo más reciente) y los feriados de Nager.Date (nacionales y regionales de La Araucanía).

#### Scenario: Corte entre Archive y Forecast
- **GIVEN** un rango que cruza el corte de 5 días
- **WHEN** se piden los datos
- **THEN** la parte antigua sale de Archive, la reciente de Forecast y el resultado no repite horas

#### Scenario: Filtro de feriados
- **GIVEN** feriados nacionales, uno de `CL-AR` y uno de otra región
- **WHEN** se filtran
- **THEN** quedan el nacional y el de `CL-AR`

### Requirement: ICAP disponible para consumo
`sinca.ingest.icap` SHALL calcular el ICAP por contaminante con la fórmula oficial sobre el promedio móvil de 24 h (mínimo 18 h con dato) y el `ICAP_zona` como máximo entre estaciones y contaminantes. La ingesta SHALL NOT persistir `icap_*`, `day_of_week`, `gec_window` ni `is_holiday`.

#### Scenario: Anclas
- **WHEN** se evalúa MP10 en 150 y 330, y MP2.5 en 50 y 170
- **THEN** el ICAP es 100, 500, 100 y 500

#### Scenario: Regla de 18 horas
- **GIVEN** una ventana de 24 h con solo 17 valores
- **WHEN** se calcula el promedio móvil
- **THEN** el resultado es NaN

### Requirement: Validación por fila con compuertas
La validación SHALL ser por fila (pandera). Una fila con target (`pm25`, `pm10`) fuera de rango, o con hora no alineada, SHALL ir a cuarentena y no a `validated/`. Una covariable fuera de rango SHALL quedar en NaN en `validated/` y copiarse a cuarentena. La corrida SHALL salir con código 1 si un target supera 5 % de nulos, o (solo en modo incremental) si el último dato tiene más de 48 h; en ambos casos SHALL persistir igual. Si la cuarentena de una estación supera `MAX_QUARANTINE_RATE` (20 %), SHALL NOT escribir `validated/` de esa estación y salir con código 1.

#### Scenario: Target fuera de rango
- **GIVEN** una hora con `pm25 = 5000`
- **WHEN** se valida
- **THEN** la fila va a cuarentena con motivo `pm25:fuera_de_rango` y no está en `validated/`

#### Scenario: Covariable fuera de rango
- **GIVEN** una hora con `rhum = 150` y targets válidos
- **WHEN** se valida
- **THEN** la fila queda en `validated/` con `rhum` en NaN y una copia en cuarentena con motivo `rhum:fuera_de_rango`

#### Scenario: Alerta de completitud
- **GIVEN** una estación con 10 % de nulos en `pm10`
- **WHEN** termina la corrida
- **THEN** los datos quedan persistidos y el código de salida es 1

#### Scenario: Tope de cuarentena
- **GIVEN** una estación con 30 % de filas en cuarentena
- **WHEN** termina la corrida
- **THEN** su `validated/` no se escribe, su cuarentena sí, y el código de salida es 1

### Requirement: Persistencia con upsert por partición
El `Store` SHALL escribir Parquet en `raw/`, `validated/` y `quarantine/` con el layout `sinca/estacion=<slug>/year=<yyyy>/month=<mm>/`, `open_meteo/year=/month=/` y `feriados/year=/`. Al escribir SHALL leer la partición existente, mezclar por `(estacion, timestamp)` (`fecha` en feriados, `timestamp` en Open-Meteo) con lo nuevo ganando, y reescribirla. Un NaN nuevo NO SHALL borrar un valor existente. El `Store` SHALL tener backend S3 y backend de carpeta local.

#### Scenario: Corrida corta no pisa el mes
- **GIVEN** una partición con un mes completo
- **WHEN** se escriben 3 días con datos corregidos
- **THEN** la partición conserva el resto del mes y los 3 días traen los valores nuevos

#### Scenario: Idempotencia
- **WHEN** se escribe dos veces el mismo lote
- **THEN** la partición queda igual que tras la primera vez

#### Scenario: Partición inexistente
- **WHEN** se lee una partición que no existe
- **THEN** el `Store` devuelve vacío sin error

### Requirement: Cuarentena explicable
Cada fila de cuarentena SHALL llevar una columna `motivo` (`<variable>:<regla>`). Junto al Parquet, `reason.json` SHALL resumir la partición (filas y conteo por motivo) y regenerarse desde el Parquet ya mezclado.

#### Scenario: Resumen tras dos corridas
- **GIVEN** una partición de cuarentena con 2 filas `pm25:fuera_de_rango`
- **WHEN** una segunda corrida agrega 1 fila `rhum:fuera_de_rango`
- **THEN** `reason.json` cuenta 2 y 1 por motivo, y 3 filas en total

### Requirement: CLI de ingesta
`python -m sinca.ingest` SHALL aceptar `--mode incremental|backfill`, `--from`, `--to` y `--out`. El backfill SHALL ir de `--from` (por defecto 2021-01-01) a `--to` (por defecto hoy, hora de Santiago). El destino SHALL ser `--out`, si no `INGEST_OUT`, si no `data/`; solo `s3://<bucket>` activa S3. El CLI SHALL terminar con código 0 solo si no hubo alertas ni tope excedido, y registrar una línea final `RESULTADO exit=<n>`.

#### Scenario: Destino por defecto
- **WHEN** se corre sin `--out` ni `INGEST_OUT`
- **THEN** escribe bajo `data/` y no usa S3

#### Scenario: Rango inválido
- **WHEN** `--from` es posterior a `--to`
- **THEN** el CLI termina con error (exit 2) y sin escribir

### Requirement: Incremental desde la última fecha en validated
El modo incremental sin `--from` SHALL partir 2 días antes de la última fecha con algún target (`pm25` o `pm10`) válido en `validated/`, tomando el mínimo entre las 3 estaciones, y terminar en `--to` o en hoy. Con `--from` explícito SHALL mandar `--from`. Si `validated/` no tiene datos y no hay `--from`, SHALL terminar con error (exit 2) indicando que se corra el backfill, sin escribir. Repetir o solapar corridas NO SHALL duplicar filas.

#### Scenario: Retoma desde la última fecha
- **GIVEN** `validated/` con última fecha 2026-11-15 en la estación más atrasada y hoy es 2026-11-22
- **WHEN** se resuelve el rango incremental sin argumentos
- **THEN** es 2026-11-13 a 2026-11-22

#### Scenario: Estación atrasada
- **GIVEN** una estación con última fecha 2026-11-10 y otras con 2026-11-20
- **WHEN** se resuelve el rango incremental
- **THEN** parte el 2026-11-08

#### Scenario: Fecha explícita
- **GIVEN** `validated/` con datos y `--from 2026-11-01`
- **WHEN** se resuelve el rango incremental
- **THEN** parte el 2026-11-01

#### Scenario: Validated vacío
- **GIVEN** `validated/` sin datos y sin `--from`
- **WHEN** se corre el incremental
- **THEN** el CLI termina con exit 2, sugiere el backfill y no escribe

#### Scenario: Sin duplicar
- **GIVEN** un backfill ya persistido y un incremental que solapa 2 días con un valor corregido
- **WHEN** se corre el incremental dos veces seguidas
- **THEN** hay una sola fila por `(estacion, timestamp)`, el valor corregido gana y las filas fuera del solape no cambian

### Requirement: Corrida manual desde local
La ingesta SHALL poder correrse desde el contenedor dev con las llaves de `sinca-local`, escribiendo en `s3://sinca-data` con `--out`: el backfill una vez y el incremental antes de entrenar. La ingesta NO SHALL requerir recursos de cómputo en AWS, porque SINCA bloquea las IPs de AWS.

#### Scenario: Backfill local
- **WHEN** se corre `python -m sinca.ingest --mode backfill --from 2021-01-01 --out s3://sinca-data` en el contenedor dev
- **THEN** las 6 series quedan en `validated/` desde 2021-01 y el CLI imprime `RESULTADO exit=<n>`

### Requirement: Estado de datos
`scripts/estado_datos.py` SHALL mostrar, por cada una de las 6 series, la primera y la última fecha con dato, la cantidad de filas, los duplicados (filas con `(estacion, timestamp)` repetido en `validated/`), la cantidad de cuarentenas y los motivos agregados. SHALL aceptar `--out` igual que el CLI y funcionar con las llaves de `sinca-local`.

#### Scenario: Datos locales
- **GIVEN** un `Store` local con datos de una estación
- **WHEN** se corre el script con `--out`
- **THEN** imprime una línea por serie con fechas, filas, duplicados, cuarentenas y motivos

#### Scenario: Duplicados
- **GIVEN** un `Store` sembrado con una clave `(estacion, timestamp)` repetida
- **WHEN** se corre el script
- **THEN** la serie muestra 1 duplicado; sin repetidos, muestra 0

### Requirement: Imagen de ingesta
`docker/ingest.Dockerfile` SHALL construir una imagen `python:3.12-slim` con el extra `ingest` y entrypoint `python -m sinca.ingest`. La imagen publicada en el ECR `sinca-scraper` se conserva; el flujo actual no la usa (se corre desde el contenedor dev).

#### Scenario: Imagen responde
- **WHEN** se corre la imagen con `--help`
- **THEN** muestra los argumentos del CLI

