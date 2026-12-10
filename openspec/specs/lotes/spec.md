# lotes Specification

## Purpose
TBD - created by archiving change lote-campanas. Update Purpose after archive.
## Requirements
### Requirement: Lanzamiento de un lote
`campaign.py lote <spec>... --image-tag <tag> [--concurrencia N] [--nombre X]` SHALL generar el id del lote con el formato de D18 (`<nombre>-<yyyymmdd>-<hhmm>`, `nombre` por defecto `lote`), preparar cada campaña como `start` (subir `campaign.json` y `partition.parquet` a `training/<campaña>/`), subir `lotes/<lote>/lote.json` e iniciar la ejecución de `sinca-lote` con el id del lote como nombre, y SHALL volver sin esperar. `concurrencia` SHALL ser un entero ≥ 1 y valer 1 por defecto. SHALL validar todas las specs antes de subir nada y rechazar nombres de spec repetidos y un prefijo `lotes/<lote>/` ya existente.

#### Scenario: Lote de tres campañas
- **WHEN** se lanza un lote con 3 specs
- **THEN** existen `lote.json` y los 3 `campaign.json`, la ejecución de `sinca-lote` queda en curso y el comando termina sin esperar

#### Scenario: Concurrencia por defecto
- **WHEN** no se pasa `--concurrencia`
- **THEN** la entrada de la madre lleva `concurrencia` 1

#### Scenario: Spec inválida
- **WHEN** una de las specs tiene un nombre inválido o repetido
- **THEN** el comando termina con error antes de subir nada e inicia ninguna ejecución

#### Scenario: Lote repetido
- **WHEN** `lotes/<lote>/` ya tiene objetos
- **THEN** el comando termina con error y no inicia ejecución

### Requirement: Madre `sinca-lote`
La state machine `sinca-lote` SHALL recibir `{lote, concurrencia, campanas}` y lanzar una ejecución de `sinca-campaign` por campaña con `startExecution.sync:2`, con el id de la campaña como nombre de la ejecución y a lo más `concurrencia` campañas a la vez, sin usar Lambda. Una campaña cuya ejecución falla NO SHALL detener a las demás.

#### Scenario: Concurrencia 1
- **WHEN** el lote tiene `concurrencia` 1 y dos campañas
- **THEN** la segunda campaña empieza después de que termina la primera

#### Scenario: Una campaña falla
- **WHEN** una de tres campañas falla
- **THEN** las otras dos se ejecutan y el lote termina con su resumen

### Requirement: Resumen del lote
Al terminar, `sinca-lote` SHALL escribir `lotes/<lote>/resumen.json` en JSON de una sola codificación, con `lote`, un `estado` global y, por campaña, `campana`, `estado` (`COMPLETA`, `PARCIAL`, `FALLIDA` o `ERROR`), `ejecucion`, `error` y `causa`. El `estado` del lote SHALL ser `COMPLETA` si todas las campañas están `COMPLETA`, `FALLIDA` si ninguna está `COMPLETA` ni `PARCIAL`, y `PARCIAL` en los demás casos. Una campaña cuya ejecución falla SHALL figurar `ERROR` con su error.

#### Scenario: Lote parcial
- **WHEN** `lote-a` y `lote-b` terminan `COMPLETA` y `fallo-total` termina `FALLIDA`
- **THEN** `resumen.json` tiene las 3 campañas con esos estados y `estado` `PARCIAL`

#### Scenario: Lote completo
- **WHEN** todas las campañas terminan `COMPLETA`
- **THEN** `estado` es `COMPLETA`

#### Scenario: Una sola codificación
- **WHEN** se lee `resumen.json` con `json.loads`
- **THEN** el resultado es un objeto, no un texto

### Requirement: Estado de un lote
`campaign.py lote-status <lote>` SHALL mostrar el estado de la ejecución de `sinca-lote`, el estado de cada campaña del lote y, si existe, el resumen. Una campaña cuya ejecución aún no empezó SHALL figurar `en_espera`.

#### Scenario: Lote en curso
- **WHEN** la madre está `RUNNING` con una campaña en ejecución y otra en cola
- **THEN** `lote-status` muestra la primera con su estado y la segunda `en_espera`

#### Scenario: Lote terminado
- **WHEN** existe `lotes/<lote>/resumen.json`
- **THEN** `lote-status` lo incluye en la salida

### Requirement: Guardia contra lotes simultáneos
`campaign.py lote` SHALL negarse a lanzar si hay un lote con ejecución `RUNNING` en `sinca-lote`, salvo con `--forzar`. SHALL revisar los lotes que tienen `lotes/<lote>/lote.json` y no tienen `resumen.json`, consultando la ejecución de cada uno. SHALL correr después de validar las specs y antes de subir nada. Un lote cuya ejecución terminó (`SUCCEEDED`, `FAILED`, `ABORTED`, `TIMED_OUT`) o no existe NO SHALL bloquear. Un error al consultar que no sea "no existe" SHALL bloquear.

#### Scenario: Hay un lote corriendo
- **WHEN** existe un lote sin `resumen.json` con ejecución `RUNNING` y se corre `lote`
- **THEN** el comando termina con error que nombra el lote, no sube nada y no inicia ejecución

#### Scenario: Lote terminado o fallido
- **WHEN** los lotes anteriores tienen `resumen.json`, o su ejecución está `FAILED` o `ABORTED`, o no existe
- **THEN** el lote se lanza

#### Scenario: No se puede verificar
- **WHEN** la consulta de una ejecución falla con un error distinto de "no existe"
- **THEN** el comando termina con error y no lanza

#### Scenario: Bandera explícita
- **WHEN** hay un lote `RUNNING` y se corre `lote --forzar`
- **THEN** el lote se lanza sin revisar

