## ADDED Requirements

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
