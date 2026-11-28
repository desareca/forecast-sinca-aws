## MODIFIED Requirements

### Requirement: Campaña en Step Functions
La state machine `sinca-campaign` SHALL lanzar un Training Job por corrida con `MaxConcurrency` 6, `ml.m5.large` on-demand por defecto (spot si la campaña lo pide) y un `MaxRuntimeInSeconds` por job. Una corrida que falla NO SHALL detener a las demás. Al terminar SHALL escribir `training/<campaña>/resumen.json` con el estado de cada corrida y un `estado` global (`COMPLETA` si ninguna corrida falló, `PARCIAL` si alguna falló y otra terminó bien, `FALLIDA` si ninguna terminó bien), sin usar Lambda.

#### Scenario: Una corrida falla
- **WHEN** una de dos corridas tiene un modelo inexistente
- **THEN** la ejecución termina, la válida figura `SUCCEEDED` y la inválida `FAILED` con su error en `resumen.json`, y `estado` es `PARCIAL`

#### Scenario: Campaña completa
- **WHEN** las 6 corridas terminan bien
- **THEN** `resumen.json` tiene 6 corridas `SUCCEEDED`, `estado` `COMPLETA`, y sus salidas están en `training/<campaña>/<run>/`

#### Scenario: Corrida cortada por timeout
- **WHEN** un job supera `MaxRuntimeInSeconds` y otra corrida terminó bien
- **THEN** su corrida figura `FAILED` y `estado` es `PARCIAL`

#### Scenario: Fallan todas
- **WHEN** todas las corridas fallan (por ejemplo, todas cortadas por timeout)
- **THEN** `estado` es `FALLIDA`

### Requirement: Importación idempotente a MLflow
`import_run.py <campaña>` SHALL bajar la campaña a `data/training/<campaña>/` (incluido `descartes.json`; si S3 no lo tiene, SHALL dejar uno vacío solo en `data/`, sin subirlo), calcular y guardar `metricas.parquet` en S3 y local con todos los runs (un descarte no lo recalcula), y registrar en MLflow un experimento por campaña con un run por serie y un run `_campaña`. Repetir el import NO SHALL duplicar runs. Una corrida fallida SHALL quedar como run `FAILED` con su error. Sin `--incluir-descartes`, el MLflow SHALL reflejar los descartes: una campaña descartada no figura (su experimento se borra si existía y no se crea), un run descartado no figura y, mientras haya runs descartados, tampoco el run `_campaña`. Con `--incluir-descartes`, lo borrado por descarte SHALL restaurarse.

#### Scenario: Primer import
- **WHEN** se importa una campaña de 6 series
- **THEN** MLflow muestra 7 runs en el experimento de la campaña

#### Scenario: Repetir el import
- **WHEN** se corre otra vez el mismo comando
- **THEN** el experimento sigue con 7 runs

#### Scenario: Corrida fallida
- **WHEN** `resumen.json` marca una corrida `FAILED`
- **THEN** su run en MLflow tiene estado `FAILED` y el error como tag

#### Scenario: Campaña descartada ya importada
- **WHEN** la campaña tiene `descartes.json` con `campana` y se corre `import_run.py <campaña>`
- **THEN** su experimento deja de aparecer en MLflow y nada se borra de S3

#### Scenario: Run descartado
- **WHEN** se descarta el run `pm25-enc` y se reimporta
- **THEN** MLflow muestra 5 runs de serie y ningún `_campaña`

#### Scenario: Campaña sin descartes
- **WHEN** se importa una campaña sin `descartes.json` en S3
- **THEN** `data/training/<campaña>/descartes.json` queda vacío y S3 no cambia

#### Scenario: Restaurar con el flag
- **WHEN** se corre `import_run.py <campaña> --incluir-descartes` sobre una campaña descartada
- **THEN** el experimento y sus 7 runs vuelven a aparecer en MLflow sin duplicarse
