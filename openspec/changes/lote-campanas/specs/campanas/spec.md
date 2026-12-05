## MODIFIED Requirements

### Requirement: Campaña en Step Functions
La state machine `sinca-campaign` SHALL lanzar un Training Job por corrida con `MaxConcurrency` 6, `ml.m5.large` on-demand por defecto (spot si la campaña lo pide) y un `MaxRuntimeInSeconds` por job. Una corrida que falla NO SHALL detener a las demás. Si la creación del job falla por cuota (`SageMaker.ResourceLimitExceededException`), SHALL reintentar con espera larga (300 s, backoff 1,5, tope 1800 s, 20 intentos) antes de dar la corrida por fallida. Al terminar SHALL escribir `training/<campaña>/resumen.json` con el estado de cada corrida y un `estado` global (`COMPLETA` si ninguna corrida falló, `PARCIAL` si alguna falló y otra terminó bien, `FALLIDA` si ninguna terminó bien), sin usar Lambda, y la salida de la ejecución SHALL incluir ese `resumen`.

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

#### Scenario: Cuota agotada
- **WHEN** la creación de un job falla con `SageMaker.ResourceLimitExceededException`
- **THEN** la ejecución reintenta tras 300 s en vez de marcar la corrida `FAILED`

#### Scenario: Salida con resumen
- **WHEN** la ejecución termina
- **THEN** su salida contiene `resumen` con el `estado` global
