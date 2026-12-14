# campanas

## Purpose

Campañas de experimentos en AWS: imagen trazable, lanzamiento con Step Functions, un Training Job por serie y la importación idempotente a MLflow.
## Requirements
### Requirement: Construcción de la imagen trazable
`campaign.py build` SHALL construir la imagen `sinca-train` con el SHA del commit como tag y como `GIT_SHA`, y SHALL fallar si el árbol de git tiene cambios sin commitear.

#### Scenario: Árbol sucio
- **WHEN** hay cambios sin commitear y se corre `build`
- **THEN** el comando termina con error y no construye la imagen

### Requirement: Lanzamiento de una campaña
`campaign.py start <spec> --image-tag <tag>` SHALL generar el id `<nombre>-<yyyymmdd>-<hhmm>` (hora local, minúsculas, dígitos y guiones, máx. 40 caracteres), subir `campaign.json` y `partition.parquet` a `training/<campaña>/`, e iniciar la ejecución de `sinca-campaign` con ese id como nombre. SHALL rechazar un id cuyo prefijo ya exista. `campaign.json` SHALL registrar la config por corrida, el tag y SHA, y por serie el último timestamp y las filas no nulas de `validated/` al lanzar. Una spec con `series: "zona"` SHALL lanzar una sola corrida `zona` y registrar la foto de datos de las 6 series.

#### Scenario: Lanzamiento
- **WHEN** se lanza la spec de persistencia con 6 series
- **THEN** existen `campaign.json` y `partition.parquet` en S3 y la ejecución queda en curso con 6 corridas

#### Scenario: Id repetido
- **WHEN** el prefijo `training/<campaña>/` ya tiene objetos
- **THEN** `start` termina con error y no inicia ejecución

#### Scenario: Nombres de job
- **WHEN** se calcula el nombre de un job
- **THEN** es `sinca-<campaña>-<slug>` y no supera 63 caracteres

#### Scenario: Lanzamiento multiserie
- **WHEN** se lanza la spec `dmd-sin-pesos`
- **THEN** la ejecución queda en curso con 1 corrida `zona` (job `sinca-<campaña>-zona`) y `campaign.json` trae la foto de las 6 series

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

### Requirement: Estado de una campaña
`campaign.py status <campaña>` SHALL mostrar el estado de la ejecución y el estado del Training Job de cada corrida.

#### Scenario: Campaña en curso
- **WHEN** hay jobs en ejecución
- **THEN** `status` los lista con su estado y la ejecución figura `RUNNING`

### Requirement: Importación idempotente a MLflow
`import_run.py <campaña>` SHALL bajar la campaña a `data/training/<campaña>/` (incluido `descartes.json`; si S3 no lo tiene, SHALL dejar uno vacío solo en `data/`, sin subirlo), calcular y guardar `metricas.parquet` en S3 y local con todos los runs (un descarte no lo recalcula), y registrar en MLflow un experimento por campaña con un run por serie y un run `_campaña`. Repetir el import NO SHALL duplicar runs. Una corrida fallida SHALL quedar como run `FAILED` con su error. Sin `--incluir-descartes`, el MLflow SHALL reflejar los descartes: una campaña descartada no figura (su experimento se borra si existía y no se crea), un run descartado no figura y, mientras haya runs descartados, tampoco el run `_campaña`. Con `--incluir-descartes`, lo borrado por descarte SHALL restaurarse. Con una campaña multiserie, el run `zona` SHALL expandirse a sus 6 series (un run de MLflow por serie, más `_campaña`), y `modos.parquet` y `configs.json` SHALL quedar como artefactos de `_campaña`; si `zona` falló, SHALL quedar un run `zona` `FAILED` con su error y `_campaña` con el tag `incompleta`. Cuando `metricas.parquet` de S3 difiere de lo recalculado, SHALL pedir `--forzar` (operador) antes de sobrescribirlo.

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

#### Scenario: Import multiserie
- **WHEN** se importa una campaña DMD con `zona` terminada
- **THEN** MLflow muestra 7 runs (6 series y `_campaña`), `_campaña` trae `icap_zona` y repetir el import no duplica

#### Scenario: Zona fallida
- **WHEN** `resumen.json` marca `zona` `FAILED`
- **THEN** MLflow tiene un run `zona` `FAILED` con su error y `_campaña` con el tag `incompleta`

#### Scenario: Reimportar con métricas nuevas
- **WHEN** se reimporta una campaña anterior y `metricas.parquet` de S3 no trae las métricas de clasificación
- **THEN** el comando falla pidiendo `--forzar` y, con él, sobrescribe `metricas.parquet` sin tocar las predicciones

### Requirement: Campaña multiserie
Una campaña con el run `zona` SHALL terminar con `resumen.json` que traiga 1 corrida y un `estado` global calculado como en las demás (`COMPLETA`, `PARCIAL` o `FALLIDA`). El dashboard SHALL mostrarla en Modelos como cualquier campaña con `metricas.parquet` y `resumen.json`, sin cambios de código. Una campaña sin `zona/modos.parquet` ni `zona/operadores.npz` (`ae_dmd`) SHALL cargar en Modelos y quedar fuera de las páginas DMD y de su SHAP.

#### Scenario: Campaña multiserie completa
- **WHEN** la corrida `zona` termina bien
- **THEN** `resumen.json` tiene 1 corrida `SUCCEEDED` y `estado` `COMPLETA`

#### Scenario: Selector del dashboard
- **WHEN** hay una campaña DMD importada, sin descartes y `COMPLETA`
- **THEN** aparece en el selector de Modelos y sus páginas cargan sin error

#### Scenario: Campaña sin modos
- **WHEN** hay una campaña `ae_dmd` importada, sin descartes y `COMPLETA`
- **THEN** aparece en el selector de Modelos y sus páginas cargan sin error, y no aparece en las páginas DMD

### Requirement: Push de la imagen con las llaves de `sinca-local`
`campaign.py ecr-login --registro` SHALL imprimir una línea con el registro de ECR (sin esquema) y `--password` una línea con la contraseña del token de `get_authorization_token`; ambos corren en el contenedor con las llaves de `sinca-local`, sin escribir archivos, y sin flag SHALL fallar sin imprimir el token. `scripts/push_image.ps1 <sha>` SHALL correr en el host, pasar la salida de `ecr-login --password` por pipe directo a `docker login --password-stdin` (sin variable, argumento, impresión ni registro de la contraseña), hacer `docker tag` y `docker push` de `sinca-train:<sha>` al repo `sinca-train` del registro, y terminar con código distinto de cero si no existe la imagen local, falla el login o falla el push. Ni el script ni los comandos que imprime `campaign.py build` SHALL usar `desareca_dev` ni `terraform`, y ningún archivo versionado SHALL contener el Account ID. El repo `sinca-train` SHALL ser `IMMUTABLE`: un push a un tag existente falla y no se reintenta. La política de `sinca-local` SHALL permitir sobre `sinca-train`, además del push, `ecr:BatchGetImage` (Docker 29 la pide en el HEAD del manifiesto), y nada más sobre ECR ni sobre otros repos: sin `DeleteImage`, sin `GetDownloadUrlForLayer` y sin `*FullAccess`.

#### Scenario: Registro y contraseña
- **GIVEN** un cliente ECR de prueba que devuelve un token `AWS:<clave>` y un `proxyEndpoint` con `https://`
- **WHEN** se corre `ecr-login --registro` y `ecr-login --password`
- **THEN** el primero imprime solo el registro sin `https://` y el segundo imprime exactamente `<clave>` y un salto de línea, sin nada en `stderr` ni archivos nuevos

#### Scenario: Sin flag o con error
- **WHEN** se corre `ecr-login` sin flag, o el cliente lanza una excepción
- **THEN** termina con error y ni la salida ni el mensaje contienen el token

#### Scenario: La contraseña no se expone
- **WHEN** se revisa `scripts/push_image.ps1`
- **THEN** la contraseña sale de `ecr-login --password` por pipe a `docker login --password-stdin`, sin asignarse a una variable ni pasarse como argumento, y no hay `Write-Host`, `Write-Output`, `Tee-Object`, `Out-File`, `Start-Transcript` ni `Set-PSDebug`

#### Scenario: Build imprime el push nuevo
- **WHEN** `campaign.py build` termina
- **THEN** imprime el comando de `push_image.ps1` con el SHA y ninguna línea contiene `desareca_dev`, `terraform` ni una contraseña

#### Scenario: Sin imagen local
- **WHEN** se corre `push_image.ps1` con un SHA sin imagen construida
- **THEN** termina con código distinto de cero y no hace `docker push`

#### Scenario: Tag ya existente
- **WHEN** el SHA ya está en el repo `sinca-train`
- **THEN** `docker push` falla, el script termina con código distinto de cero y el implementador consulta

#### Scenario: Permisos de ECR de `sinca-local`
- **WHEN** se revisa `infra/iam-local.tf`
- **THEN** `ecr:BatchGetImage` figura solo sobre el ARN del repo `sinca-train`, junto a las 5 acciones del push, y no hay `ecr:DeleteImage`, `ecr:GetDownloadUrlForLayer` ni `ecr:*`

### Requirement: Tiempos de las corridas en `status`
`campaign.py status` SHALL incluir por corrida `tiempo_s` (`TrainingTimeInSeconds`) y `facturable_s` (`BillableTimeInSeconds`) del job; `null` si el job no existe o no ha terminado. `lote-status` SHALL heredarlos.

#### Scenario: Job terminado
- **GIVEN** un job `Completed` con 3600 s de entrenamiento y 3600 s facturables
- **WHEN** se consulta `status`
- **THEN** la corrida trae `tiempo_s` = 3600 y `facturable_s` = 3600

#### Scenario: Job en curso o no iniciado
- **WHEN** el job está `InProgress` o no existe
- **THEN** `tiempo_s` y `facturable_s` son `null`

### Requirement: Redes de campaña fuera del import por defecto
`import_run.py <campaña>` NO SHALL bajar `zona/redes/` salvo con `--con-redes`. Con la bandera SHALL bajarlas a `data/training/<campaña>/zona/redes/`. El resto del import (métricas, MLflow, descartes) NO SHALL cambiar.

#### Scenario: Sin la bandera
- **WHEN** la campaña trae `zona/redes/` con 120 archivos y se corre `import_run.py <campaña>`
- **THEN** `data/training/<campaña>/zona/` no tiene `redes/` y el resto se baja igual

#### Scenario: Con la bandera
- **WHEN** se corre `import_run.py <campaña> --con-redes`
- **THEN** los 120 archivos quedan en `data/training/<campaña>/zona/redes/`

