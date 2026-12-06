## ADDED Requirements

### Requirement: Push de la imagen con las llaves de `sinca-local`
`campaign.py ecr-login --registro` SHALL imprimir una línea con el registro de ECR (sin esquema) y `--password` una línea con la contraseña del token de `get_authorization_token`; ambos corren en el contenedor con las llaves de `sinca-local`, sin escribir archivos, y sin flag SHALL fallar sin imprimir el token. `scripts/push_image.ps1 <sha>` SHALL correr en el host, pasar la salida de `ecr-login --password` por pipe directo a `docker login --password-stdin` (sin variable, argumento, impresión ni registro de la contraseña), hacer `docker tag` y `docker push` de `sinca-train:<sha>` al repo `sinca-train` del registro, y terminar con código distinto de cero si no existe la imagen local, falla el login o falla el push. Ni el script ni los comandos que imprime `campaign.py build` SHALL usar `desareca_dev` ni `terraform`, y ningún archivo versionado SHALL contener el Account ID. El repo `sinca-train` SHALL ser `IMMUTABLE`: un push a un tag existente falla y no se reintenta.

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

### Requirement: Tiempos de las corridas en `status`
`campaign.py status` SHALL incluir por corrida `tiempo_s` (`TrainingTimeInSeconds`) y `facturable_s` (`BillableTimeInSeconds`) del job; `null` si el job no existe o no ha terminado. `lote-status` SHALL heredarlos.

#### Scenario: Job terminado
- **GIVEN** un job `Completed` con 3600 s de entrenamiento y 3600 s facturables
- **WHEN** se consulta `status`
- **THEN** la corrida trae `tiempo_s` = 3600 y `facturable_s` = 3600

#### Scenario: Job en curso o no iniciado
- **WHEN** el job está `InProgress` o no existe
- **THEN** `tiempo_s` y `facturable_s` son `null`
