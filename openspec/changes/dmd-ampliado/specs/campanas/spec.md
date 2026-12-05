## ADDED Requirements

### Requirement: Push de la imagen con las llaves de `sinca-local`
`campaign.py ecr-login` SHALL correr en el contenedor con las llaves de `sinca-local` e imprimir exactamente 2 líneas: el registro de ECR (sin esquema) y la contraseña del token de `get_authorization_token`, sin escribir archivos. `scripts/push_image.ps1 <sha>` SHALL correr en el host, tomar esas 2 líneas, hacer `docker login`, `docker tag` y `docker push` de `sinca-train:<sha>` al repo `sinca-train` del registro, y terminar con código distinto de cero si no existe la imagen local o falla el login. Ni el script ni los comandos que imprime `campaign.py build` SHALL usar `desareca_dev` ni `terraform`, y ningún archivo versionado SHALL contener el Account ID.

#### Scenario: Login
- **GIVEN** un cliente ECR de prueba que devuelve un token `AWS:<clave>` y un `proxyEndpoint` con `https://`
- **WHEN** se corre `ecr-login`
- **THEN** imprime el registro sin `https://` en la primera línea y `<clave>` en la segunda, y nada más

#### Scenario: Build imprime el push nuevo
- **WHEN** `campaign.py build` termina
- **THEN** imprime el comando de `push_image.ps1` con el SHA y ninguna línea contiene `desareca_dev` ni `terraform`

#### Scenario: Sin imagen local
- **WHEN** se corre `push_image.ps1` con un SHA sin imagen construida
- **THEN** termina con código distinto de cero y no hace `docker push`

### Requirement: Tiempos de las corridas en `status`
`campaign.py status` SHALL incluir por corrida `tiempo_s` (`TrainingTimeInSeconds`) y `facturable_s` (`BillableTimeInSeconds`) del job; `null` si el job no existe o no ha terminado. `lote-status` SHALL heredarlos.

#### Scenario: Job terminado
- **GIVEN** un job `Completed` con 3600 s de entrenamiento y 3600 s facturables
- **WHEN** se consulta `status`
- **THEN** la corrida trae `tiempo_s` = 3600 y `facturable_s` = 3600

#### Scenario: Job en curso o no iniciado
- **WHEN** el job está `InProgress` o no existe
- **THEN** `tiempo_s` y `facturable_s` son `null`
