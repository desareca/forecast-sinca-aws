## ADDED Requirements

### Requirement: Tarea Fargate de ingesta
Terraform SHALL crear el cluster ECS `sinca-scraper` y una task definition `sinca-scraper` (0.5 vCPU, 1 GB, imagen `sinca-scraper:latest`, `INGEST_OUT=s3://sinca-data`), con log group `/ecs/sinca-scraper` y un security group `sinca-scraper` solo con egress, en la VPC por defecto. No SHALL haber servicio ECS.

#### Scenario: Plan revisado
- **WHEN** se revisa el plan de Terraform
- **THEN** el security group no tiene reglas de ingress, y la task definition fija `INGEST_OUT` y 512/1024

### Requirement: Roles de la tarea acotados
El rol de tarea SHALL permitir `GetObject` y `PutObject` solo sobre `raw/*`, `validated/*` y `quarantine/*` de `sinca-data`, y `ListBucket` con condición `s3:prefix` sobre esos tres prefijos. El rol de ejecución SHALL permitir solo el pull de `sinca-scraper` y escribir en su log group. Ningún rol SHALL tener `DeleteObject`, `*FullAccess` ni `AdministratorAccess`.

#### Scenario: Acciones de S3 acotadas
- **WHEN** se revisa el plan de los roles
- **THEN** ninguna acción de S3 apunta fuera de `raw/*`, `validated/*` y `quarantine/*`, y no hay `DeleteObject`

### Requirement: Schedule diario de ingesta
Un schedule de EventBridge Scheduler `sinca-scraper` SHALL lanzar la tarea todos los días a las 01:00 `America/Santiago`. El rol del scheduler SHALL permitir `ecs:RunTask` sobre todas las revisiones de la task definition (`arn_without_revision:*`) y `iam:PassRole` solo de los dos roles de la tarea. La expresión SHALL poder reemplazarse por una variable para una prueba one-shot con `at(...)`.

#### Scenario: Lanzamiento one-shot
- **GIVEN** el schedule con una expresión `at(...)` a pocos minutos
- **WHEN** llega la hora
- **THEN** se lanza una tarea en el cluster `sinca-scraper` y la DLQ sigue vacía

### Requirement: DLQ del schedule
Una cola SQS `sinca-scraper-dlq` con retención de 14 días SHALL recibir los eventos que el scheduler no pueda entregar. El rol del scheduler SHALL tener `sqs:SendMessage` sobre esa cola y el target SHALL declarar `dead_letter_config`. La DLQ cubre fallos al lanzar la tarea, no tareas que arrancan y se caen (eso lo cubren `estado_datos.py` y el código de salida).

#### Scenario: DLQ configurada
- **WHEN** se revisa el plan del schedule
- **THEN** el target tiene `dead_letter_config` apuntando a `sinca-scraper-dlq` y la retención es 1209600 s
