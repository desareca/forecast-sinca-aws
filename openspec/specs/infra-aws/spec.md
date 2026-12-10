# infra-aws

## Purpose

Infraestructura base en AWS para el pipeline de forecast SINCA: estado remoto de Terraform, bucket de datos, repos de imágenes, identidad local de mínimo privilegio y rol de Training Job.
## Requirements
### Requirement: Estado remoto de Terraform
El estado de `infra/` SHALL vivir en `desareca-tfstate` bajo `forecast-sinca-aws/`, con bloqueo nativo de S3 y sin tabla DynamoDB.

#### Scenario: Plan sin cambios
- **WHEN** se corre `terraform plan` en `infra/` después del último apply
- **THEN** el resultado es "No changes"

### Requirement: Bucket de datos privado y versionado
El bucket `sinca-data` SHALL bloquear todo acceso público, tener versioning y expirar versiones no vigentes a los 30 días.

#### Scenario: Bucket accesible para el usuario local
- **WHEN** el contenedor dev corre `aws s3 ls s3://sinca-data/` con las llaves de `.env`
- **THEN** el comando termina sin error

### Requirement: Repos ECR con retención
Los repos `sinca-scraper` y `sinca-train` SHALL existir con escaneo al subir y conservar solo las últimas 10 imágenes.

#### Scenario: Repos creados
- **WHEN** se listan los repos ECR de la cuenta
- **THEN** aparecen `sinca-scraper` y `sinca-train`

### Requirement: Usuario `sinca-local` de mínimo privilegio
El usuario `sinca-local` SHALL tener solo acceso de lectura, escritura y listado en `sinca-data`; `Describe`, `Stop` y listado de Training Jobs `sinca-*`; `StartExecution` y `DescribeExecution` únicamente de las state machines `sinca-campaign` y `sinca-lote`; `StopExecution` únicamente de las ejecuciones de `sinca-campaign` y `sinca-lote`; y lectura de logs de Training Jobs. No SHALL crear Training Jobs, ni tener `iam:PassRole`, `states:ListExecutions`, `DeleteObject`, políticas `*FullAccess` ni `AdministratorAccess`. Sus llaves SHALL crearse fuera de Terraform.

#### Scenario: Identidad correcta
- **WHEN** el contenedor dev corre `aws sts get-caller-identity` con las llaves de `.env`
- **THEN** el ARN devuelto es el del usuario `sinca-local`

#### Scenario: Sin secretos en el estado
- **WHEN** se revisa el state y los outputs de Terraform
- **THEN** no hay llaves de acceso de `sinca-local`

#### Scenario: Sin crear jobs
- **WHEN** se revisa el plan de Terraform del usuario
- **THEN** no hay `sagemaker:CreateTrainingJob` ni `iam:PassRole`, y `states:*` apunta solo a `sinca-campaign` y `sinca-lote`

#### Scenario: Detener solo lo acotado
- **WHEN** se simula `states:StopExecution` de `sinca-local` sobre una ejecución de `sinca-lote`, una de `sinca-campaign` y una de otra state machine
- **THEN** las dos primeras quedan permitidas y la tercera denegada

### Requirement: Rol de Training Job acotado
El rol `sinca-training` SHALL ser asumible solo por SageMaker, leer únicamente `validated/*`, leer y escribir únicamente `training/*` en `sinca-data`, bajar imágenes solo de `sinca-train`, escribir logs en `/aws/sagemaker/*` y publicar métricas en CloudWatch.

#### Scenario: Plan revisado
- **WHEN** se revisa el plan de Terraform del rol
- **THEN** ninguna acción de S3 apunta fuera de `validated/*` y `training/*`, y no hay permisos de IAM

### Requirement: Cliente AWS en el entorno dev
El extra `dev` de `pyproject.toml` SHALL incluir `awscli`, de modo que la imagen del contenedor dev traiga el comando `aws`.

#### Scenario: Comando disponible
- **WHEN** se reconstruye la imagen y se corre `aws --version` en el contenedor dev
- **THEN** el comando responde con una versión

### Requirement: State machine de campañas y su rol
Terraform SHALL crear la state machine `sinca-campaign` y su rol. El rol SHALL poder crear, consultar y detener Training Jobs `sinca-*`, pasar únicamente el rol `sinca-training` a SageMaker, usar la regla gestionada de eventos de SageMaker que requiere `.sync` y escribir solo `training/*/resumen.json` en `sinca-data`. No SHALL tener `*FullAccess` ni `AdministratorAccess`.

#### Scenario: Plan revisado
- **WHEN** se revisa el plan de Terraform del rol
- **THEN** las acciones de S3 apuntan solo a `training/*/resumen.json` y `iam:PassRole` apunta solo a `sinca-training`

#### Scenario: Definición válida
- **WHEN** se valida la definición con `aws stepfunctions validate-state-machine-definition`
- **THEN** el resultado es `OK`

### Requirement: Retención de logs de Training Jobs
El log group `/aws/sagemaker/TrainingJobs` SHALL existir, gestionado por Terraform, con retención de 30 días.

#### Scenario: Retención aplicada
- **WHEN** se describe el log group
- **THEN** `retentionInDays` es 30

### Requirement: Cliente MLflow en el entorno dev
El extra `dev` de `pyproject.toml` SHALL incluir `mlflow==3.1.0`, la misma versión del servidor, para que `import_run.py` corra en el contenedor dev.

#### Scenario: Cliente disponible
- **WHEN** se reconstruye la imagen y se corre `python -c "import mlflow; print(mlflow.__version__)"` en el contenedor dev
- **THEN** imprime `3.1.0`

### Requirement: State machine de lotes y su rol
Terraform SHALL crear la state machine `sinca-lote` y su rol. El rol SHALL poder iniciar la state machine `sinca-campaign`, consultar y detener sus ejecuciones, usar la regla gestionada de eventos de Step Functions que requiere `.sync` y escribir solo `lotes/*/resumen.json` en `sinca-data`. No SHALL crear Training Jobs, ni tener `*FullAccess` ni `AdministratorAccess`.

#### Scenario: Plan revisado
- **WHEN** se revisa el plan de Terraform del rol
- **THEN** `states:StartExecution` apunta solo a `sinca-campaign`, las acciones de S3 apuntan solo a `lotes/*/resumen.json` y no hay permisos de SageMaker

#### Scenario: Definición válida
- **WHEN** se valida la definición con `aws stepfunctions validate-state-machine-definition`
- **THEN** el resultado es `OK`

