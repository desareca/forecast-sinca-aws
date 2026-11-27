## MODIFIED Requirements

### Requirement: Usuario `sinca-local` de mínimo privilegio
El usuario `sinca-local` SHALL tener solo acceso de lectura, escritura y listado en `sinca-data`; `Describe`, `Stop` y listado de Training Jobs `sinca-*`; `StartExecution` y `DescribeExecution` únicamente de la state machine `sinca-campaign`; y lectura de logs de Training Jobs. No SHALL crear Training Jobs, ni tener `iam:PassRole`, `DeleteObject`, políticas `*FullAccess` ni `AdministratorAccess`. Sus llaves SHALL crearse fuera de Terraform.

#### Scenario: Identidad correcta
- **WHEN** el contenedor dev corre `aws sts get-caller-identity` con las llaves de `.env`
- **THEN** el ARN devuelto es el del usuario `sinca-local`

#### Scenario: Sin secretos en el estado
- **WHEN** se revisa el state y los outputs de Terraform
- **THEN** no hay llaves de acceso de `sinca-local`

#### Scenario: Sin crear jobs
- **WHEN** se revisa el plan de Terraform del usuario
- **THEN** no hay `sagemaker:CreateTrainingJob` ni `iam:PassRole`, y `states:*` apunta solo a `sinca-campaign`

## ADDED Requirements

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
