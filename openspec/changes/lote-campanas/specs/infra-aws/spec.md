## MODIFIED Requirements

### Requirement: Usuario `sinca-local` de mínimo privilegio
El usuario `sinca-local` SHALL tener solo acceso de lectura, escritura y listado en `sinca-data`; `Describe`, `Stop` y listado de Training Jobs `sinca-*`; `StartExecution` y `DescribeExecution` únicamente de las state machines `sinca-campaign` y `sinca-lote`; y lectura de logs de Training Jobs. No SHALL crear Training Jobs, ni tener `iam:PassRole`, `StopExecution`, `DeleteObject`, políticas `*FullAccess` ni `AdministratorAccess`. Sus llaves SHALL crearse fuera de Terraform.

#### Scenario: Identidad correcta
- **WHEN** el contenedor dev corre `aws sts get-caller-identity` con las llaves de `.env`
- **THEN** el ARN devuelto es el del usuario `sinca-local`

#### Scenario: Sin secretos en el estado
- **WHEN** se revisa el state y los outputs de Terraform
- **THEN** no hay llaves de acceso de `sinca-local`

#### Scenario: Sin crear jobs
- **WHEN** se revisa el plan de Terraform del usuario
- **THEN** no hay `sagemaker:CreateTrainingJob` ni `iam:PassRole`, y `states:*` apunta solo a `sinca-campaign` y `sinca-lote`

## ADDED Requirements

### Requirement: State machine de lotes y su rol
Terraform SHALL crear la state machine `sinca-lote` y su rol. El rol SHALL poder iniciar la state machine `sinca-campaign`, consultar y detener sus ejecuciones, usar la regla gestionada de eventos de Step Functions que requiere `.sync` y escribir solo `lotes/*/resumen.json` en `sinca-data`. No SHALL crear Training Jobs, ni tener `*FullAccess` ni `AdministratorAccess`.

#### Scenario: Plan revisado
- **WHEN** se revisa el plan de Terraform del rol
- **THEN** `states:StartExecution` apunta solo a `sinca-campaign`, las acciones de S3 apuntan solo a `lotes/*/resumen.json` y no hay permisos de SageMaker

#### Scenario: Definición válida
- **WHEN** se valida la definición con `aws stepfunctions validate-state-machine-definition`
- **THEN** el resultado es `OK`
