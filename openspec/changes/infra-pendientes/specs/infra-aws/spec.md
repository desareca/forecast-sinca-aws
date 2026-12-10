## MODIFIED Requirements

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
