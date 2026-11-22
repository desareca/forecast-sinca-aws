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
El usuario `sinca-local` SHALL tener solo acceso de lectura, escritura y listado en `sinca-data`, gestión de Training Jobs `sinca-*` con `iam:PassRole` del rol de training únicamente, y lectura de logs de Training Jobs. No SHALL tener `DeleteObject`, políticas `*FullAccess` ni `AdministratorAccess`. Sus llaves SHALL crearse fuera de Terraform.

#### Scenario: Identidad correcta
- **WHEN** el contenedor dev corre `aws sts get-caller-identity` con las llaves de `.env`
- **THEN** el ARN devuelto es el del usuario `sinca-local`

#### Scenario: Sin secretos en el estado
- **WHEN** se revisa el state y los outputs de Terraform
- **THEN** no hay llaves de acceso de `sinca-local`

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
