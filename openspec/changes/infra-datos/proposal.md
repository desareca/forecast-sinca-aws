## Why

Los changes siguientes (ingesta, baseline) necesitan dónde guardar datos, dónde subir imágenes y credenciales mínimas. La cuenta está vacía y el bucket de estado de Terraform no existe.

## What Changes

- Bucket de estado `desareca-tfstate` (creado a mano por el operador) y backend S3 con `use_lockfile`.
- Terraform en `infra/`: bucket `sinca-data` (versioning, expiración de versiones viejas a 30 días), repos ECR `sinca-scraper` y `sinca-train` (últimas 10 imágenes).
- IAM: usuario `sinca-local` (S3 en `sinca-data`, Training Jobs, PassRole del rol de training, logs) y rol del Training Job (lee `validated/*`, escribe `training/*`, pull de `sinca-train`, logs).
- Llaves de `sinca-local` creadas por el operador fuera de Terraform y guardadas en `.env`.
- `awscli` en el extra `dev` de `pyproject.toml`.
- `decisions.md` §7: 003-ingesta absorbe ECS, schedule y DLQ.

## Capabilities

### New Capabilities
- `infra-aws`: backend de Terraform, bucket de datos, repos ECR e IAM de acceso local y de entrenamiento.

### Modified Capabilities
<!-- ninguna -->

## Impact

- Nueva carpeta `infra/`; cambios en `pyproject.toml` y `decisions.md`.
- Recursos AWS en `us-east-1`, cuenta personal.
- Sin costo relevante (S3 y ECR vacíos).

## Criterio de cierre

1. `terraform plan` en `infra/` dice "No changes".
2. Desde el contenedor dev, con las llaves de `.env`:
   - `aws sts get-caller-identity` devuelve el usuario `sinca-local`.
   - `aws s3 ls s3://sinca-data/` termina sin error.

## Fuera de alcance

ECS, schedule, DLQ, Step Functions y Lambda (van en 003 y después). Permisos de ECR para `sinca-local` (el push lo hace el operador desde el host). Tag y código de aplicación.
