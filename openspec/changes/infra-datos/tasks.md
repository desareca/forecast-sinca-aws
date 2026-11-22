## Tramo 1 - Backend y esqueleto de `infra/`

- [x] 1.1 [OPERADOR] Crear el bucket de estado. Confirmar al terminar:
  ```powershell
  aws s3api create-bucket --bucket desareca-tfstate --region us-east-1 --profile desareca_dev
  aws s3api put-bucket-versioning --bucket desareca-tfstate --versioning-configuration Status=Enabled --profile desareca_dev
  aws s3api put-public-access-block --bucket desareca-tfstate --public-access-block-configuration BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true --profile desareca_dev
  ```
- [x] 1.2 Crear `infra/backend.tf` y `infra/providers.tf` según design.md (decisión 2): backend S3 con `use_lockfile`, provider `aws ~> 6.0` con profile `desareca_dev`, `aws_caller_identity` y `aws_region`.
- [x] 1.3 Correr `terraform init` en `infra/` (host) y commitear `.terraform.lock.hcl`.
- [x] 1.4 Correr `terraform fmt -check`, `validate` y `plan` (debe dar "No changes" con configuración vacía).

> Traspaso: bucket `desareca-tfstate` creado y backend S3 (`use_lockfile`) funcionando; `infra/backend.tf`, `providers.tf` y lock commiteados. `fmt`, `validate` y `plan` dan "No changes"; tests verdes. Sigue Tramo 2: `buckets.tf`, `ecr.tf`, `outputs.tf` y parada `[OPERADOR]` en 2.4. Desvío: no hay `make` en el host, los tests se corren con `docker compose run --rm dev pytest -q`.

## Tramo 2 - `sinca-data` y ECR

- [x] 2.1 Crear `infra/buckets.tf`: `sinca-data` con bloqueo de acceso público, versioning y expiración de versiones no vigentes a 30 días.
- [x] 2.2 Crear `infra/ecr.tf`: repos `sinca-scraper` y `sinca-train` (tags mutables, `scan_on_push`) con política que conserva las últimas 10 imágenes. Crear `infra/outputs.tf` con nombre del bucket y URLs de los repos.
- [x] 2.3 Correr `terraform fmt`, `validate` y `plan`. Revisar que el plan solo cree bucket, sus 3 configuraciones, 2 repos y 2 políticas.
- [x] 2.4 [OPERADOR] Aplicar. Confirmar al terminar:
  ```powershell
  cd infra; terraform apply
  ```
- [x] 2.5 Verificar con `aws s3 ls --profile desareca_dev` y `aws ecr describe-repositories --profile desareca_dev` que existen `sinca-data`, `sinca-scraper` y `sinca-train`.

> Traspaso: `sinca-data` (bloqueo público, versioning, expiración 30 días), `sinca-scraper` y `sinca-train` (scan_on_push, últimas 10 imágenes) aplicados y verificados por CLI. `fmt`/`validate` OK y tests verdes; el plan quedó en 8 recursos antes del apply. Sigue Tramo 3: `iam-training.tf`, `iam-local.tf` y outputs IAM, con paradas `[OPERADOR]` en 3.5 y 3.6. Sin desvíos nuevos.

## Tramo 3 - IAM y llaves

- [x] 3.1 Crear `infra/iam-training.tf`: rol `sinca-training` y su política inline (design.md, decisión 7).
- [x] 3.2 Crear `infra/iam-local.tf`: usuario `sinca-local` y su política inline (design.md, decisión 5). Sin recurso `aws_iam_access_key`.
- [x] 3.3 Agregar a `infra/outputs.tf` el ARN del rol de training y el nombre del usuario.
- [x] 3.4 Correr `terraform fmt`, `validate` y `plan`. Revisar que no haya `*FullAccess` ni `AdministratorAccess`, y que los únicos `Resource: "*"` sean `ecr:GetAuthorizationToken`, `sagemaker:ListTrainingJobs` y `cloudwatch:PutMetricData`. Los ARN de logs terminan en `:*`.
- [x] 3.5 [OPERADOR] Aplicar. Confirmar al terminar:
  ```powershell
  cd infra; terraform apply
  ```
- [x] 3.6 [OPERADOR] Crear las llaves y pegarlas en `.env` (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`). No compartir el secreto en chat ni commits:
  ```powershell
  aws iam create-access-key --user-name sinca-local --profile desareca_dev
  ```

> Traspaso: rol `sinca-training` (S3 `validated/*` lectura y `training/*` lectura/escritura, ListBucket con `s3:prefix`, pull de `sinca-train`, logs `/aws/sagemaker/*:*`, `cloudwatch:PutMetricData`) y usuario `sinca-local` (S3 sin `DeleteObject`, Training Jobs `sinca-*`, `iam:PassRole` con condición, logs de TrainingJobs) aplicados; llaves activas en `.env`. `fmt`/`validate` OK, `plan` en "No changes" y tests verdes. Sigue Tramo 4: `awscli` en el extra `dev`, rebuild y verificación de cierre. Sin desvíos nuevos.

## Tramo 4 - Cliente AWS en dev y cierre

- [x] 4.1 Agregar `awscli` al extra `dev` de `pyproject.toml`; correr `make build` y `make test`. Verificar `docker compose run --rm dev aws --version`.
- [x] 4.2 Correr `terraform plan` con el directorio de trabajo en `infra/`: debe dar "No changes".
- [x] 4.3 Verificar el criterio de cierre desde el contenedor dev con las llaves de `.env`:
  ```powershell
  docker compose run --rm dev aws sts get-caller-identity
  docker compose run --rm dev aws s3 ls s3://sinca-data/
  ```
  El primero debe mostrar el usuario `sinca-local`; el segundo termina sin error.
> Traspaso: `awscli` agregado al extra `dev`, imagen reconstruida (`aws-cli/1.46.3`) y tests verdes; `terraform plan` en "No changes" y verificación de cierre OK (`get-caller-identity` = `sinca-local`, `s3 ls s3://sinca-data/` sin error). Tramo 4 completo; el change queda listo para `/opsx-archive` y tag `002-infra-datos`. Desvío: sin `make` en el host, se usó `docker compose build dev` y `docker compose run --rm dev pytest -q`.

## Notas de implementación
