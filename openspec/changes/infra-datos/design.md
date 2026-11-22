## Context

La cuenta (us-east-1) está vacía: sin buckets, ECR ni roles `sinca-*`. `desareca-tfstate` no existe. El contenedor dev no trae `aws` CLI. Terraform corre en el host con el profile `desareca_dev` (v1.15.7, soporta `use_lockfile`). Referencia de forma: `../forecast-sinca-aws-ref/infra` (solo leer; no se copia SageMaker Studio, MLflow, OIDC, DynamoDB ni el bucket `sinca-mlflow`).

## Goals / Non-Goals

**Goals:** backend remoto, `sinca-data`, dos repos ECR, usuario `sinca-local` y rol de Training Job, con mínimo privilegio.

**Non-Goals:** ECS, schedule, DLQ (003); Step Functions y Lambda (su change); permisos de ECR para `sinca-local`; CI/CD.

## Decisions

1. **Bucket de estado fuera de Terraform.** Lo crea el operador con CLI (versioning y bloqueo público; el cifrado SSE-S3 ya es el default). Terraform no puede crear su propio backend.
2. **Backend fijo en `backend.tf`:** bucket `desareca-tfstate`, key `forecast-sinca-aws/terraform.tfstate`, `use_lockfile = true`, `encrypt = true`, `profile = "desareca_dev"`. El provider usa el mismo profile fijo, sin `tfvars`. Provider `aws ~> 6.0`; `.terraform.lock.hcl` se commitea.
3. **`sinca-data`:** bloqueo de acceso público, versioning y expiración de versiones no vigentes a 30 días. Sin lifecycle de objetos vigentes. `raw/` es el único registro de lo que SINCA publicó.
4. **ECR:** `sinca-scraper` y `sinca-train`, tags mutables (el tag es el SHA, pero se permite re-push), `scan_on_push`, política que conserva las últimas 10 imágenes.
5. **`sinca-local` (usuario IAM, política inline):**
   - S3 `sinca-data`: `GetObject`, `PutObject`, `ListBucket`. Sin `DeleteObject` (borrar es `[OPERADOR]`).
   - SageMaker sobre `training-job/sinca-*`: `CreateTrainingJob`, `DescribeTrainingJob`, `StopTrainingJob`, `AddTags`; `ListTrainingJobs` sobre `*` (no admite recurso).
   - `iam:PassRole` solo del rol de training, con condición `iam:PassedToService = sagemaker.amazonaws.com`.
   - Logs: `GetLogEvents` y `DescribeLogStreams` sobre `log-group:/aws/sagemaker/TrainingJobs:*`.
   - Sin ECR ni ECS. Step Functions se agrega en su change.
6. **Llaves de `sinca-local` fuera de Terraform.** El operador corre `aws iam create-access-key` y las pega en `.env`. El secreto no entra al state ni a outputs.
7. **Rol de training (`sinca-training`):** asume `sagemaker.amazonaws.com`.
   - S3: leer `validated/*` y escribir/leer `training/*` en `sinca-data`; `ListBucket` acotado con `s3:prefix`.
   - ECR: pull solo de `sinca-train`, más `GetAuthorizationToken` (no admite recurso).
   - Logs: crear y escribir sobre `log-group:/aws/sagemaker/*:*`.
   - Métricas: `cloudwatch:PutMetricData` (no admite recurso, va sobre `*`).
   - Sin permisos IAM ni managed policies.
8. **ARNs sin Account ID escrito:** se arman con `aws_caller_identity` y `aws_region`.
9. **`awscli` en el extra `dev` de `pyproject.toml`.** La imagen se reconstruye con `make build`.

## Risks / Trade-offs

- [Nombre de bucket tomado antes del apply] → ambos nombres dieron 404 al explorar; si falla, parar y consultar al operador.
- [Policy del training más estrecha de lo que necesita] → se ajusta en 004 con el primer Training Job; cualquier cambio vuelve a pasar por `terraform plan` y `apply` del operador.
- [`sinca-local` puede lanzar Training Jobs] → acotado a nombres `sinca-*` y a un solo rol; lanzar sigue siendo parada `[OPERADOR]` por proceso.
- [Secreto en el chat o en el repo] → `.env` está en `.gitignore`; el implementador no lo edita.

## Migration Plan

Orden: bucket de estado → `init` → S3 y ECR (apply) → IAM (apply) → llaves → verificación. Rollback: `terraform destroy` es `[OPERADOR]`; el bucket de estado y las llaves se borran a mano.

`decisions.md` §7 cambia: 003-ingesta absorbe ECS, schedule y DLQ; no se renumera lo demás. La key de estado pasa a `forecast-sinca-aws/terraform.tfstate` (D2 no la fija más allá del prefijo).

## Open Questions

Ninguna. Nota de nombre: la CLI de OpenSpec exige nombres que empiecen con letra, así que el change se llama `infra-datos` y el tag de cierre es `002-infra-datos`.
