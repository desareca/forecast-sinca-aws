Change `infra-pendientes`: `StopExecution` para `sinca-local` (O3) y guardia contra lotes simultáneos (O4). Detalle en `design.md`; criterio de cierre en `proposal.md`. Tag al cerrar: `infra-pendientes`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test`. Terraform y la CLI en el host con `--profile desareca_dev`. Sin campañas ni jobs (gasto 0). `test-real` no aplica (no toca dashboard ni job). D54 y los ajustes de `decisions.md` ya están escritos por el arquitecto.

## Tramo 1 — IAM y guardia (solo escritura, sin aplicar)

- [x] 1.1 `infra/iam-local.tf` (design 1): sentencia `DetenerEjecuciones` con `states:StopExecution` sobre `execution:sinca-campaign:*` y `execution:sinca-lote:*` (mismo patrón que `ConsultarCampana`). Nada más cambia. Test estático en `tests/test_infra_iam.py` (como el de ECR): la acción es solo esa y los recursos son solo esos dos; no aparecen `states:*` ni `states:ListExecutions`.
- [x] 1.2 `terraform fmt -check` y `validate` y `plan` (host, `infra/`). Revisar: 1 a cambiar (política de `sinca-local`), 0 altas, 0 bajas. Pegar el resumen del plan en el traspaso. No aplicar.
- [x] 1.3 `lotes_en_curso(store, sfn_client, sts_client, region)` en `scripts/campaign.py` (design 2): lotes con `lote.json` y sin `resumen.json`, `describe_execution` de cada uno, devuelve los `RUNNING`; `ExecutionDoesNotExist` no bloquea; otro error → `CampaignError`. Tests con fakes en `tests/test_campaign.py`: sin lotes; con `resumen.json` (no consulta); `RUNNING`; `FAILED` y `ABORTED`; `ExecutionDoesNotExist`; `AccessDenied` bloquea.
- [x] 1.4 Integrar en `lote()` y la CLI (design 3): parámetro `forzar` y bandera `--forzar`; la guardia corre tras validar las specs y antes de subir nada. Tests: con un lote `RUNNING` no sube nada ni inicia ejecución y el error nombra el lote; con `forzar` lanza; sin lotes en curso, los tests actuales de `lote` siguen en verde sin tocarlos (el fake de `sfn` y de `store` debe tolerar la revisión).
- [x] 1.5 `make test` en verde.

> Traspaso: Tramo 1 hecho. IAM: sentencia `DetenerEjecuciones` (solo `states:StopExecution`, solo las dos ejecuciones) y test estático. Plan del host: 0 altas, 1 a cambiar (política de `sinca-local`, solo la sentencia nueva), 0 bajas; sin aplicar. `lotes_en_curso()` con fakes (sin lotes, resumen, RUNNING, FAILED/ABORTED, ExecutionDoesNotExist, AccessDenied) y guardia en `lote()` + `--forzar`. `pytest -q` en el contenedor dev: 1079 passed, 106 deselected. Siguiente: 2.1 [OPERADOR] aplicar el plan.

## Tramo 2 — Aplicar y verificar
- [x] 2.1 [OPERADOR] Revisar el plan (1 a cambiar: la política de `sinca-local`) y aplicar. Confirmar al terminar:
  ```powershell
  cd infra; terraform plan; terraform apply
  ```
- [x] 2.2 [OPERADOR] Verificar el permiso sin detener nada (simulación, solo lectura). Esperado: `allowed` en `sinca-lote` y `sinca-campaign`, `implicitDeny` en `otra`. Pegar la salida:
  ```powershell
  $u = aws iam get-user --user-name sinca-local --profile desareca_dev --query User.Arn --output text
  $a = ($u -split ':')[4]
  aws iam simulate-principal-policy --policy-source-arn $u --action-names states:StopExecution --resource-arns "arn:aws:states:us-east-1:${a}:execution:sinca-lote:x" "arn:aws:states:us-east-1:${a}:execution:sinca-campaign:x" "arn:aws:states:us-east-1:${a}:execution:otra:x" --profile desareca_dev --query "EvaluationResults[].[EvalResourceName,EvalDecision]" --output table
  ```
- [x] 2.3 Guardia contra AWS real (solo lectura, llaves de `sinca-local`): correr y anotar el resultado (esperado `[]`; los lotes viejos sin `resumen.json`, como `lote-20261204-2351`, deben figurar terminados y no bloquear):
  ```powershell
  docker compose run --rm dev python -c "import sys; sys.path.insert(0, 'scripts'); import campaign; print(campaign.lotes_en_curso())"
  ```
  Si responde `AccessDenied` u otro error, parada (caso 2) con el mensaje.
- [x] 2.4 Verificar el criterio de cierre completo y anotarlo en el traspaso: (1) plan de 1.2 y apply; (2) simulación de 2.2; (3) tests de la guardia (RUNNING bloquea, `--forzar` lanza, terminado no bloquea); (4) 2.3; (5) `make test` en verde. Sin `*FullAccess` en `infra/`.
- [x] 2.5 [OPERADOR] Confirmar el cierre.
- [x] 2.6 `/opsx-archive` y tag `infra-pendientes`. El arquitecto revisa las notas y actualiza `decisions.md` y `README.md` (sección Lotes: la guardia y `--forzar`).

> Traspaso: Tramo 2 verificado. Apply hecho (`terraform plan` ahora: no changes). Simulación por ARN: `StopExecution` allowed en `sinca-lote` y `sinca-campaign`, implicitDeny en `otra` (la corrida con 3 ARNs de una vez agrega todo en un solo renglón con placeholder e implicitDeny por el deny de `otra`; ver notas). Guardia real: `[]`. `pytest -q`: 1079 passed, 106 deselected. Criterio de cierre 1-5 cumplido, sin `*FullAccess` en `infra/`. Siguiente: 2.5 [OPERADOR] confirmar cierre; luego 2.6 archive y tag.

## Notas de implementación
- `simulate-principal-policy` con varios `--resource-arns` en una sola llamada agrega el resultado: devuelve un renglón con `arn:aws:states:${Region}:${Account}:${ResourceType}:${ResourceName}` y `implicitDeny` si alguno de los ARNs queda denegado. Comando de 2.2 por ARN separado: lote y campaign `allowed`, `otra` `implicitDeny`.

