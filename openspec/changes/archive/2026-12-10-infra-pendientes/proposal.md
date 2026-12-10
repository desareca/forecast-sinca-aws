## Why

Dos pendientes de `ae-dmd` (O3, O4) que el change `koopman` necesita resueltos antes de lanzar su lote:

- Desde `sinca-local` no se puede detener una ejecución de `sinca-lote` ni de `sinca-campaign`; hoy hay que usar el profile `desareca_dev`.
- Nada impide lanzar un lote encima de otro que corre: se pelean la cuota de SageMaker y el gasto se dobla. La guardia es manual (D50, D52).

Fuente: `docs/diseno-koopman.md`, sección 1. Change corto, sin campañas ni jobs.

## What Changes

- **O3:** `states:StopExecution` para `sinca-local`, solo sobre las ejecuciones de `sinca-lote` y `sinca-campaign`. Terraform; el `terraform apply` es del operador.
- **O4:** `campaign.py lote` se niega a lanzar si hay un lote `RUNNING`, salvo `--forzar`. La revisión usa `lote-status`: `sinca-local` no tiene `ListExecutions`, así que mira los `lotes/*/lote.json` sin `resumen.json` y consulta la ejecución de cada uno.
- Se cierran O3 y O4 en `decisions.md` (D54) y se deja el plan de changes según el doc: `koopman`, `dashboard-koopman`, `combinacion`.

## Capabilities

### New Capabilities

### Modified Capabilities
- `infra-aws`: `sinca-local` suma `StopExecution` acotado a las ejecuciones de `sinca-campaign` y `sinca-lote`.
- `lotes`: guardia contra lotes simultáneos y bandera `--forzar`.

## Impact

`infra/iam-local.tf`, `scripts/campaign.py`, `tests/test_infra_iam.py`, `tests/test_campaign.py`. Sin servicios, dependencias ni campañas nuevas. Gasto: 0.

## Criterio de cierre

1. `terraform plan` muestra solo el cambio de la política de `sinca-local` (1 a cambiar, 0 altas, 0 bajas); aplicado por el operador.
2. `simulate-principal-policy`: `states:StopExecution` permitido sobre ejecuciones de `sinca-lote` y `sinca-campaign`, y denegado sobre cualquier otra state machine.
3. Con un lote `RUNNING`, `lote` termina con error sin subir nada ni iniciar ejecución; con `--forzar` lanza. Un lote terminado o fallido no bloquea. Probado con fakes.
4. `lotes_en_curso()` contra S3 y Step Functions reales (solo lectura) responde sin error y sin lotes `RUNNING`.
5. `make test` en verde.

## Fuera de alcance

O5 (pase automático de tramos: es del plugin, no del proyecto), `ListExecutions`, detener campañas sueltas lanzadas con `start` en la guardia, detener ejecuciones desde `campaign.py`, campañas, el job y el dashboard.
