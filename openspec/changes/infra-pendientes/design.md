## Context

`sinca-local` (§4) puede iniciar y consultar `sinca-campaign` y `sinca-lote`, pero no detenerlas (D44). Para frenar un lote hay que usar `desareca_dev`. Además, `campaign.py lote` no mira si hay otro lote en curso; D50 y D52 lo cubren a mano con `lotes/*/lote.json` sin `resumen.json` y `lote-status`.

Decisiones vigentes que no cambian: D4 (el `terraform apply` es del operador), D9 y D44 (Step Functions sin Lambda), D24. **No se agrega servicio AWS ni dependencia.** Al cerrar se escribe D54 en `decisions.md` (la deja escrita el arquitecto al proponer).

## Goals / Non-Goals

**Goals:** detener un lote o una campaña desde `sinca-local`; que lanzar un lote encima de otro falle por defecto.

**Non-Goals:** ver "Fuera de alcance" de `proposal.md`.

## Decisiones

1. **IAM (O3).** En `infra/iam-local.tf`, sentencia nueva `DetenerEjecuciones`: `states:StopExecution` sobre `execution:sinca-campaign:*` y `execution:sinca-lote:*` (mismo patrón de ARN que `ConsultarCampana`). Nada más cambia: sin `ListExecutions`, sin `*`, sin otras state machines. Detener la madre debe detener a las hijas (`.sync`) y el rol `sinca-lote` ya puede detener `sinca-campaign`; los Training Jobs ya se detienen con `StopTrainingJob` (`sinca-*`). Se espera, sin probarlo aquí (no hay campañas): si en un lote real la hija sigue viva, se detiene a mano con este mismo permiso.

2. **Guardia (O4): `lotes_en_curso(store=None, sfn_client=None, sts_client=None, region=None) -> list[str]`** en `campaign.py`.
   - Lista `lotes/` en S3 y toma los ids que tienen `lote.json` y no tienen `resumen.json`.
   - Para cada uno, `describe_execution` de `sinca-lote:<id>`. Devuelve los ids con estado `RUNNING`.
   - `ExecutionDoesNotExist` (se subió `lote.json` y no se alcanzó a iniciar, o pasaron los 90 días de historial) no bloquea. `FAILED`, `ABORTED`, `TIMED_OUT` y `SUCCEEDED` tampoco.
   - Cualquier otro error al consultar **bloquea** (no se puede verificar): `CampaignError` con el motivo y la salida `--forzar`.
   - Es la misma fuente que `lote-status` (`describe_execution`), sin llamar al resto de `lote-status` (que consulta campañas y jobs).

3. **Integración en `lote()`.** Parámetro `forzar: bool = False`. Con `forzar` falso, la guardia corre **después** de validar las specs y **antes** de subir nada (`preparar`, `lote.json`, `start_execution`). Si hay lotes `RUNNING`, `CampaignError`: lista los ids y dice cómo seguir (esperar, `aws stepfunctions stop-execution` o `--forzar`). Con `forzar` verdadero no revisa. CLI: `lote ... [--forzar]`.

4. **Alcance de la guardia.** Cubre lotes. No ve campañas sueltas lanzadas con `start` ni ejecuciones fuera de `lotes/`: no hay forma barata de listarlas con los permisos de `sinca-local`. Se acepta.

5. **Registro.** `decisions.md`: D54, §4 (IAM de `sinca-local`), §7 (O3 y O4 cerradas, O5 fuera del proyecto) y §8 (plan). Las guardias manuales de D50 y D52 quedan reemplazadas por la automática. Los `tasks.md` de los changes siguientes ya no llevan la tarea de revisar lotes `RUNNING` a mano.
