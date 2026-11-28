## Why

Las campañas de `006` caídas por timeout (`lightgbm-a-20261128-0016`, `lightgbm-b-20261128-0018`) siguen en MLflow y pueden colarse en una comparación. Borrar de S3 no es opción (los resultados son la fuente de verdad), así que hay que poder **descartarlas**. Además, `resumen.json` no dice si la campaña quedó incompleta: hoy la ejecución figura `SUCCEEDED` aunque fallen los 6 jobs.

## What Changes

- Archivo nuevo `training/<campaña>/descartes.json`, aparte de `campaign.json` (que no se toca): `{"campana": {"motivo", "fecha"} | null, "runs": {"<slug>": {"motivo", "fecha"}}}`.
- `campaign.py descartar <campaña> [--run <slug>] --motivo "..."`: escribe **solo en S3** (`[OPERADOR]`).
- `import_run.py` baja `descartes.json` (o deja uno vacío local si no existe) y reconcilia el MLflow local: sin `--incluir-descartes` borra lo descartado y no lo registra; con el flag lo restaura.
- `compare.py` ignora campañas y runs descartados; flag `--incluir-descartes`. Avisa si falta la copia local de `descartes.json`. Se verifica que acepte campañas con distintas series (solo las comunes, sin promedio ni `icap_zona`).
- State machine `sinca-campaign`: `resumen.json` suma `estado` = `COMPLETA`, `PARCIAL` (falló algún job) o `FALLIDA` (fallaron todos). Campañas viejas no se reescriben.
- Se descartan las 2 campañas de timeout y se borran del MLflow local.
- `decisions.md` (lo hace el arquitecto al cerrar): regla "nunca se borra de S3; se descarta", válida también para el dashboard `007`.

## Capabilities

### New Capabilities
- `descartes`: formato de `descartes.json`, comando `descartar` y regla de consumo (ignorar por defecto, `--incluir-descartes`).

### Modified Capabilities
- `campanas`: `import_run` reconcilia MLflow según descartes; `resumen.json` trae `estado`.
- `comparacion`: excluye lo descartado por defecto y acepta `--incluir-descartes`.

## Impact

- Código: `scripts/campaign.py`, `scripts/import_run.py`, `scripts/compare.py`, `src/sinca/train/compare.py`, módulo nuevo `src/sinca/train/descartes.py`.
- Infra: `infra/sfn/campaign.asl.json.tftpl` (`terraform apply` `[OPERADOR]`). IAM sin cambios.
- Datos: un `descartes.json` por campaña descartada; nada se borra de S3.

## Criterio de cierre

1. `lightgbm-a-20261128-0016` y `lightgbm-b-20261128-0018` descartadas: no aparecen en MLflow ni en `compare`; nada borrado de S3.
2. Con `--incluir-descartes` vuelven a MLflow (las de timeout) y entran en `compare` (verificado con `pers-corta`).
3. `resumen.json` marca `PARCIAL` (`fallo`), `FALLIDA` (`fallo-total`) y `COMPLETA` (`pers-corta`).
4. `make test` en verde.

## Fuera de alcance

- Cambiar el estado de la ejecución de Step Functions.
- Reescribir `resumen.json` de campañas viejas.
- Deshacer un descarte con comando (se edita `descartes.json`; el bucket está versionado).
- Página de dashboard (`007`; solo seguirá la regla).
- Recalcular `metricas.parquet` por un descarte.
