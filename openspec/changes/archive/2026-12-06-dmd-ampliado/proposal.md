## Why

011 eligió casi siempre `r` = 256, el borde de su espacio, y seleccionó solo por `rmse_pond`. Al usuario le importa la clasificación del `ICAP_zona` (D32). Se amplía el espacio y se elige por F1 dentro de una tolerancia de `rmse_pond` (D46). Comparativo, no exige ganar.

## What Changes

- `params.espacio = "ampliado"`: `h` {24, 48, 96, 144} × meteo {24, 48} × `r` {256, 384, completo} × ridge {1e-3, 1e-4, 1e-5} = 72 (66 calculadas). `"base"` (D38) sigue por defecto.
- Selección: mayor F1 entre las configs con `rmse_pond` ≤ 1,02 × el mejor.
- `configs.json` con F1 por config y control de test de la mejor por `rmse_pond`.
- El job guarda la meteo de test imputada (pendiente de D43); el dashboard la lee. 011 sigue reimputando.
- IAM de `sinca-local`: push a ECR solo a `sinca-train`, que pasa a `IMMUTABLE`. Build y push en el host con esas llaves (no `desareca_dev`).
- 2 campañas sin pesos, lanzadas con `sinca-lote` por el implementador.
- Comparación por horas comunes con persistencia, LightGBM B y las homólogas de 011.

## Capabilities

### Modified Capabilities
- `dmd-entradas`: retardos de meteo, espacio ampliado, selección por F1, control y guardia con `h` = 144.
- `modos`: `configs.json` ampliado y meteo de test guardada.
- `entrenamiento`: `zona/params.json` con `espacio`, `retardos_meteo` y `seleccion`.
- `dashboard-dmd`: el SHAP lee la meteo guardada.
- `campanas`: push de la imagen con `sinca-local` y tiempos de las corridas en `status`.

## Impact

`src/sinca/train/`, `dashboard/calc/`, `scripts/`, `infra/iam-local.tf` y `infra/ecr.tf` (un `terraform apply` del operador), `campaigns/`, `EXPERIMENT-LOG.md`. Sin dependencias nuevas. 2 jobs `ml.m5.2xlarge`.

## Criterio de cierre

1. Push con `sinca-local` y lote `COMPLETA`, cada job dentro de su `max_runtime_s`.
2. `configs.json` con 72 entradas y `f1`, elegida por la regla; meteo de test guardada.
3. SHAP de las 2 nuevas sin reimputar (Σ SHAP + media = `y_pred`); 011 igual.
4. Tabla por horas comunes con conclusión en `EXPERIMENT-LOG`.
5. `make test` y `make test-real` en verde.

## Fuera de alcance

AE + DMD, pesos, meteo pronosticada (O2), cambiar las 5 series o la imputación, páginas nuevas, otros permisos de `sinca-local`.
