## Why

Primer modelo de Fase 4 (D27): un DMD con retardos sobre las 6 series de MP como un solo sistema. Se compara con persistencia y LightGBM A/B en las mismas condiciones (D15, D17, D23) y por su clasificación de episodios del `ICAP_zona` (D32). No se exige ganar.

## What Changes

- Frame multiserie con interpolación ≤ 4 h y máscara (D28).
- DMD con retardos, SVD de rango `r`, controles y pesos opcionales; búsqueda de 48 configuraciones con selección común (D29).
- Run `zona`: un job por campaña que escribe las 6 carpetas `<slug>/` (D30).
- Módulo de modos reutilizable por AE+DMD: `modos.parquet`, peso por temporada, configs, operadores y bootstrap (D31).
- `import_run` y `compare` aceptan campañas multiserie; los descartes son de campaña completa.
- Clasificación del `ICAP_zona` (matriz de confusión, accuracy, F1) en todas las campañas; se reimportan persistencia, A y B (D32).
- Campañas `dmd-sin-pesos` y `dmd-con-pesos`. Sin dependencias ni Terraform nuevos.

## Capabilities

### New Capabilities
- `dmd`: frame multiserie, ajuste, controles, pesos, rollout, búsqueda y selección común.
- `modos`: `modos.parquet`, peso por temporada, configs, operadores y bootstrap.

### Modified Capabilities
- `entrenamiento`: run `zona`.
- `campanas`: lanzamiento e import multiserie.
- `descartes`: campañas multiserie se descartan enteras.
- `particion-metricas`: clasificación del `ICAP_zona`.
- `comparacion`: clasificación y campañas multiserie.

## Impact

`src/sinca/train/`, `scripts/`, `campaigns/`, `EXPERIMENT-LOG.md`. Dashboard sin cambios. Costo: 2 jobs `ml.m5.2xlarge`.

## Criterio de cierre

1. Las 2 campañas terminan solas en AWS (`COMPLETA`) y aparecen en Modelos sin cambios.
2. `icap_zona` trae la clasificación en las 5 campañas.
3. Modos, configs, peso por temporada y operadores escritos, con bootstrap en 2023-01, 2025-01 y test.
4. Tabla comparativa por horas comunes (`rmse_pond` y clasificación) con conclusión en `EXPERIMENT-LOG`.
5. `make test` en verde.

## Fuera de alcance

Meteo en el estado, DMDu, `log1p`, ajuste multipaso, Koopman con observables o K entrenable, AE, dashboard de Fase 4 y cambios en Modelos, DMD por temporada, regularización entre ventanas.
