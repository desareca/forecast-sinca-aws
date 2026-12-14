## Why

`koopman-hp` sobreestima: en test, fp del `ICAP_zona` 48–53 y sesgo de picos +4,7 a +12,2 µg/m³; en búsqueda, `khp-mlp` ×1 σ corte 15 da fp 81 frente a 11 de `koop-mlp-cal`. Sospecha: la ponderación de `L_pred` (`w = 1 + max(0, y − umbral)`) empuja la predicción hacia arriba. Este change lo prueba apagando la ponderación (D61).

## What Changes

- `koopman_hp.py`: param `ponderar` (true por defecto); con false, `L_pred` usa `w = 1`. Los factores de `w_lin`, las parametrizaciones de r y las semillas de búsqueda pasan a params (`factores_w_lin`, `params_r`, `semillas_busqueda`). Con los defaults, `koopman-hp` reproduce (test de regresión).
- Búsqueda con N semillas: ensamble por (combo, corte) para el puntaje y el F1; predicciones y métricas por semilla en las salidas `hp_*`.
- 2 campañas de búsqueda: `khp-mlp-sp` y `khp-mlp-aug-sp`. Fijo: sin pesos, decoder MLP, `param_r` sigmoide, cortes 15/30/45/60, 12 ventanas + test, `w_lin_base` de `koopman-hp`. Varía `w_lin` ×0,2/×1/×5, semillas 0, 1 y 2. Lote con concurrencia 2 (`ml.m5.2xlarge` on-demand).
- Cota por campaña ≈ 6,4 h (mlp) y ≈ 6,7 h (mlp-aug) con los tiempos reales de `koopman-hp`; `max_runtime_s` = cota × 3, múltiplo de 600. Gasto esperado ~13 h de jobs (~6 USD).
- Análisis local pareado y regla de lectura (D61). Sin reajuste.
- Sin prueba corta en AWS: smoke local mínimo.

## Capabilities

### New Capabilities
- `koopman-hp-sp`: búsqueda sin ponderación con 3 semillas, campañas, análisis pareado y regla de lectura.

### Modified Capabilities
- `koopman-hp`: params nuevos (`ponderar`, `factores_w_lin`, `params_r`, `semillas_busqueda`) y `L_pred` con `w = 1` cuando `ponderar = false`.

## Impact

`src/sinca/train/config.py` y `koopman_hp.py`, `campaigns/` (2 JSON), `src/sinca/train/hp_sp_analisis.py`, `scripts/analisis_koopman_hp_sp.py`, `EXPERIMENT-LOG.md`. Sin dependencias, infraestructura ni dashboard nuevos.

## Criterio de cierre

1. Con los defaults, un test de regresión comprueba que la búsqueda da las mismas filas que antes; con `ponderar = false`, `L_pred` es la media de `e²`.
2. Smoke local sin inf/NaN y `verificar_salidas` sin faltantes.
3. 2 campañas `COMPLETA` dentro de su `max_runtime_s`.
4. Importadas: `configs.json` con 12 filas y métricas por semilla, `verificacion.json` sin faltantes.
5. `data/comparacion/koopman-hp-sp-*.md` con el análisis pareado (semilla 0, ×1 y ×5, 4 cortes, 220 días) y el efecto de aumentado y `w_lin` con 3 semillas, y la lectura de la regla anotada.
6. `make test` y `make test-real` en verde.

## Fuera de alcance

Reajuste (solo con orden del operador), P absorbida, dashboard, GRU y Conv1D, otras ponderaciones, cambios a la dinámica, `combinacion`, infraestructura.
