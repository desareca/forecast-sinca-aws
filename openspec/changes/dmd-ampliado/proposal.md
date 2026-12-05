## Why

011 eligió casi siempre `r` = 256, el borde superior de su espacio, y seleccionó solo por `rmse_pond`. El criterio que le importa al usuario es la clasificación del `ICAP_zona` (D32). Este change amplía el espacio del DMDc y elige por F1 dentro de una tolerancia de `rmse_pond` (D46). Comparativo, no exige ganar.

## What Changes

- `params.espacio = "ampliado"` en `dmd_entradas`: `h` {24, 48, 96, 144} × retardos de meteo {24, 48} × `r` {256, 384, completo} × ridge {1e-3, 1e-4, 1e-5} = 72 (66 calculadas, 6 copiadas). `"base"` (las 27 de D38) sigue por defecto. `METEO_DELAYS` pasa a ser parámetro.
- Selección: entre las configs con `rmse_pond` ≤ 1,02 × el mejor, la de mayor F1 del `ICAP_zona` en las 36 `valid` juntas.
- `configs.json` trae F1 por config y, como control, las métricas de test (`rmse_pond` y F1) de la mejor por `rmse_pond`, sin predicciones por hora.
- El job guarda la meteo de test imputada (z-score) con su media y desviación (pendiente de D43); el dashboard la lee y deja de reimputar. Las campañas de 011 siguen reimputando.
- 2 campañas sin pesos (`dmda-meteo-sin-pesos`, `dmda-meteo-cal-sin-pesos`) lanzadas con `sinca-lote`.
- Comparación por horas comunes con persistencia, LightGBM B y las homólogas de 011: `rmse_pond` y F1 del `ICAP_zona`.

## Capabilities

### Modified Capabilities
- `dmd-entradas`: retardos de meteo, espacio ampliado, selección por F1, control de test y guardia con `h` = 144.
- `modos`: `configs.json` con 72 entradas, F1 y control; meteo de test guardada.
- `entrenamiento`: `zona/params.json` con `espacio`, `retardos_meteo` y `seleccion`.
- `dashboard-dmd`: el SHAP lee la meteo guardada, usa `retardos_meteo` y grupos de retardo hasta `h` = 144.

## Impact

`src/sinca/train/` (`dmdc.py`, `zona.py`, `zona_frame.py`, `aggregate.py`, `config.py`), `dashboard/calc/` (`dmd_shap.py`, `empuje.py`), `campaigns/`, `EXPERIMENT-LOG.md`. Sin Terraform ni dependencias nuevas. 2 jobs `ml.m5.2xlarge`.

## Criterio de cierre

1. El lote termina `COMPLETA` en AWS con las 2 campañas `COMPLETA`, y cada job cabe en su `max_runtime_s`.
2. `configs.json` con 72 entradas y `f1`; la elegida es la de mayor F1 dentro del 2 %; métricas completas e `icap_zona` con clasificación; `retardos_meteo`, `dim_estado` y la meteo de test guardadas.
3. El SHAP de las 2 nuevas carga sin reimputar, con Σ SHAP + media = `y_pred`; las 8 de 011 siguen igual.
4. Tabla por horas comunes con conclusión en `EXPERIMENT-LOG`.
5. `make test` y `make test-real` en verde; 011 sin cambios de resultado.

## Fuera de alcance

AE + DMD, pesos, meteo pronosticada (O2), cambiar las 5 series o la imputación (D42), páginas nuevas del dashboard, mostrar F1 por config en el dashboard, y reimportar o reentrenar 011.
