## Why

`L_lin` de `koopman_hp` divide el error por ‖z‖². El latente es grande pero se mueve poco en 24 h, así que la pérdida sale baja aunque la dinámica pierda contra "nada cambia" (ρ mediano 1,03 en `khp-mlp-sp`). Medido en `khp-mlp-aj` (semilla 0, 8 ventanas, train): la variación en 24 h es ~1,4 % de la varianza del latente y ~88 % de la varianza es diferencia entre meses, así que dividir por la media de todo el período tampoco sirve. Este change prueba una `L_lin` centrada en la trayectoria de cada fila (D63).

## What Changes

- `koopman_hp.py`: param `l_lin` (`"z2"` por defecto = la pérdida actual; `"centrada"` = la de D63). Con el default, `koopman_hp` se reproduce (test de regresión). `medir_w_lin_hp` usa la misma pérdida que el entrenamiento.
- Param `redes_busqueda`: la búsqueda guarda las redes de semilla 0 en 4 ventanas + test (60 archivos, ≈ 0,3 GB) para diagnosticar sin reentrenar. Sin el param no guarda nada.
- `w_lin_base` se mide de nuevo con la pérdida nueva en una prueba corta local (script desechable en `data/tmp`).
- Una campaña de búsqueda `khp-mlp-lc`, igual a `khp-mlp-sp`; cambian solo `l_lin` y `w_lin_base` (más `redes_busqueda`). Cota ≈ 6,4 h, ~3 USD. Sin `terraform apply`.
- Análisis local pareado contra `khp-mlp-sp` y regla de lectura (D63) fijada antes de lanzar. Sin reajuste.

## Capabilities

### New Capabilities
- `koopman-hp-lin`: redes de la búsqueda, `w_lin_base` medido de nuevo, campaña `khp-mlp-lc`, análisis pareado y regla de lectura.

### Modified Capabilities
- `koopman-hp`: params `l_lin` y `redes_busqueda`; `L_lin` centrada como opción; `verificar_salidas` cuenta las redes de la búsqueda cuando se piden.

## Impact

`src/sinca/train/config.py` y `koopman_hp.py`, `campaigns/khp-mlp-lc.json`, `src/sinca/train/hp_lin_analisis.py`, `scripts/analisis_koopman_hp_lin.py`, `EXPERIMENT-LOG.md`. Sin dependencias, infraestructura ni dashboard nuevos. `koopman`, `ae_dmd`, `bc` y las campañas anteriores no cambian de resultado.

## Criterio de cierre

1. Con `l_lin = "z2"` (default) un test de regresión comprueba que la pérdida, el historial y la medición de `w_lin` dan lo mismo que antes. Con `"centrada"`: predicción exacta da 0; escalar o desplazar z no cambia la pérdida; ruido puro da ≈ 1,1; latente constante no da NaN ni inf.
2. `w_lin_base` medido con la pérdida nueva (valor y las 4 ventanas anotados) y smoke local sin inf/NaN, con las redes esperadas y `verificar_salidas` sin faltantes.
3. `khp-mlp-lc` `COMPLETA` dentro de su `max_runtime_s`.
4. Importada: `configs.json` con 12 filas y `por_semilla` de 3, 60 redes en `zona/redes/`, `verificacion.json` sin faltantes.
5. `data/comparacion/koopman-hp-lin-*.md` con la regla de D63 (ρ, F1 y `rmse_pond` de la elegida de cada campaña) y el pareado por factor y corte, y la lectura anotada.
6. `make test` y `make test-real` en verde.

## Fuera de alcance

Estado aumentado, reajuste en 37 ventanas, cambios a `L_pred` o `L_rec`, dashboard. Aumentado y reajuste solo con orden del operador tras el análisis.
