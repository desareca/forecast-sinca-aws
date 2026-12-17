## Why

Koopman memoriza. Semilla 0, ×5 c15 de `khp-mlp-lc`: RMSE train / test = 9,6 / 17,0. El DMDc cal da 16,1 / 15,1, sin brecha. La `A` aprendida tiene la base `P` fija mientras el latente cambia; con `A` por ridge sobre la misma red, el test baja a 15,2 (`@ridge`: 13,6 / 15,2). Este change calcula `A` y `B` por ridge en cada época (D64) y prueba cuatro tamaños y regularizaciones de la red.

## What Changes

- `koopman_hp`: param `dinamica = "ridge_epoca"` (la actual, `"modal"`, queda por defecto con test de regresión). Al inicio de cada época `A` y `B` salen de ridge 1e-4 sobre el train con el encoder en modo evaluación; quedan fijas y sin gradiente. Autovalores con módulo ≥ 1 pasan a 0,999 y se cuentan.
- Params sin efecto por defecto: `capas`, `d`, `dropout` (solo capas internas), `weight_decay` (AdamW; también en el precalentado) y `cortes`.
- Salida nueva `hp_corte.parquet`: RMSE de train y de valid (o test) por corte, y recortes.
- 4 campañas de búsqueda `khp-rid-a..d` ({512,256 | 128,64} × {sin | con dropout 0,1 y weight decay 0,1}), `w_lin` ×1 y ×5, cortes 5/10/15/30, 3 semillas, 40 redes por campaña. `w_lin_base` medido por campaña en local.
- Análisis local con regla fijada antes de lanzar, contra `@pre` de `khp-mlp-lc`. Costo ~12 h de jobs, ~5,5 USD; sin `terraform apply`.

## Capabilities

### New Capabilities
- `koopman-ridge`: dinámica por época, regularización, `hp_corte`, campañas y regla de lectura.

### Modified Capabilities
- `koopman-hp`: params nuevos.

## Impact

`config.py`, `koopman_hp.py`, `campaigns/khp-rid-*.json`, `hp_rid_analisis.py`, `scripts/analisis_koopman_ridge.py`, `EXPERIMENT-LOG.md`. Sin dependencias, infraestructura ni dashboard nuevos. `koopman`, `ae_dmd`, `bc` y las campañas anteriores no cambian.

## Criterio de cierre

1. Con los defaults, regresión: red, optimizador, historial y búsqueda sintética idénticos a antes.
2. `w_lin_base` de las 4 campañas medido y smoke sin inf/NaN ni faltantes.
3. Cota por campaña calculada antes de lanzar; si la suma pasa de 18 h, parada.
4. Las 4 campañas `COMPLETA` dentro de su `max_runtime_s`.
5. Importadas: 8 filas por campaña, `por_semilla` de 3, 40 redes, `hp_corte` y `verificacion.json` sin faltantes.
6. Análisis en `data/comparacion/koopman-ridge-*.md` con la regla de D64 y lo informado.
7. `make test` y `make test-real` en verde.

## Fuera de alcance

Cambios a `L_lin`, aumentado, reajuste, dashboard, batch normalization.
