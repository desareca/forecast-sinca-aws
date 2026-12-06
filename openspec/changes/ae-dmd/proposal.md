## Why

El DMDc de `dmd-ampliado` es lineal: las dos elegidas quedaron en el borde del espacio (`h` = 144, `r` completo). Un autoencoder (AE) puede aprender un espacio latente más compacto donde la dinámica `A` por ridge siga siendo lineal, con la meteo dentro del encoder. El change compara la forma secuencial (β = 0) y la conjunta (β = 1) con dos encoders. Comparativo, no exige ganar (D47).

## What Changes

- Modelo `ae_dmd` (run `zona`) en PyTorch CPU: encoder MLP o Conv1D, decoder MLP que reconstruye el bloque MP, `A` (y `B`) por ridge en el espacio latente y pérdida `L_rec + β·L_pred` (D47).
- 6 campañas con las entradas de `dmd-ampliado` (`h` = 144): {MLP, Conv1D} × β {0, 1} con meteo (`m` = 24) y {MLP, Conv1D} con β = 1 con meteo + calendario (`m` = 48). El plan decía 4; se suman 2 porque las dos elegidas de `dmd-ampliado` casi empataron.
- Búsqueda de 12 configs (latente `d` × ridge de `A`) con 3 semillas (ensamble), puntuada en 12 de las 36 `valid`; selección por F1 dentro del 2 % de `rmse_pond` como D46; la elegida se reajusta en las 37 ventanas.
- Salidas nuevas en `zona/`: `reconstruccion.parquet` (test), `entrenamiento.json` (curva de pérdida) y `rmse_rec` y `lambda_max` por config en `configs.json`.
- `torch` (wheel CPU) en el extra `train` y en las imágenes `sinca-train` y `dev`.
- IAM de `sinca-local`: suma `ecr:BatchGetImage` sobre `sinca-train` (parada `[OPERADOR]` para el `terraform apply`), para que el push no use `desareca_dev`.
- Prueba corta en la imagen (4 casos), cota de tiempo, push y lote de las 6 campañas por el implementador (D48). Comparación por horas comunes con persistencia, LightGBM B y las 2 `dmda-*`.
- Primer change con pase automático de tramos: cada tramo cierra solo o se detiene en una parada marcada.

## Capabilities

### New Capabilities
- `ae-dmd`: modelo AE + DMDc (entradas, red, pérdida, dinámica latente, predicción, búsqueda con ensamble, selección, reconstrucción y curva de pérdida).

### Modified Capabilities
- `entrenamiento`: `ae_dmd` entra entre los modelos multiserie, la imagen trae `torch` y el run `zona` puede escribir `reconstruccion.parquet` y `entrenamiento.json` sin `modos`.
- `campanas`: el push con `sinca-local` exige `BatchGetImage` (Docker 29) y las campañas AE cargan en Modelos sin pasar por las páginas DMD.

## Impact

`src/sinca/train/` (`aedmd.py` nuevo, `config.py`, `zona.py`), `pyproject.toml`, `docker/*.Dockerfile`, `infra/iam-local.tf` (un `terraform apply` del operador), `campaigns/` (6 JSON), `EXPERIMENT-LOG.md`. Dependencia nueva: `torch` (CPU). 6 jobs `ml.m5.2xlarge`, ~12 USD esperados y 17 USD como máximo (tope de 6 h por campaña, D48).

## Criterio de cierre

1. IAM aplicado, push con `sinca-local` y lote de 6 campañas `COMPLETA`, cada job dentro de su `max_runtime_s`.
2. Cada campaña con `configs.json` de 12 entradas y `control_test`, la elegida por la regla, `zona/params.json` con `ae`, `reconstruccion.parquet`, `entrenamiento.json` e `icap_zona` con clasificación.
3. Las 6 cargan en Modelos y no aparecen en las páginas DMD; las campañas de 011 y `dmd-ampliado` siguen igual.
4. Tabla por horas comunes con conclusión en `EXPERIMENT-LOG`: forma secuencial frente a conjunta, MLP frente a Conv1D y cada AE frente a su DMDc homólogo; con `rmse_rec` y la curva de pérdida.
5. `make test` y `make test-real` en verde.

## Fuera de alcance

Modos de `A` latente y bootstrap, SHAP del AE, pesos, GPU, más hiperparámetros (anchos, lr, épocas), Koopman con `A` entrenable, meteo pronosticada (O2), páginas nuevas (`dashboard-ae-dmd`).
