## Why

Las series de MP tienen cola larga: los episodios (MP2.5 > 50, MP10 > 150) dominan el `rmse_pond` y el z-score los deja muy lejos de la media. `log1p` comprime esa cola y puede hacer más lineal la dinámica que ajustan el DMDc y el AE. Este change prueba `log1p` en MP en tres modelos a la vez, cada uno contra su homólogo sin log, y mide si volver con `expm1` sesga la predicción y si sumar la mitad de la varianza de los residuos lo corrige (D51–D52). Comparativo, no exige ganar.

## What Changes

- Param `transformacion: "log1p"` en `dmd_entradas` y `ae_dmd` (ausente = igual que antes). `log1p` a las 6 series de MP **antes del z-score**, en el estado y en el target del ajuste; la meteo no cambia. Cada paso del rollout vuelve con `expm1` y se promedian los 24 pasos; las métricas son en µg/m³.
- Corrección de sesgo: a cada paso se le suma `σ²/2` antes del `expm1`, con `σ²` = varianza de los residuos en log del `train` de cada ventana, por serie y por paso (residuos dentro de muestra). Sin reentrenar: el mismo job escribe las dos salidas.
- Salida principal = **sin corrección** (`y_pred`, `metricas.parquet`, Modelos); la alterna con corrección va en `predictions_bc.parquet` y `metrics_bc.json` por serie, y `zona/log.json` trae `σ²`, los topes y los pasos recortados. La búsqueda elige con la salida sin corrección.
- Tope en el `expm1`: cada paso en log se recorta a `log1p(2 × máximo observado del train)` por serie; se cuentan los recortes.
- 3 campañas, cada una con su homóloga: `dmda-meteo-log` (de `dmda-meteo-sin-pesos`, mismo espacio de 72, misma regla; `n_boot` = 0) y `aedmd-meteo-mlp-b0-log` / `aedmd-meteo-conv-b0-log` (de `aedmd-meteo-{mlp,conv}-b0`: 12 configs, 20 épocas fijas, 3 semillas, sin parada).
- `compare.py` y `split_gec.py` aceptan `<campaña>@bc`; `split_gec.py` suma `sesgo`, `rmse_picos` y `sesgo_picos`.
- Las campañas log no cargan en las páginas DMD (el SHAP lineal ya no cierra con `expm1`); sí en Modelos.
- Prueba corta en la imagen en local, cota por campaña y lote con `sinca-lote` (concurrencia 2), con la guardia de lote `RUNNING` antes de lanzar.

## Capabilities

### New Capabilities

### Modified Capabilities
- `entrenamiento`: param `transformacion`, ventana en z-log con tope, vuelta con `expm1`, corrección por `σ²` y salida alterna del run `zona` (`predictions_bc.parquet`, `metrics_bc.json`, `log.json`).
- `dmd-entradas`: DMDc con log (predicción por pasos, selección y reajuste).
- `ae-dmd`: AE β = 0 con log (predicción por pasos, ensamble en log, reconstrucción).
- `comparacion`: `<campaña>@bc` y métricas de sesgo y picos en la partición GEC.
- `dashboard-dmd`: las campañas con `transformacion` no entran a las páginas DMD.

## Impact

`src/sinca/train/` (`logt.py` nuevo, `zona_frame.py`, `dmdc.py`, `aedmd.py`, `zona.py`, `config.py`, `compare.py`, `gec.py`), `src/sinca/dashboard/calc/campaigns.py` (`listar_dmd`), `campaigns/` (3 JSON), `EXPERIMENT-LOG.md`. Sin dependencias ni infraestructura nuevas. ~4,5 h de jobs en total con las cifras de los homólogos (~3 USD con el costo extra del log); máximo 3 × 6 h × ~0,46 USD/h ≈ 8 USD por el tope de la cota.

## Criterio de cierre

1. Lote de 3 campañas `COMPLETA`, cada job dentro de su `max_runtime_s`.
2. Cada campaña con `predictions.parquet` y `predictions_bc.parquet` (mismas claves), `metrics_bc.json`, `zona/log.json` (`σ²` finito por ventana, serie y paso, o la celda listada en `sin_corregir`), `configs.json` (72 en el DMDc, 12 en el AE) con `control_test` e `icap_zona` con clasificación.
3. Las 3 cargan en Modelos y no en DMD; las campañas anteriores no cambian.
4. `EXPERIMENT-LOG` con cada log y su `@bc` frente a su homóloga por horas comunes (test y ref), con GEC / fuera de GEC, sesgo y picos, y la conclusión por test.
5. `make test` y `make test-real` en verde.

## Fuera de alcance

`ae-dmd-gec` como referencia, pesos, calendario, β > 0 (`L_pred` en log), búsqueda GEC, espacio `base`, bootstrap de modos, SHAP del modelo log, GPU, otras transformaciones, corrección con residuos fuera de muestra, dashboard de AE + DMD.
