## Context

005 dejó el circuito (runner, imagen `sinca-train`, `sinca-campaign`, `import_run.py`, `metricas.parquet`) probado con persistencia. Hoy un modelo es `(frame, params) -> predicción de la serie entera`, y el runner recorta cada tramo. LightGBM ajusta un modelo por ventana, así que eso no alcanza. Decisiones ya cerradas: D19 (regla B), D20 (`blh`), D21 (picos), D22 (protocolo LightGBM) y D23 (horas comunes). Este documento fija solo lo que falta para implementarlas.

## Goals / Non-Goals

**Goals:** LightGBM A y B sobre el circuito de 005, métricas de picos en todos los modelos, comparación por horas comunes y tabla resumen.

**Non-Goals:** dashboard (007), imputación, otros modelos, tuning nativo, reentrenamiento mensual en el test, guardar el modelo entrenado (se reentrena en producción cuando toque), cambios de Terraform.

## Decisions

### 1. Modelo por ventana

Un modelo es `(frame, tabla, params, pollutant) -> (predicciones, diagnóstico)`, con `predicciones[(ventana, tramo)]` = serie de predicho para las filas de ese tramo. `evaluate` recorre la tabla de partición y evalúa cada `(ventana, tramo)` con su predicción.

- **Persistencia:** predice una vez y recorta, como hoy. Diagnóstico vacío.
- **LightGBM:** para cada ventana mensual ajusta con su `train` y predice `train` y `valid`. Para la ventana `test` ajusta con su `train` (2024-01 → 2025-12-31 00:00) y predice `train` y `test`; `ref` se recorta del test, como hoy.
- **Regresión:** tras el cambio, la persistencia sobre `data/` da `rmse_pond` medio en `ref` = **26.62** (por serie 23.51, 30.40, 19.24, 29.05, 25.23 y 32.31).
- Una ventana con menos de 168 filas de train (una semana) no se predice, igual para todas las configuraciones.

### 2. Métricas de picos y `n` por métrica

`metrics.evaluate` devuelve `{métrica: (valor, n)}`. `rmse_picos` y `sesgo_picos` usan solo las filas con `y > umbral` (estricto) y su `n` es el número de esas filas. Sin picos: valor nulo y `n = 0`. El runner escribe el `n` de cada métrica. `aggregate.py` ya lee `n` por fila y salta los nulos: la media por serie usa solo las ventanas con picos. Se expone `metrics.weights(y, umbral)` (el `w` de `rmse_pond`) para el ajuste.

### 3. Features A y B (regla B)

- A = `FEATURE_COLUMNS` de `build_features`.
- B = A menos las features con cobertura < `min_cobertura` (0,5) en el ajuste del test. Cobertura = fracción de filas del frame con dato, entre 2024-01-01 y 2025-12-31 00:00 (`partition.window_ranges("test")["train"]`). Se calcula en el job, por serie, sobre todas las features, y el conjunto vale para las 36 ventanas y el test.
- Se miden solo datos hasta 2025-12, sin fuga al test.
- `params.json` y `diagnostico.json` guardan las features excluidas con su cobertura. Esperado hoy (verificado con `data/`): PLC II `met_temp_lag24`, `met_rhum_lag24`, `met_glob_lag24`; Las Encinas `met_rhum_lag24`, `met_glob_lag24`; Ñielol `met_glob_lag24`.
- `blh` (75 % de cobertura) queda en A y B (D20).

### 4. Ajuste y búsqueda

- `lightgbm` con la API `lgb.train`: `objective=regression`, filas con target no nulo y features con NaN (sin imputar), pesos `w` de `metrics.weights`. `bagging_freq=1`, para que `subsample` tenga efecto (la referencia no lo activaba). `num_threads` = CPUs, `seed` fija, `deterministic=True` y `force_row_wise=True`.
- **Espacio** (§9 de la referencia, más árboles): `n_estimators` {200, 500, 1000}, `learning_rate` {0.01, 0.05, 0.1}, `num_leaves` {31, 63, 127}, `min_child_samples` {20, 50, 100}, `subsample` {0.7, 0.8, 1.0}, `colsample_bytree` {0.7, 0.8, 1.0}, `reg_alpha` {0, 0.1, 1.0}, `reg_lambda` {0, 0.1, 1.0}.
- **Muestreo:** `n_configs` (20) configuraciones distintas, sorteadas con `seed` (0) sin reposición. No dependen de las features: A y B reciben la misma lista.
- **Selección:** para cada configuración, `rmse_pond` de cada una de las 36 valid; puntaje = media de las ventanas con filas. Gana el menor puntaje (empate: la primera). La media sale de las 36 ventanas, no de una validación interna.
- **Reevaluación:** con la mejor configuración se repasan las 36 ventanas (36 ajustes, deterministas) para escribir `train` y `valid` completos, y se ajusta el modelo del test.
- Ajustes por serie: 20×36 + 36 + 1 = 757.

### 5. `diagnostico.json` (no decide)

Por serie: features usadas y excluidas (con cobertura), las `n_configs` configuraciones con sus parámetros y su puntaje, la elegida, y la importancia (`gain`) del modelo del test. No hay iteración de early stopping: `n_estimators` ya está en la configuración. `import_run.py` baja el archivo junto al resto; no se registra en MLflow.

### 6. Comparación

`src/sinca/train/compare.py` (funciones puras) y `scripts/compare.py <campaña>...` (CLI). Lee `data/training/<campaña>/` (ya importado con `import_run.py`: `predictions.parquet` y `params.json`).

- **Todas:** las predicciones de cada campaña tal cual.
- **Comunes:** intersección por serie, ventana, tramo y `timestamp` de las campañas pedidas. Con persistencia, las comunes son en la práctica las filas con 24 h completas.
- **Métricas** por campaña, serie y base: las 6 de D17+D21. `valid` = media de las ventanas con filas; `test` y `ref` sobre todas las filas. Fila de promedio de las 6 series.
- **`icap_zona`:** se reusa `aggregate.icap_rows` con las predicciones filtradas (comunes) o completas (todas): `rmse` y episodios.
- **Chequeo:** las métricas de "todas" coinciden con `metricas.parquet` de cada campaña; si no, el script falla.
- **Salida:** `data/comparacion/<nombre>.md` (tabla resumen: por serie y modelo, valid y test, todas y comunes, promedio e `icap_zona`) y `.parquet` largo. La tabla se pega en `EXPERIMENT-LOG`.

### 7. Campañas e imagen

- Modelos registrados: `persistencia`, `lightgbm_a`, `lightgbm_b`. Params: `n_configs`, `seed` y, en B, `min_cobertura`. Specs en `campaigns/`: `persistencia.json` (existe), `lightgbm-a.json`, `lightgbm-b.json` y `lightgbm-corto.json`.
- **Corrida corta:** `lightgbm-corto` = A, `pm25-plc2`, `n_configs = 1` (73 ajustes, 1/10 del total). El tiempo × 10 más margen fija `max_runtime_s` (hoy 1800, probablemente corto) y la instancia.
- **Imagen:** `lightgbm>=4.3,<5` en el extra `train`; el `dev.Dockerfile` instala también `train` para correr los tests; `libgomp1` en ambos Dockerfiles (`python:3.12-slim` no lo trae y LightGBM falla al importar).
- Tres campañas en `ml.m5.large` on-demand. A y B pueden lanzarse a la vez (12 jobs, cuota de 20).

## Risks / Trade-offs

- **Test peor que valid** → es esperable: un solo modelo fijo durante 11 meses (D22). Se reporta, no se corrige aquí.
- **Valid optimista** → la elección usa las mismas 36 ventanas que se reportan. El test es la cifra sin sesgo de selección.
- **Hueco de `blh` en 2024-01/06** → lo llevan A y B por igual (D20); se anota en la conclusión.
- **Picos escasos** (MP10 sobre 150) → `rmse_picos` por serie puede salir con pocas ventanas, y `_campana` exige las 6 series en la misma ventana. La comparación los reporta por serie con su `n`.
- **LightGBM predice con lags NaN, la persistencia no** → "todas" favorece a la persistencia en filas fáciles y castiga a LightGBM en las difíciles; por eso la decisión usa comunes.
- **Duración desconocida** → corrida corta antes de fijar `max_runtime_s`; si da más de unas 3 h por job, el operador decide pasar a `ml.m5.xlarge`.
- **LightGBM con 1000 árboles y `lr = 0.01`** puede no converger y 200 árboles con `lr = 0.01` subajusta → la búsqueda lo penaliza.

## Migration Plan

Sin Terraform. Build de la imagen (host), `docker push` y lanzamiento de campañas son `[OPERADOR]`. Rollback: no usar el tag nuevo; las campañas de 005 y sus datos no se tocan (cada campaña tiene id y prefijo propios).
