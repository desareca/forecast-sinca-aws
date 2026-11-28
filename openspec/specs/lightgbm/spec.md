# lightgbm

## Purpose

Modelo LightGBM del forecast: dos conjuntos de features (A y B), búsqueda aleatoria de hiperparámetros seleccionada por ventana y diagnóstico de cada corrida.

## Requirements

### Requirement: Features A y B
El modelo `lightgbm_a` SHALL usar todas las features de `build_features`. El modelo `lightgbm_b` SHALL usar las de A menos las que tengan cobertura menor que `min_cobertura` (0,5 por defecto) entre 2024-01-01 y 2025-12-31 00:00, calculada por código en el job y por serie. El conjunto excluido SHALL ser el mismo en las 36 ventanas y en el test. Ninguno SHALL imputar valores.

#### Scenario: Exclusión en B
- **WHEN** corre `lightgbm_b` sobre `pm25-plc2` con los datos validados de 005
- **THEN** `params.json` lista como excluidas `met_temp_lag24`, `met_rhum_lag24` y `met_glob_lag24`, con su cobertura

#### Scenario: Exclusión por estación
- **WHEN** corre `lightgbm_b` sobre Las Encinas y sobre Ñielol
- **THEN** Las Encinas excluye `met_rhum_lag24` y `met_glob_lag24`, y Ñielol solo `met_glob_lag24`

#### Scenario: A no excluye
- **WHEN** corre `lightgbm_a`
- **THEN** usa todas las `FEATURE_COLUMNS` y sus NaN quedan sin imputar

### Requirement: Búsqueda aleatoria con semilla fija
Cada job SHALL probar `n_configs` (20 por defecto) configuraciones distintas del espacio (`n_estimators`, `learning_rate`, `num_leaves`, `min_child_samples`, `subsample`, `colsample_bytree`, `reg_alpha`, `reg_lambda`), sorteadas con `seed` sin reposición e independientes de las features. Con la misma `seed`, A y B SHALL probar la misma lista. El ajuste SHALL usar los pesos `w` de `rmse_pond` y activar el bagging para que `subsample` tenga efecto.

#### Scenario: Misma lista en A y B
- **WHEN** se generan las configuraciones con la misma `seed` para A y para B
- **THEN** las listas son idénticas y no tienen repetidas

#### Scenario: Reproducible
- **WHEN** se repite una corrida con los mismos datos, `seed` y configuración
- **THEN** las predicciones son iguales

### Requirement: Selección sobre las 36 ventanas valid
La configuración elegida SHALL ser la de menor media de `rmse_pond` sobre las ventanas valid con filas evaluadas. NO SHALL haber early stopping ni validación interna: cada ajuste usa todo el train de su ventana. Con la configuración elegida SHALL repasarse cada ventana para escribir las métricas `train` y `valid`.

#### Scenario: Sin early stopping
- **WHEN** se ajusta el modelo de una ventana
- **THEN** entrena exactamente `n_estimators` árboles sobre todo su train, sin conjunto de validación

#### Scenario: Ventana sin filas
- **WHEN** una ventana valid no tiene filas evaluadas
- **THEN** no entra en la media de ninguna configuración

### Requirement: Modelo del test
El modelo del test SHALL ajustarse con la configuración elegida y el train de la ventana `test` (2024-01-01 a 2025-12-31 00:00), y predecir `train` y `test`. El tramo `ref` SHALL recortarse del test.

#### Scenario: Sin fuga al test
- **WHEN** se revisa el train del modelo del test
- **THEN** ninguna fila cae en 2026

### Requirement: Diagnóstico por serie
Cada corrida de LightGBM SHALL escribir `diagnostico.json` con las features usadas y excluidas (con cobertura), las `n_configs` configuraciones con sus parámetros y su puntaje en valid, la elegida, y la importancia (`gain`) del modelo del test. El diagnóstico NO SHALL influir en la selección.

#### Scenario: Contenido
- **WHEN** termina una corrida con `n_configs = 20`
- **THEN** `diagnostico.json` trae 20 configuraciones con puntaje, la elegida y la importancia de cada feature usada

### Requirement: Salida del runner
Las corridas de LightGBM SHALL escribir `params.json`, `metrics.json` y `predictions.parquet` como la persistencia, con `rmse_picos` y `sesgo_picos` incluidos, y SHALL funcionar en una campaña de 6 series con el mismo circuito de 005.

#### Scenario: Cobertura de la evaluación
- **WHEN** termina una corrida de LightGBM
- **THEN** `metrics.json` trae las 6 métricas para las 36 ventanas en `train` y `valid`, para `test` y para `ref`
