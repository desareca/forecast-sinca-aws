## ADDED Requirements

### Requirement: DMDc con `log1p`
Con `transformacion = "log1p"`, el DMDc SHALL ajustar sobre la ventana en z-log, predecir los 24 pasos de cada fila y volver a µg/m³ con la salida sin corrección (design 3 de `log-target`). La búsqueda de 72 configs del espacio ampliado, el puntaje (`rmse_pond` medio de 6 series × 36 `valid` en filas comunes), la selección (mayor F1 del `ICAP_zona` entre las configs a ≤ 1,02 × el mejor `rmse_pond`) y el control de test SHALL ser los de `dmd-ampliado`, evaluados con esa salida. El reajuste de las 37 ventanas SHALL calcular `σ²` con el `train` de cada ventana y producir la salida sin y con corrección para `train` y `valid` o `test`. El modelo SHALL guardar `modos.parquet` y `operadores.npz` de las 37 ventanas (en espacio log) y, con `n_boot = 0`, no hacer réplicas de bootstrap. Con `transformacion` ausente el resultado SHALL ser idéntico al de antes.

#### Scenario: Misma búsqueda
- **WHEN** corre el DMDc con `log1p`
- **THEN** `configs.json` trae las mismas 72 configs (66 calculadas y 6 `duplicada_de`) que la campaña homóloga, con `puntaje` y F1 de la salida sin corrección

#### Scenario: Selección sin corrección
- **GIVEN** dos configs dentro de la tolerancia
- **WHEN** se elige la elegida
- **THEN** gana la de mayor F1 de la salida sin corrección, sin importar la corrección

#### Scenario: Sin bootstrap
- **WHEN** `n_boot = 0`
- **THEN** `modos.parquet` trae solo las réplicas 0 (ajuste original) de las 37 ventanas

#### Scenario: Sin transformación
- **WHEN** la campaña no trae `transformacion`
- **THEN** las predicciones son iguales a las de antes (test de regresión de `dmd-ampliado`)
