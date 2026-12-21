# calibracion-offline Specification

## Purpose
TBD - created by archiving change calibracion-offline. Update Purpose after archive.
## Requirements
### Requirement: Calibración con `calibracion.py`
El sistema SHALL calibrar sin reentrenar con V0 (`calibracion.ajustar` y `calibracion.aplicar`) y V2+V4+V1 (`calibracion.ajustar_v241` y `calibracion.aplicar_v241`), una terna o par por ventana y serie, con `alpha` = 0,02 y recorte `max(0, ·)` en las dos. NO SHALL reimplementar los ajustes. Las filas con `y` o `ŷ` no finitos SHALL quedar fuera del ajuste.

#### Scenario: Identidad
- **WHEN** se aplican `(a, b) = (0, 1)` y `(a, b, c) = (0, 1, 0)` a una predicción no negativa
- **THEN** la salida es igual a la entrada

#### Scenario: Recorte a cero
- **WHEN** V2+V4+V1 con `a < 0` da un valor negativo en una hora GEC
- **THEN** la salida guardada es 0

#### Scenario: Filas NaN
- **GIVEN** filas de bloques con `ŷ` NaN (sin estado completo)
- **WHEN** se ajusta
- **THEN** esas filas no entran y `n` cuenta solo las finitas

### Requirement: Ajuste de AE y Koopman con los bloques
Para AE y Koopman, el ajuste SHALL usar las filas `tramo = bloques` de `hp_predicciones.parquet`, `semilla = −1` (ensamble), el corte final y `variante = aprendida`, con `y` = `target` de la ventana. En Koopman SHALL ajustarse por `combo` (×1 y ×5). Los cortes intermedios y las semillas NO SHALL calibrarse. Cada ventana (incluido el test) SHALL usar sus propios coeficientes.

#### Scenario: Koopman ×1 y ×5
- **GIVEN** `rl-khp-ridge` con combos `x1_sigmoide` y `x5_sigmoide`
- **WHEN** se calibra
- **THEN** `predictions_v0.parquet` sale de los coeficientes de `x1_sigmoide` y `predictions_x5_v0.parquet` de los de `x5_sigmoide`

#### Scenario: AE sin combo
- **GIVEN** `rl-ae-mlp` con `combo` nulo
- **WHEN** se calibra
- **THEN** se ajusta con las filas de bloques del corte 30 y el ensamble, y el JSON no trae `combo`

### Requirement: Ajuste de DMD y DMDc con el train
Para cada DMD/DMDc incluida, el ajuste SHALL usar la predicción del tramo `train` de cada ventana, reconstruida desde `operadores.npz` con todo el train: `dmd.predict_range` si `campaign.json.modelo` es `dmd` y `dmdc.predict_range` si es `dmd_entradas`. Antes de calibrar, la predicción reconstruida de `valid` y `test` SHALL reproducir la de `predictions.parquet` con diferencia máxima de 1e-3 µg/m³; si no, la campaña SHALL quedar sin calibrar y reportada.

#### Scenario: Reconstrucción
- **GIVEN** `dmda-meteo-cal-sin-pesos`
- **WHEN** se reconstruye `valid` desde `operadores.npz`
- **THEN** coincide con `predictions.parquet` dentro de 1e-3

#### Scenario: Control contra el job
- **GIVEN** `dmda-meteo-cal-sin-pesos` y `cal-dmdc` (mismo modelo, calibrado por el job con V0)
- **WHEN** se comparan `a`, `b` y `n` de V0 por ventana y serie con `cal-dmdc/zona/calibracion.json`
- **THEN** `a` y `b` difieren en menos de 1e-6 y `n` es igual

### Requirement: Salidas alternas cargables
Por campaña y serie SHALL escribirse `predictions_v0.parquet` y `predictions_v241.parquet` (más `predictions_x5_v0.parquet` y `predictions_x5_v241.parquet` en las Koopman), con columnas `ventana, tramo, timestamp, y_true, y_pred`, las mismas claves y el mismo `y_true` que su base. `compare.ALTERNAS` SHALL sumar `v0`, `x5v0` y `x5v241`, de modo que `<campaña>@v0`, `@v241`, `@x5v0` y `@x5v241` carguen con `compare.load_campaign` y sus métricas se calculen al vuelo. En `zona/` SHALL escribirse `calibracion_v0.json` y `calibracion_v241.json` con `a`, `b` (y `c`) y `n` por ventana y serie (y `combo` en Koopman).

#### Scenario: Mismas claves que la base
- **WHEN** se carga `rl-ae-mlp@v241`
- **THEN** sus claves (serie, ventana, tramo, timestamp) y `y_true` son iguales a los de `rl-ae-mlp`

#### Scenario: `@x5` calibrado
- **WHEN** se carga `rl-khp-modal@x5v241`
- **THEN** carga con `compare.load_campaign` y trae métricas al vuelo

#### Scenario: Sufijos anteriores
- **WHEN** se resuelven `@bc`, `@ridge`, `@pre`, `@v241` y `@x5`
- **THEN** siguen apuntando a sus archivos de antes y un sufijo desconocido falla como hoy

#### Scenario: Coeficientes
- **WHEN** se lee `calibracion_v241.json` de una campaña AE
- **THEN** trae una fila `ventana, serie, a, b, c, n` por cada una de las 37 ventanas y las 6 series

### Requirement: ρ de linealidad de las DMD/DMDc
El sistema SHALL escribir `data/comparacion/rho-dmd-offline.parquet` con las sumas por celda (`campana, ventana, tramo, k, zona, version, num, quieto, n`) de las 10 DMD/DMDc incluidas, medidas como `rho-dmdc.parquet`.

#### Scenario: Control
- **WHEN** se comparan las filas de `dmda-meteo-cal-sin-pesos` y `dmda-meteo-sin-pesos` con `rho-dmdc.parquet`
- **THEN** son iguales

### Requirement: Tabla de comparación
El sistema SHALL escribir `data/comparacion/calibracion-offline.parquet` y `.md` con una fila por modelo (17): `rmse_pond` y F1 de `icap_zona` en valid y test, sin calibrar, con V0 y con V2+V4+V1, más las horas comunes. Las cifras SHALL salir de `compare` sobre las horas comunes de las tres versiones del propio modelo. La tabla NO SHALL traer recomendación, orden de mérito ni veredicto.

#### Scenario: Una fila por modelo
- **WHEN** se corre el script completo
- **THEN** la tabla tiene 17 filas, entre ellas `rl-khp-modal@x5` y `rl-khp-ridge@x5`

#### Scenario: Sin calibrar igual a `compare`
- **WHEN** se compara la columna sin calibrar de un modelo con `compare` de su base en las mismas horas
- **THEN** son iguales

### Requirement: Local y sin pisar
El script SHALL correr en Docker, ser reproducible (dos corridas dan archivos iguales) y NO SHALL usar S3, AWS ni escribir salidas del job. Un reimport (`import_run.fetch`) NO SHALL borrar ni modificar los archivos calibrados.

#### Scenario: Reimport
- **GIVEN** una copia local con `predictions_v0.parquet` y `calibracion_v0.json`
- **WHEN** se corre `fetch` con un almacén que solo trae los archivos del job
- **THEN** los archivos calibrados quedan intactos

#### Scenario: Reproducible
- **WHEN** se corre el script dos veces sobre las mismas campañas
- **THEN** los parquet y JSON de salida son iguales

