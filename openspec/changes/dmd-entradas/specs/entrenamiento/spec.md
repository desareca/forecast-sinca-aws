## MODIFIED Requirements

### Requirement: Validación de la config
El runner SHALL rechazar, antes de leer datos, un modelo o una serie inexistente, terminando con código distinto de 0 y un mensaje que nombre el campo inválido. El run `zona` SHALL aceptar solo modelos multiserie (`dmd`, `dmd_entradas`) y los modelos multiserie SHALL aceptar solo el run `zona`; los demás modelos siguen corriendo por serie.

#### Scenario: Modelo inexistente
- **WHEN** la config pide el modelo `xyz`
- **THEN** el runner termina con error que menciona `modelo` y no escribe `metrics.json`

#### Scenario: Modelo por serie en `zona`
- **WHEN** la config pide el run `zona` con el modelo `lightgbm_a`
- **THEN** el runner termina con error que menciona `modelo` y no lee datos

#### Scenario: DMD en una serie
- **WHEN** la config pide el modelo `dmd` con el run `pm25-enc`
- **THEN** el runner termina con error que menciona `run` y no lee datos

#### Scenario: DMD con entradas en una serie
- **WHEN** la config pide el modelo `dmd_entradas` con el run `pm25-enc`
- **THEN** el runner termina con error que menciona `run` y no lee datos

### Requirement: Run multiserie `zona`
El run `zona` SHALL evaluar la partición compartida para las 6 series con un solo modelo y escribir en `training/<campaña>/`: las 6 carpetas `<slug>/` con el formato actual (`params.json`, `metrics.json`, `predictions.parquet`, 6 métricas en las 36 ventanas, `test` y `ref`) y la carpeta `zona/` con `params.json` (config, configuración elegida, semillas y SHA), `configs.json`, `modos.parquet`, `modos_temporada.parquet` y `operadores.npz`. Con `dmd_entradas`, `zona/params.json` SHALL traer además `entradas`, `dim_estado`, las series de meteo incluidas, `imputacion` y las columnas de control. Una falla SHALL dejar el job `Failed` con el motivo en `/opt/ml/output/failure`.

#### Scenario: Salida completa
- **WHEN** termina un run `zona` de prueba sobre datos sintéticos
- **THEN** existen las 6 carpetas `<slug>/` con sus 3 archivos y `zona/` con sus 5 archivos

#### Scenario: Mismo formato que LightGBM
- **WHEN** se lee `metrics.json` de `pm25-plc2` de una campaña DMD
- **THEN** trae las mismas métricas y tramos que el de una campaña LightGBM

#### Scenario: Trazabilidad
- **WHEN** se abre `zona/params.json`
- **THEN** trae el SHA, la configuración elegida, la semilla 0 y la semilla del remuestreo

#### Scenario: Entradas anotadas
- **WHEN** se abre `zona/params.json` de una campaña `dmd_entradas` con meteo y `h = 72`
- **THEN** trae `entradas`, `dim_estado` = 552 (6·72 + 5·24), las 5 series de meteo, `imputacion` (método `vecina`, `causal`, `fit` = `train` de cada ventana) y, si hay calendario, las 6 columnas de control
