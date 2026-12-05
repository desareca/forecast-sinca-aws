## MODIFIED Requirements

### Requirement: Run multiserie `zona`
El run `zona` SHALL evaluar la partición compartida para las 6 series con un solo modelo y escribir en `training/<campaña>/`: las 6 carpetas `<slug>/` con el formato actual (`params.json`, `metrics.json`, `predictions.parquet`, 6 métricas en las 36 ventanas, `test` y `ref`) y la carpeta `zona/` con `params.json` (config, configuración elegida, semillas y SHA), `configs.json`, `modos.parquet`, `modos_temporada.parquet` y `operadores.npz`. Con `dmd_entradas`, `zona/params.json` SHALL traer además `entradas`, `dim_estado`, las series de meteo incluidas, `imputacion` y las columnas de control. Con `espacio = "ampliado"`, SHALL traer también `espacio`, `retardos_meteo` (los de la elegida) y `seleccion` (criterio `f1_en_tolerancia`, tolerancia 0,02, mejor por `rmse_pond`, número de configuraciones en tolerancia y número de días de F1); con meteo, `zona/` SHALL incluir además `meteo_test.parquet`. Una falla SHALL dejar el job `Failed` con el motivo en `/opt/ml/output/failure`.

#### Scenario: Salida completa
- **WHEN** termina un run `zona` de prueba sobre datos sintéticos
- **THEN** existen las 6 carpetas `<slug>/` con sus 3 archivos y `zona/` con sus 5 archivos (6 con meteo)

#### Scenario: Mismo formato que LightGBM
- **WHEN** se lee `metrics.json` de `pm25-plc2` de una campaña DMD
- **THEN** trae las mismas métricas y tramos que el de una campaña LightGBM

#### Scenario: Trazabilidad
- **WHEN** se abre `zona/params.json`
- **THEN** trae el SHA, la configuración elegida, la semilla 0 y la semilla del remuestreo

#### Scenario: Entradas anotadas
- **WHEN** se abre `zona/params.json` de una campaña `dmd_entradas` con meteo y `h = 72`
- **THEN** trae `entradas`, `dim_estado` = 552 (6×72 + 5×24), las 5 series de meteo, `imputacion` (método `vecina`, `causal`, `fit` = `train` de cada ventana) y, si hay calendario, las 6 columnas de control

#### Scenario: Campaña ampliada
- **WHEN** se abre `zona/params.json` de una campaña con `espacio = "ampliado"` cuya elegida tiene `h` = 144 y `m` = 48
- **THEN** trae `retardos_meteo` = 48, `dim_estado` = 1104 y `seleccion` con el criterio y la mejor por `rmse_pond`

#### Scenario: Campaña anterior
- **WHEN** se abre `zona/params.json` de una campaña de 011
- **THEN** no trae `espacio` ni `retardos_meteo` y el dashboard asume `base` y 24
