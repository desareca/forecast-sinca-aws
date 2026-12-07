# entrenamiento

## Purpose

Runner de entrenamiento que corre igual en local y en el Training Job de SageMaker: una corrida por serie, salida trazable y el modelo de persistencia como referencia.
## Requirements
### Requirement: Runner de entrenamiento con el mismo código en local y en AWS
`sinca.train` SHALL ejecutar una corrida (una serie, un modelo) leyendo `validated/` y escribiendo su salida en una carpeta local o en `s3://`, con el mismo código en ambos casos. La salida SHALL ir en `training/<campaña>/<run>/`: `params.json` (config y SHA del commit), `metrics.json` y `predictions.parquet`.

#### Scenario: Corrida local
- **WHEN** se corre el runner sobre `data/` con la serie `pm25-plc2` y salida local
- **THEN** quedan `params.json`, `metrics.json` y `predictions.parquet` en la carpeta de salida

#### Scenario: Trazabilidad
- **WHEN** se abre `params.json`
- **THEN** trae el SHA del commit, el modelo, sus parámetros y la partición usada

### Requirement: Validación de la config
El runner SHALL rechazar, antes de leer datos, un modelo o una serie inexistente, terminando con código distinto de 0 y un mensaje que nombre el campo inválido. El run `zona` SHALL aceptar solo modelos multiserie (`dmd`, `dmd_entradas`, `ae_dmd`) y los modelos multiserie SHALL aceptar solo el run `zona`; los demás modelos siguen corriendo por serie.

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

#### Scenario: AE + DMDc en una serie
- **WHEN** la config pide el modelo `ae_dmd` con el run `pm25-enc`
- **THEN** el runner termina con error que menciona `run` y no lee datos

### Requirement: Modelo de persistencia
La persistencia SHALL predecir en `t` el promedio de las 24 horas `t−23 … t`, sobre la grilla horaria completa. Si falta alguna de esas horas, no SHALL haber predicción y la fila no SHALL evaluarse. `metrics.json` SHALL informar filas totales y evaluadas por tramo.

#### Scenario: Predicción completa
- **WHEN** las 24 horas previas tienen dato
- **THEN** el predicho es su promedio

#### Scenario: Hueco en las 24 horas
- **WHEN** falta una hora de las 24 previas
- **THEN** la fila no tiene predicción y no cuenta en `n`

### Requirement: Evaluación sobre la partición compartida
El runner SHALL evaluar cada ventana (`train` y `valid`), el test y el tramo `ref` con la partición de la campaña, y guardar en `predictions.parquet` las predicciones de `valid` y `test`. Un modelo SHALL entregar sus predicciones por ventana y tramo, para que pueda ajustarse una vez por ventana. Un modelo que predice la serie entera (persistencia) SHALL dar las mismas cifras que antes del cambio. Si el modelo entrega diagnóstico, el runner SHALL escribirlo en `diagnostico.json`.

#### Scenario: Cobertura de la evaluación
- **WHEN** termina una corrida de persistencia o de LightGBM
- **THEN** `metrics.json` trae filas para las 36 ventanas en `train` y `valid`, para `test` y para `ref`, con las 6 métricas

#### Scenario: Persistencia sin cambios
- **WHEN** se corre la persistencia sobre `data/` con las 6 series
- **THEN** el `rmse_pond` medio de las 6 en `ref` es 26.62 (por serie 23.51, 30.40, 19.24, 29.05, 25.23 y 32.31)

#### Scenario: Modelo por ventana
- **WHEN** un modelo ajusta uno distinto en cada ventana
- **THEN** las predicciones de `train` y `valid` de una ventana salen del modelo ajustado con su train

### Requirement: Imagen de entrenamiento
La imagen `sinca-train` SHALL construirse desde `docker/train.Dockerfile` con solo el extra `train` (que incluye `lightgbm` y `torch` en su versión CPU; sin pandera ni requests, y sin las librerías CUDA) y con `libgomp1` instalado, etiquetada con el SHA del commit, y cumplir el contrato de SageMaker: leer `/opt/ml/input/config/hyperparameters.json`, terminar con código distinto de 0 si falla y escribir el motivo en `/opt/ml/output/failure`. `make train-smoke` SHALL correrla en local. La imagen `dev` SHALL traer también `torch` CPU para los tests.

#### Scenario: Smoke en local
- **WHEN** se corre `make train-smoke`
- **THEN** la imagen termina con código 0 y deja la salida de una serie en la carpeta local

#### Scenario: LightGBM disponible
- **WHEN** se importa `lightgbm` dentro de la imagen
- **THEN** no hay error de librerías

#### Scenario: Torch CPU disponible
- **WHEN** se importa `torch` dentro de la imagen `sinca-train`
- **THEN** no hay error de librerías, `torch.cuda.is_available()` es falso y no hay paquetes `nvidia-*` instalados

#### Scenario: Falla con motivo
- **WHEN** la imagen corre con una config inválida
- **THEN** termina con código distinto de 0 y `/opt/ml/output/failure` contiene el motivo

### Requirement: Run multiserie `zona`
El run `zona` SHALL evaluar la partición compartida para las 6 series con un solo modelo y escribir en `training/<campaña>/`: las 6 carpetas `<slug>/` con el formato actual (`params.json`, `metrics.json`, `predictions.parquet`, 6 métricas en las 36 ventanas, `test` y `ref`) y la carpeta `zona/` con `params.json` (config, configuración elegida, semillas y SHA) y `configs.json`; con `dmd` y `dmd_entradas`, además `modos.parquet`, `modos_temporada.parquet` y `operadores.npz`. Con `dmd_entradas`, `zona/params.json` SHALL traer además `entradas`, `dim_estado`, las series de meteo incluidas, `imputacion` y las columnas de control. Con `espacio = "ampliado"`, SHALL traer también `espacio`, `retardos_meteo` (los de la elegida) y `seleccion` (criterio `f1_en_tolerancia`, tolerancia 0,02, mejor por `rmse_pond`, número de configuraciones en tolerancia y número de días de F1); con meteo, `zona/` SHALL incluir además `meteo_test.parquet`. Con `ae_dmd`, `zona/` SHALL incluir `reconstruccion.parquet` y `entrenamiento.json` y NO SHALL incluir `modos.parquet`, `modos_temporada.parquet` ni `operadores.npz`. Una falla SHALL dejar el job `Failed` con el motivo en `/opt/ml/output/failure`.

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

#### Scenario: Campaña `ae_dmd`
- **WHEN** termina un run `zona` de `ae_dmd` sobre datos sintéticos
- **THEN** `zona/` trae `params.json`, `configs.json`, `reconstruccion.parquet` y `entrenamiento.json`, y no trae `modos.parquet` ni `operadores.npz`

