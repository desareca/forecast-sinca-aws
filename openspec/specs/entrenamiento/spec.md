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
El runner SHALL rechazar, antes de leer datos, un modelo o una serie inexistente, terminando con código distinto de 0 y un mensaje que nombre el campo inválido.

#### Scenario: Modelo inexistente
- **WHEN** la config pide el modelo `xyz`
- **THEN** el runner termina con error que menciona `modelo` y no escribe `metrics.json`

### Requirement: Modelo de persistencia
La persistencia SHALL predecir en `t` el promedio de las 24 horas `t−23 … t`, sobre la grilla horaria completa. Si falta alguna de esas horas, no SHALL haber predicción y la fila no SHALL evaluarse. `metrics.json` SHALL informar filas totales y evaluadas por tramo.

#### Scenario: Predicción completa
- **WHEN** las 24 horas previas tienen dato
- **THEN** el predicho es su promedio

#### Scenario: Hueco en las 24 horas
- **WHEN** falta una hora de las 24 previas
- **THEN** la fila no tiene predicción y no cuenta en `n`

### Requirement: Evaluación sobre la partición compartida
El runner SHALL evaluar cada ventana (`train` y `valid`), el test y el tramo `ref` con la partición de la campaña, y guardar en `predictions.parquet` las predicciones de `valid` y `test`.

#### Scenario: Cobertura de la evaluación
- **WHEN** termina una corrida de persistencia
- **THEN** `metrics.json` trae filas para las 36 ventanas en `train` y `valid`, para `test` y para `ref`, con las 4 métricas

### Requirement: Imagen de entrenamiento
La imagen `sinca-train` SHALL construirse desde `docker/train.Dockerfile` con solo el extra `train` (sin pandera ni requests), etiquetada con el SHA del commit, y cumplir el contrato de SageMaker: leer `/opt/ml/input/config/hyperparameters.json`, terminar con código distinto de 0 si falla y escribir el motivo en `/opt/ml/output/failure`. `make train-smoke` SHALL correrla en local.

#### Scenario: Smoke en local
- **WHEN** se corre `make train-smoke`
- **THEN** la imagen termina con código 0 y deja la salida de una serie en la carpeta local

#### Scenario: Falla con motivo
- **WHEN** la imagen corre con una config inválida
- **THEN** termina con código distinto de 0 y `/opt/ml/output/failure` contiene el motivo
