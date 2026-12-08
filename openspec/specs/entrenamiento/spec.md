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


### Requirement: Param `transformacion`
Los modelos `dmd_entradas` y `ae_dmd` SHALL aceptar `params.transformacion` con valor ausente, `"ninguna"` o `"log1p"`; ausente equivale a `"ninguna"` y el resultado SHALL ser el de antes. Otro modelo que lo traiga SHALL rechazarse. Con `"log1p"`, `dmd_entradas` SHALL exigir `espacio = "ampliado"`, `pesos = false` y `entradas = ["meteo"]`, y `ae_dmd` SHALL exigir `beta = 0`, `entradas = ["meteo"]` y no traer `busqueda`. Un valor inválido o una combinación no admitida SHALL rechazarse antes de leer datos, con un error que nombre `params.<campo>`.

#### Scenario: Valor inválido
- **WHEN** la campaña trae `transformacion = "log10"`
- **THEN** el runner termina con error que menciona `params.transformacion` y no lee datos

#### Scenario: Combinación no admitida
- **WHEN** una campaña `dmd_entradas` trae `transformacion = "log1p"` y `pesos = true`
- **THEN** el runner termina con error que menciona `params.pesos` y no lee datos

#### Scenario: Sin el param
- **WHEN** la campaña no trae `transformacion`
- **THEN** la validación devuelve los mismos params de antes y el modelo corre sin log

### Requirement: Ventana en z-log
Con `transformacion = "log1p"`, la ventana SHALL aplicar `log1p` a los valores de las 6 series de MP (los huecos de hasta 4 h ya interpolados en µg/m³) antes del z-score. La media y la desviación SHALL salir de los valores **observados** del `train` de la ventana en log (desviación 0 se reemplaza por 1), y ningún dato de `valid` ni de test SHALL entrar en ellas. La ventana SHALL traer por serie un `tope` = `log1p(2 × máximo observado del train)`. `raw`, `target`, `umbrales` y `observado` SHALL quedar en µg/m³; la meteo y el calendario NO SHALL cambiar.

#### Scenario: Z-score en log
- **GIVEN** una serie con valores observados y un hueco corto interpolado
- **WHEN** se arma la ventana con `log1p`
- **THEN** `z` es `(log1p(valor) − media) / desv` con la media y la desviación de los observados del `train` en log, y el valor interpolado es el de la interpolación en µg/m³

#### Scenario: Escala original intacta
- **WHEN** se arma la ventana con `log1p`
- **THEN** `raw`, `target` y `umbrales` coinciden con los de la ventana sin transformación

### Requirement: Vuelta a µg/m³ por pasos
Con `log1p`, el modelo SHALL entregar por fila `t` y serie `s` los 24 pasos `x[t, k, s]` desnormalizados en escala log. La predicción SHALL ser `mean_k expm1(min(x[t,k,s] + σ²[k,s]/2, tope[s]))`, con `σ² = 0` en la salida sin corrección; el promedio SHALL hacerse después del `expm1`. Las filas que antes daban NaN SHALL seguir dando NaN. El promedio en z de los 24 pasos, antes de desnormalizar, SHALL coincidir con la predicción lineal sin transformación. Se SHALL contar por ventana y tramo los pasos finitos y los recortados por el tope.

#### Scenario: Promedio después del expm1
- **GIVEN** pasos `x` conocidos y sin tope activo
- **WHEN** se finaliza
- **THEN** el resultado es el promedio de `expm1` de cada paso, no `expm1` del promedio

#### Scenario: Tope
- **WHEN** un paso en log supera el tope de su serie
- **THEN** se usa el tope en ese paso y se cuenta como recortado

#### Scenario: Equivalencia lineal
- **WHEN** se promedian en z los 24 pasos del modelo
- **THEN** el resultado es igual, dentro de 1e-6, a la predicción en z del modelo sin transformación

### Requirement: Corrección de sesgo con σ²
`σ²[k, s]` SHALL ser la varianza (ddof = 0, centrada) de `e = log1p(raw[t+k, s]) − x[t, k, s]`, sobre las filas `t` del tramo `train` de la ventana con estado usable, con `t + k` dentro del `train` y `observado[t+k, s]`, calculada con el modelo de esa misma ventana. NO SHALL usar datos de `valid` ni del test. Una celda con menos de 30 residuos SHALL quedar con `σ² = 0` y registrarse en `sin_corregir`. La corrección SHALL aplicarse a los tres tramos de la ventana (`train` y `valid` o `test`).

#### Scenario: Sin fuga
- **WHEN** cambian los valores de `valid` de una ventana
- **THEN** su `σ²` no cambia

#### Scenario: Solo filas con paso en el train
- **WHEN** la fila `t` es una de las últimas 24 del `train`
- **THEN** no aporta residuos a los pasos `k` con `t + k` fuera del `train`

#### Scenario: Celda con pocos residuos
- **WHEN** una celda tiene menos de 30 residuos
- **THEN** su `σ²` es 0 y la celda aparece en `sin_corregir`

#### Scenario: Sesgo corregido
- **GIVEN** datos sintéticos con ruido lognormal alrededor de la predicción en log
- **WHEN** se comparan la salida con y sin corrección
- **THEN** el valor absoluto del sesgo con corrección es menor que sin ella

### Requirement: Salida alterna del run `zona`
Si el modelo devuelve `alternativa`, el run `zona` SHALL escribir por serie `<slug>/predictions_bc.parquet` (mismas columnas que `predictions.parquet`) y `<slug>/metrics_bc.json` (mismo formato que `metrics.json`), calculados con la salida con corrección, y en `zona/` el archivo `log.json` con `transformacion`, `sigma2` y `n` por ventana, serie y paso, `sin_corregir`, `tope` por ventana y serie y `recortes` por ventana, tramo y serie. La salida principal (`predictions.parquet`, `metrics.json`, `metricas.parquet`) SHALL ser la sin corrección. Sin `alternativa` NO SHALL escribirse ninguno de estos archivos y la salida SHALL ser la de antes.

#### Scenario: Run con log
- **WHEN** corre `zona` con `transformacion = "log1p"`
- **THEN** cada una de las 6 carpetas trae `predictions_bc.parquet` y `metrics_bc.json`, y `zona/` trae `log.json` con `σ²` de las 37 ventanas

#### Scenario: Run sin log
- **WHEN** corre `zona` sin `transformacion`
- **THEN** no se escribe `predictions_bc.parquet`, `metrics_bc.json` ni `log.json`

#### Scenario: Principal sin corrección
- **WHEN** se importa una campaña log
- **THEN** `metricas.parquet` sale de `predictions.parquet` (sin corrección) y no incluye la alterna
