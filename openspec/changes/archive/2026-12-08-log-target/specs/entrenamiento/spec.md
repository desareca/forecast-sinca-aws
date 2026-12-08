## ADDED Requirements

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
