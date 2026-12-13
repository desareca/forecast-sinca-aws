# ae-dmd Specification

## Purpose
TBD - created by archiving change ae-dmd. Update Purpose after archive.
## Requirements
### Requirement: Params del modelo `ae_dmd`
El modelo `ae_dmd` SHALL correr solo con el run `zona` y aceptar `params.entradas` (lista sin repetidos de `meteo` y `calendario`, con `meteo` obligatoria), `params.encoder` (`mlp` o `conv1d`, obligatorio), `params.beta` (número en [0, 1], obligatorio), `params.h` (144 por defecto), `params.m` (24 o 48; 24 por defecto), `params.epocas` (20), `params.semillas` (3), `params.seed` (0), `params.paso_ventanas` (3), `params.pasos_entrenamiento` (6, entre 1 y 24) y `params.busqueda` (ausente o `"gec"`). Con `busqueda = "gec"` SHALL aceptar además `epocas_min` (15), `epocas_max` (60), `mejora_min` (0,005), `paciencia_lr` (3), `paciencia_parada` (5), `lr` (1e-3) y `tolerancia` (0,05); SHALL rechazar `epocas` y `paso_ventanas`, y `entradas` distinto de `["meteo"]`. Un valor inválido o un campo obligatorio ausente SHALL rechazarse antes de leer datos, con un error que nombre `params.<campo>`. Importar `sinca.train.config` NO SHALL importar `torch`.

#### Scenario: Encoder inválido
- **WHEN** la campaña trae `encoder = "gru"`
- **THEN** el runner termina con error que menciona `params.encoder` y no lee datos

#### Scenario: Sin meteo
- **WHEN** la campaña trae `entradas = ["calendario"]`
- **THEN** el runner termina con error que menciona `params.entradas` y no lee datos

#### Scenario: Una serie
- **WHEN** la config pide `ae_dmd` con el run `pm25-enc`
- **THEN** el runner termina con error que menciona `run` y no lee datos

#### Scenario: Config válida
- **WHEN** la campaña trae `encoder = "mlp"`, `beta = 1` y `entradas = ["meteo"]`
- **THEN** la validación devuelve `h` = 144, `m` = 24, `epocas` = 20, `semillas` = 3, `paso_ventanas` = 3 y `pasos_entrenamiento` = 6

#### Scenario: β intermedio
- **WHEN** la campaña trae `beta = 0.5`
- **THEN** la validación lo acepta; con `beta = 1.5` termina con error que menciona `params.beta`

#### Scenario: Config GEC válida
- **WHEN** la campaña trae `busqueda = "gec"`, `encoder = "conv1d"`, `beta = 0.5` y `entradas = ["meteo"]`
- **THEN** la validación devuelve `epocas_min` = 15, `epocas_max` = 60, `mejora_min` = 0,005, `paciencia_lr` = 3, `paciencia_parada` = 5, `lr` = 1e-3 y `tolerancia` = 0,05

#### Scenario: GEC con épocas fijas
- **WHEN** la campaña trae `busqueda = "gec"` y `epocas = 20`
- **THEN** el runner termina con error que menciona `params.epocas` y no lee datos

### Requirement: Estado y red
El estado de entrada SHALL ser el de `dmd_entradas` (MP `6×h` con el instante `t` primero y meteo `5×m`, D38 y D42; 984 con `m` = 24 y 1104 con `m` = 48 para `h` = 144). El encoder MLP SHALL recibir el vector plano; el Conv1D SHALL recibir el mismo estado como MP de 6 canales por `h` y meteo de 5 canales por `m`. El decoder SHALL ser el mismo MLP en ambos y SHALL reconstruir solo el bloque MP `6×h` (z-score de la ventana). La meteo NO SHALL entrar al decoder.

#### Scenario: Formas del MLP
- **WHEN** se arma el modelo con `encoder = "mlp"`, `h` = 144, `m` = 24 y `d` = 64
- **THEN** el encoder pasa un lote de 984 entradas a 64 y el decoder lo lleva a 864 salidas

#### Scenario: Conv1D con el mismo estado
- **WHEN** el Conv1D recibe el mismo vector que el MLP, con `m` = 48
- **THEN** lo reordena en MP 6×144 y meteo 5×48 sin perder ni repetir valores y entrega `d` salidas

### Requirement: Dinámica latente por ridge
La dinámica SHALL ser `z_{t+1} = A z_t + B c_t` (`B` solo con calendario), con `A` y `B` ajustadas por ridge cerrado sobre los latentes de los pares de ajuste del `train` de la ventana, con `λ = ε·σ₁²` (`σ₁` = mayor valor singular de los latentes de `x_t`) y `ε` = el ridge de la config. `A` y `B` NO SHALL entrenarse por gradiente. Al terminar el entrenamiento SHALL calcularse con el encoder final.

#### Scenario: Recupera una dinámica conocida
- **GIVEN** latentes sintéticos generados con una `A` y una `B` conocidas, sin ruido
- **WHEN** se ajusta con ridge muy pequeño
- **THEN** `A` y `B` coinciden con las originales (tolerancia 1e-6)

#### Scenario: Sin calendario
- **WHEN** `entradas = ["meteo"]`
- **THEN** no hay `B` y el ajuste devuelve solo `A`

### Requirement: Pérdida y forma secuencial o conjunta
La pérdida SHALL ser `L = L_rec + β·L_pred`. `L_rec` SHALL ser el MSE de la reconstrucción del bloque MP en `t`. `L_pred` SHALL ser el MSE por paso: la media, sobre los `pasos_entrenamiento` pasos repartidos hasta 24, del error cuadrático entre el MP decodificado del instante `t+k` del rollout latente y el MP real de ese instante (z-score), solo en las filas con esos valores finitos y con `t + 24` dentro del `train`; NO SHALL ser el MSE del promedio de los pasos. Con β = 0 (secuencial) el AE SHALL entrenarse solo con reconstrucción. Con β > 0 (conjunta), `A` y `B` SHALL recalcularse al inicio de cada época con el encoder de ese momento, sin gradiente, y ser constantes dentro de la época; con `busqueda = "gec"` el ridge de esa `A` SHALL ser 1e-4. Cada entrenamiento SHALL devolver el historial de `L_rec` y `L_pred` por época. Adam con batch 256, sin scheduler ni weight decay; el lr SHALL ser 1e-3 y solo cambia por las reglas de la parada o de la bajada única del test. Sin `busqueda`, 20 épocas y sin early stopping. La misma semilla y los mismos datos SHALL dar el mismo resultado en la misma máquina.

#### Scenario: β = 0 reconstruye
- **GIVEN** estados sintéticos de bajo rango
- **WHEN** se entrena con β = 0
- **THEN** `L_rec` de la última época es menor que la de la primera y no se calcula `L_pred`

#### Scenario: β = 1 predice
- **GIVEN** una serie sintética con dinámica lineal
- **WHEN** se entrena con β = 1
- **THEN** `L_pred` de la última época es menor que la de la primera

#### Scenario: β = 0,5 predice
- **GIVEN** una serie sintética con dinámica lineal
- **WHEN** se entrena con β = 0,5
- **THEN** se calcula `L_pred` y la pérdida total usa `L_rec + 0,5·L_pred`

#### Scenario: `L_pred` por paso
- **GIVEN** un lote con errores conocidos distintos en cada paso
- **WHEN** se calcula `L_pred`
- **THEN** es la media de los errores por paso y no el error del promedio de los pasos

#### Scenario: Determinismo
- **WHEN** se entrena dos veces con la misma semilla y los mismos datos
- **THEN** los historiales y las predicciones coinciden (tolerancia 1e-6)

#### Scenario: Largo del historial
- **WHEN** `epocas` = 20 y no hay `busqueda`
- **THEN** el historial trae 20 valores de `L_rec` y 20 de `L_pred`

#### Scenario: Regresión sin `busqueda`
- **WHEN** se entrena sin `busqueda` y sin bajada de lr, con la misma semilla que antes del change
- **THEN** los pesos y el historial coinciden con los de `ae-dmd` (tolerancia 1e-6)

### Requirement: Predicción y ensamble
La predicción SHALL ser, por fila `t`: codificar `x_t`, avanzar 24 pasos latentes con `c_t … c_{t+23}`, decodificar el instante de cada paso, promediar y desnormalizar a µg/m³. SHALL quedar en NaN donde el DMDc lo dejaría (estado no finito o fila `t` de MP interpolada, D28). Ningún valor de `x_t` ni de `c` SHALL usar datos posteriores a `t`, salvo el calendario futuro, que es determinista. Con `semillas` = 3, la predicción y la reconstrucción SHALL ser la media de las 3 semillas.

#### Scenario: Sin fuga
- **WHEN** se cambian los datos posteriores a `t` en una ventana
- **THEN** la predicción en `t` no cambia

#### Scenario: Fila interpolada
- **WHEN** la fila `t` de alguna serie de MP fue interpolada
- **THEN** no hay predicción en `t`

#### Scenario: Ensamble
- **WHEN** se entrenan 3 semillas
- **THEN** la predicción guardada es la media de las 3 y las métricas salen de ella

### Requirement: Búsqueda y selección
Sin `busqueda`, la búsqueda SHALL probar 12 configuraciones, latente `d` {16, 32, 64, 128} × ridge de `A` {1e-2, 1e-3, 1e-4}, iguales en toda campaña, cada una con 3 semillas. El `puntaje` SHALL medirse en 12 ventanas `valid` (`windows()[::paso_ventanas]`, es decir 2023-01, 2023-04, … , 2025-10): `rmse_pond` medio de las 6 series y las 12 ventanas en las filas comunes de las 12 configs de cada ventana. La selección SHALL ser la de D46: entre las configs con `puntaje` ≤ 1,02 × el mejor, la de mayor F1 del `ICAP_zona` con los días de esas 12 ventanas; empate: menor `puntaje`, luego orden fijo; sin F1: menor `puntaje`. La elegida SHALL reajustarse en las 37 ventanas con 3 semillas. `control_test` SHALL traer `rmse_pond` y F1 de test de la mejor por `puntaje` y de la elegida, ajustando la mejor solo si es otra.

#### Scenario: Ventanas de búsqueda
- **WHEN** `paso_ventanas` = 3
- **THEN** son 12 ventanas, la primera `2023-01` y la última `2025-10`, con las de abril, julio y octubre de cada año

#### Scenario: Doce configs
- **WHEN** se arma el espacio
- **THEN** son 12 entradas en el orden `d`, ridge, sin duplicadas

#### Scenario: Gana el F1 dentro del 2 %
- **GIVEN** una config con `puntaje` 18,3 y F1 0,70 y otra con `puntaje` 18,0 y F1 0,65
- **WHEN** se elige
- **THEN** gana la primera

#### Scenario: Control con la misma config
- **WHEN** la mejor por `puntaje` es la elegida
- **THEN** `control_test` repite sus valores sin ajustar otra vez

### Requirement: Diagnóstico guardado
`configs.json` SHALL traer por config `puntaje`, `f1`, `tp`, `fp`, `fn`, `dias`, `en_tolerancia`, `rmse_rec` (RMSE de la reconstrucción del bloque en z-score sobre `valid`, media de ventanas y semillas) y `lambda_max` (mayor `|λ|` de `A`, media de ventanas y semillas), y `control_test`. `zona/` SHALL incluir `reconstruccion.parquet` (el test: las 6 series de MP en µg/m³ reconstruidas en `t`, media de semillas) y `entrenamiento.json` (por semilla, la curva de `L_rec` y `L_pred` por época del ajuste de test de la elegida). `zona/params.json` SHALL traer `entradas`, `dim_estado`, `retardos_meteo`, `ae` (encoder, β, épocas, semillas, `paso_ventanas`, `pasos_entrenamiento` y el `d` y el ridge de la elegida) y `seleccion` con la lista de ventanas de la búsqueda. NO SHALL escribirse `modos.parquet`, `modos_temporada.parquet` ni `operadores.npz`.

#### Scenario: Salida completa
- **WHEN** termina un run `zona` de `ae_dmd` sobre datos sintéticos
- **THEN** existen las 6 carpetas `<slug>/`, y `zona/` con `params.json`, `configs.json`, `reconstruccion.parquet` y `entrenamiento.json`, sin `modos.parquet`

#### Scenario: Params anotados
- **WHEN** se abre `zona/params.json` de una campaña con calendario
- **THEN** trae `retardos_meteo` = 48, `dim_estado` = 1104 y `ae` con `encoder`, `beta`, `d` y ridge de la elegida

#### Scenario: Curva guardada
- **WHEN** se abre `entrenamiento.json`
- **THEN** trae 3 semillas, cada una con `rec` y `pred` del largo de `epocas`

### Requirement: Campañas AE en el dashboard
Las campañas `ae_dmd` SHALL cargar en Modelos como cualquier campaña con `metricas.parquet` y `resumen.json`, y NO SHALL aparecer en las páginas DMD ni en el SHAP de Diagnóstico, sin cambios de código.

#### Scenario: Selector
- **WHEN** hay una campaña `ae_dmd` importada, sin descartes y `COMPLETA`
- **THEN** `listar` la incluye y `listar_dmd` (con `modos.parquet` o `operadores.npz`) la deja fuera

### Requirement: Early stopping por ventana
Con `busqueda = "gec"`, cada ventana `valid` con filas evaluables SHALL entrenar una red por (d, semilla) con early stopping sobre el `rmse_pond` de su mes de valid. Al final de cada época SHALL calcularse `A` por cada ridge de {1e-3, 1e-4, 1e-5} con el encoder de ese momento, pronosticarse el mes y medirse el `rmse_pond` (media de las 6 series, filas con real y predicción finitos); los 3 ridges comparten pesos y el valor vigilado SHALL ser el menor de los 3. La época 1 SHALL contar como mejora. Hay mejora si el valor baja al menos 0,5 % respecto del mejor; entonces el mejor, la mejor época y los pesos SHALL actualizarse y el contador de épocas sin mejora volver a 0. Con 3 épocas sin mejora el lr SHALL dividirse por 2 (una vez por racha; el contador no se reinicia, el lr parte en 1e-3); con 5 SHALL pararse. NO SHALL pararse antes de la época 15 ni pasar de la 60. Al terminar SHALL restaurarse los pesos de la mejor época y guardarse su número, las épocas en que bajó el lr y la curva por época. Cada semilla SHALL tener su propia mejor época.

#### Scenario: Mejora en el borde
- **GIVEN** un mejor valor de 20,0
- **WHEN** la época siguiente da 19,90 (0,5 % exacto)
- **THEN** cuenta como mejora; con 19,91 no

#### Scenario: Baja el lr y para
- **GIVEN** una época mejor y 5 épocas posteriores sin mejora, pasada la época 15
- **WHEN** corre la parada
- **THEN** el lr se divide por 2 al llegar a 3 sin mejora, se para al llegar a 5 y se restauran los pesos de la época mejor

#### Scenario: Mínimo de 15 épocas
- **GIVEN** que desde la época 2 ningún valor mejora el de la época 1
- **WHEN** corre la parada
- **THEN** entrena hasta la época 15 como mínimo, el lr baja a la mitad al llegar a 3 sin mejora y la mejor época guardada es la 1

#### Scenario: Máximo de 60 épocas
- **GIVEN** un valor que mejora más de 0,5 % en cada época
- **WHEN** corre la parada
- **THEN** se detiene en la época 60

#### Scenario: Vigila el menor de los 3 ridges
- **GIVEN** `rmse_pond` por ridge de 20,0, 19,0 y 21,0 en una época
- **WHEN** se evalúa la mejora
- **THEN** el valor vigilado es 19,0

### Requirement: Búsqueda GEC y selección al 5 %
Con `busqueda = "gec"`, la búsqueda SHALL probar 9 configuraciones, `d` {64, 128, 256} × ridge {1e-3, 1e-4, 1e-5}, en las 18 ventanas `valid` de abril a septiembre de 2023, 2024 y 2025, cada una con 3 semillas; la predicción de valid de cada config SHALL ser la media de las semillas, cada una con sus pesos de la mejor época y la `A` de ese ridge. El `puntaje` SHALL ser el `rmse_pond` medio de las 6 series y las 18 ventanas en las filas comunes de las 9 configs de cada ventana. La selección SHALL usar `tolerancia` 0,05: entre las configs con `puntaje` ≤ 1,05 × el mejor, la de mayor F1 del `ICAP_zona` con los días de esas 18 ventanas; empate: menor `puntaje`, luego orden fijo; sin F1: menor `puntaje`. `configs.json` SHALL traer por config `puntaje`, `f1`, `tp`, `fp`, `fn`, `dias`, `en_tolerancia`, `rmse_rec`, `lambda_max` y `mejor_epoca_mediana` (de sus 54 mejores épocas).

#### Scenario: Nueve configs
- **WHEN** se arma el espacio GEC
- **THEN** son 9 entradas en el orden `d`, ridge, sin duplicadas

#### Scenario: Ventanas GEC
- **WHEN** se arman las ventanas de búsqueda
- **THEN** son 18, de `2023-04` a `2025-09`, con los meses 04 a 09 de cada año

#### Scenario: Gana el F1 dentro del 5 %
- **GIVEN** una config con `puntaje` 18,9 y F1 0,70 y otra con `puntaje` 18,0 y F1 0,65
- **WHEN** se elige
- **THEN** gana la primera (18,9 ≤ 1,05 × 18,0 = 18,9, borde incluido)

#### Scenario: Fuera del 5 %
- **GIVEN** una config con `puntaje` 19,0 y F1 0,90 y otra con 18,0 y F1 0,65
- **WHEN** se elige
- **THEN** gana la segunda

#### Scenario: Ensamble con la mejor época de cada semilla
- **WHEN** las 3 semillas de una ventana tienen mejores épocas distintas
- **THEN** la predicción de la config es la media de las 3 predicciones, cada una con sus pesos

### Requirement: Reajuste y test con la mediana de épocas
Tras la selección, la elegida SHALL correrse en las ventanas `valid` que faltan: las 18 GEC SHALL reutilizar los pesos de la búsqueda y las demás con filas evaluables SHALL entrenar con la misma parada (3 semillas). Las mejores épocas de esas 35 ventanas × 3 semillas (105; 2023-01 no tiene filas en valid y no entra) SHALL dar `E` = su mediana, redondeada al entero más cercano (.5 hacia arriba), y `E_lr` = la mediana de la época de la primera bajada de lr entre las corridas donde hubo. Las predicciones de `train` y `valid` de esas ventanas SHALL usar los pesos de la mejor época y la `A` del ridge elegido. La ventana 2023-01 y `test` SHALL entrenar en modo fijo: `E` épocas, lr 1e-3, sin early stopping, con una sola bajada del lr a la mitad desde la época `E_lr + 1` si `E_lr < E`, con 3 semillas y ensamble; `test` entrena con todo su train (D15). `control_test` SHALL traer `rmse_pond` y F1 de test de la mejor por `puntaje` y de la elegida: con el mismo `d` solo cambia `A`; con otro `d` SHALL entrenarse con la mediana de sus 54 mejores épocas GEC.

#### Scenario: Mediana de épocas
- **GIVEN** 105 mejores épocas con mediana 31,5
- **WHEN** se fija el test
- **THEN** `E` = 32

#### Scenario: Una bajada de lr en el test
- **GIVEN** `E` = 30 y `E_lr` = 22
- **WHEN** entrena el test
- **THEN** el lr es 1e-3 hasta la época 22 y 5e-4 desde la 23, sin otras bajadas

#### Scenario: Sin bajada
- **GIVEN** `E_lr` ≥ `E`
- **WHEN** entrena el test
- **THEN** el lr es 1e-3 en todas las épocas

#### Scenario: Ventana sin valid
- **WHEN** la ventana `2023-01` no tiene estados evaluables en valid
- **THEN** no entra a las mejores épocas, entrena en modo fijo y su `valid` queda sin predicciones

#### Scenario: Reutiliza las GEC
- **WHEN** se reajusta la elegida
- **THEN** las 18 ventanas GEC no se reentrenan y entrenan solo las 17 restantes

### Requirement: Curvas guardadas
Con `busqueda = "gec"`, `zona/` SHALL incluir `curvas.json` con, por (d, ventana, semilla) de la búsqueda, `mejor_epoca`, `epocas`, `baja_lr`, `rmse_pond` por ridge, `rec` y `pred`; por (ventana, semilla) del reajuste, `mejor_epoca`, `epocas`, `baja_lr` y `origen` (`busqueda`, `reajuste` o `fijo`; las GEC no repiten la curva); y los datos del test (`epocas`, `baja_lr_en`). `zona/params.json` SHALL traer en `ae` `busqueda`, `tolerancia`, `d`, ridge, `epocas_test`, `epoca_baja_lr` y `mejores_epocas` (`n`, `min`, `mediana`, `max`), y `seleccion` con `tolerancia` 0,05 y las 18 ventanas. `entrenamiento.json` SHALL conservar su formato con las curvas de pérdida del ajuste de test. NO SHALL escribirse `modos.parquet` ni `operadores.npz`.

#### Scenario: Salida completa
- **WHEN** termina un run `zona` de `ae_dmd` con `busqueda = "gec"` sobre datos sintéticos
- **THEN** existen las 6 carpetas `<slug>/` y `zona/` con `params.json`, `configs.json` de 9 entradas con `control_test`, `reconstruccion.parquet`, `entrenamiento.json` y `curvas.json`, sin `modos.parquet`

#### Scenario: Curva por semilla
- **WHEN** se abre `curvas.json`
- **THEN** la búsqueda trae una entrada por d, ventana GEC y semilla, con `mejor_epoca` entre 1 y `epocas` y `epocas` entre 15 y 60

#### Scenario: Params anotados
- **WHEN** se abre `zona/params.json` de una campaña GEC
- **THEN** `ae` trae `busqueda` = `"gec"`, `epocas_test`, `epoca_baja_lr` y `mejores_epocas` con `n` = 105

### Requirement: AE β = 0 con `log1p`
Con `transformacion = "log1p"` (solo `beta = 0` y `entradas = ["meteo"]`), el AE SHALL entrenar y reconstruir en z-log y predecir los 24 pasos latentes de cada fila, decodificando el instante de cada paso. El **ensamble** de las semillas SHALL ser la media por paso en escala log; luego SHALL aplicarse la vuelta a µg/m³ (design 3 de `log-target`). La búsqueda de 12 configs (`d` {16, 32, 64, 128} × ridge {1e-2, 1e-3, 1e-4}), las 12 ventanas de puntaje (`paso_ventanas` = 3, con 2023-01 reemplazada por 2023-02), las 3 semillas, las 20 épocas fijas sin parada y la selección por F1 dentro del 2 % SHALL ser las de `ae-dmd`, evaluadas con la salida sin corrección. El reajuste de las 37 ventanas SHALL calcular `σ²` con el `train` del ensamble y producir ambas salidas. La reconstrucción del instante `t` (`reconstruccion.parquet`) SHALL ser `expm1` del valor desnormalizado en log, sin tope ni corrección, y `rmse_rec` SHALL quedar en z-log. Con `transformacion` ausente el resultado SHALL ser idéntico al de antes.

#### Scenario: Ensamble en log
- **GIVEN** 3 semillas con pasos distintos
- **WHEN** se ensambla
- **THEN** los pasos son la media en log de las 3 y la predicción sale de `finalizar` sobre esa media

#### Scenario: Equivalencia lineal del AE
- **WHEN** se promedian en z los 24 pasos de una red
- **THEN** el resultado es igual, dentro de 1e-6, al que da `predict_range_ae` antes de desnormalizar

#### Scenario: Misma búsqueda
- **WHEN** corre el AE con `log1p`
- **THEN** `configs.json` trae 12 entradas con las mismas `d` y ridge que la campaña homóloga y `control_test`

#### Scenario: Reconstrucción
- **WHEN** se escribe `reconstruccion.parquet` de una campaña log
- **THEN** está en µg/m³ (`expm1` del log desnormalizado) y `rmse_rec` de `configs.json` está en z-log

