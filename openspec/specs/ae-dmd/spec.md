# ae-dmd Specification

## Purpose
TBD - created by archiving change ae-dmd. Update Purpose after archive.
## Requirements
### Requirement: Params del modelo `ae_dmd`
El modelo `ae_dmd` SHALL correr solo con el run `zona` y aceptar `params.entradas` (lista sin repetidos de `meteo` y `calendario`, con `meteo` obligatoria), `params.encoder` (`mlp` o `conv1d`, obligatorio), `params.beta` (0 o 1, obligatorio), `params.h` (144 por defecto), `params.m` (24 o 48; 24 por defecto), `params.epocas` (20), `params.semillas` (3), `params.seed` (0), `params.paso_ventanas` (3) y `params.pasos_entrenamiento` (6, entre 1 y 24). Un valor inválido o un campo obligatorio ausente SHALL rechazarse antes de leer datos, con un error que nombre `params.<campo>`. Importar `sinca.train.config` NO SHALL importar `torch`.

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
La pérdida SHALL ser `L = L_rec + β·L_pred`. `L_rec` SHALL ser el MSE de la reconstrucción del bloque MP en `t`. `L_pred` SHALL ser el MSE entre el promedio del MP decodificado a lo largo del rollout latente y el promedio de `z` real de MP en los mismos pasos, solo en las filas con esos valores finitos y con `t + 24` dentro del `train`, usando `pasos_entrenamiento` pasos repartidos hasta 24. Con β = 0 (secuencial) el AE SHALL entrenarse solo con reconstrucción. Con β = 1 (conjunta), `A` y `B` SHALL recalcularse al inicio de cada época con el encoder de ese momento, sin gradiente, y ser constantes dentro de la época. Cada entrenamiento SHALL devolver el historial de `L_rec` y `L_pred` por época (largo `epocas`). Adam con lr 1e-3, batch 256, sin early stopping, scheduler ni weight decay. La misma semilla y los mismos datos SHALL dar el mismo resultado en la misma máquina.

#### Scenario: β = 0 reconstruye
- **GIVEN** estados sintéticos de bajo rango
- **WHEN** se entrena con β = 0
- **THEN** `L_rec` de la última época es menor que la de la primera y no se calcula `L_pred`

#### Scenario: β = 1 predice
- **GIVEN** una serie sintética con dinámica lineal
- **WHEN** se entrena con β = 1
- **THEN** `L_pred` de la última época es menor que la de la primera

#### Scenario: Determinismo
- **WHEN** se entrena dos veces con la misma semilla y los mismos datos
- **THEN** los historiales y las predicciones coinciden (tolerancia 1e-6)

#### Scenario: Largo del historial
- **WHEN** `epocas` = 20
- **THEN** el historial trae 20 valores de `L_rec` y 20 de `L_pred`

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
La búsqueda SHALL probar 12 configuraciones, latente `d` {16, 32, 64, 128} × ridge de `A` {1e-2, 1e-3, 1e-4}, iguales en toda campaña, cada una con 3 semillas. El `puntaje` SHALL medirse en 12 ventanas `valid` (`windows()[::paso_ventanas]`, es decir 2023-01, 2023-04, … , 2025-10): `rmse_pond` medio de las 6 series y las 12 ventanas en las filas comunes de las 12 configs de cada ventana. La selección SHALL ser la de D46: entre las configs con `puntaje` ≤ 1,02 × el mejor, la de mayor F1 del `ICAP_zona` con los días de esas 12 ventanas; empate: menor `puntaje`, luego orden fijo; sin F1: menor `puntaje`. La elegida SHALL reajustarse en las 37 ventanas con 3 semillas. `control_test` SHALL traer `rmse_pond` y F1 de test de la mejor por `puntaje` y de la elegida, ajustando la mejor solo si es otra.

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

