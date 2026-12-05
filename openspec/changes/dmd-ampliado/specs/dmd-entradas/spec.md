## ADDED Requirements

### Requirement: Espacio ampliado
`dmd_entradas` SHALL aceptar `params.espacio` ∈ {`base`, `ampliado`}, con `base` por defecto; otro valor SHALL rechazarse antes de leer datos con un error que nombre `params.espacio`. `base` SHALL ser la búsqueda de 27 de D38, con el mismo resultado que en 011. `ampliado` SHALL probar 72 configuraciones: `h` ∈ {24, 48, 96, 144} × retardos de meteo `m` ∈ {24, 48} × `r` ∈ {256, 384, completo} × ridge `e` ∈ {1e-3, 1e-4, 1e-5}, en orden fijo (`h`, `m`, `r`, ridge). `completo` SHALL ser `min(dim, rango)`. Las configuraciones cuyo `r` efectivo (`min(r, dim)`) coincida con otra de igual `h`, `m` y ridge SHALL calcularse una sola vez y copiar su puntaje y F1 (`duplicada_de` = índice de la original). `m` solo SHALL existir en `ampliado`.

#### Scenario: 72 entradas, 66 calculadas
- **WHEN** termina la búsqueda con `espacio = "ampliado"`
- **THEN** `configs.json` trae 72 entradas, 66 calculadas y 6 con `duplicada_de`, y una sola marcada como elegida

#### Scenario: Duplicadas con `h` = 24
- **WHEN** `h` = 24 y `m` = 24 (dim 264), o `h` = 24 y `m` = 48 (dim 384)
- **THEN** `r` = 384 y `r` = completo dan el mismo `r` efectivo, y la segunda copia el puntaje de la primera

#### Scenario: Base sin cambios
- **WHEN** la campaña no trae `espacio`
- **THEN** la búsqueda y `configs.json` son los de 011 (27 entradas, sin `m`)

#### Scenario: Espacio inválido
- **WHEN** la campaña trae `espacio = "grande"`
- **THEN** el runner termina con error que menciona `params.espacio` y no lee datos

### Requirement: Retardos de meteo
El número de retardos de la meteo en el estado (hoy 24 fijo) SHALL ser un parámetro por configuración (`m`; 24 si no se indica). El estado SHALL ser `[MP 6·h ; meteo 5·m]` y la dimensión `6h + 5m`. Con `m` = 24 todo SHALL ser idéntico a 011. Los pares y la predicción SHALL exigir meteo finita en las `m` horas del estado.

#### Scenario: Dimensión con 48 retardos
- **WHEN** `h` = 144 y `m` = 48 con 5 series de meteo
- **THEN** el estado tiene 6×144 + 5×48 = 1104 filas

#### Scenario: Regresión con 24
- **WHEN** se ajusta y predice una ventana con `m` = 24
- **THEN** el estado, los pares y la predicción son los del código anterior a este change

### Requirement: Selección por F1 dentro de la tolerancia
Con `espacio = "ampliado"`, cada configuración SHALL puntuarse como en D29 (`rmse_pond` medio de 6 series × 36 `valid`, en las filas comunes de las 72 por ventana) y además con el F1 del `ICAP_zona` sobre los días de las 36 `valid` juntas: tp, fp y fn sumados, con la definición de día y de `ICAP_zona` de `aggregate` (no se redefine) y las mismas filas comunes para todas las configuraciones. La elegida SHALL ser, entre las configuraciones con `puntaje` ≤ 1,02 × el menor, la de mayor F1; el empate lo decide el menor `puntaje` y luego el orden fijo. Si ninguna tiene F1 definido, SHALL elegirse la de menor `puntaje`. Con `espacio = "base"` la selección SHALL seguir siendo por menor `puntaje` (D29).

#### Scenario: Gana el F1 dentro de la tolerancia
- **GIVEN** la mejor config con `puntaje` 18,00 y F1 0,70, otra con 18,30 y F1 0,75, y otra con 18,50 y F1 0,90
- **WHEN** se elige
- **THEN** la elegida es la de 18,30; la de 18,50 queda fuera de la tolerancia (18,36)

#### Scenario: Empate de F1
- **WHEN** dos configuraciones dentro de la tolerancia tienen el mismo F1
- **THEN** gana la de menor `puntaje`

#### Scenario: Sin F1
- **WHEN** ninguna configuración tiene días con episodio ni predicho
- **THEN** la elegida es la de menor `puntaje`

#### Scenario: Campos de `configs.json`
- **WHEN** se abre `configs.json` de una campaña `ampliado`
- **THEN** cada entrada trae `puntaje`, `f1`, `tp`, `fp`, `fn`, `dias`, `en_tolerancia`, `r_efectivo` y `duplicada_de` (nulo si es calculada)

### Requirement: Control de test de la mejor por `rmse_pond`
`configs.json` SHALL traer `control_test` con la mejor configuración por `puntaje` y la elegida: cada una con su `rmse_pond` (media de las 6 series) y su F1 del `ICAP_zona` en el test, calculados con las funciones de `aggregate`. Si la mejor es la elegida, SHALL repetirse el mismo valor. El job NO SHALL guardar predicciones por hora de la mejor por `rmse_pond`.

#### Scenario: Mejor distinta de la elegida
- **WHEN** la mejor por `puntaje` no es la elegida
- **THEN** `control_test` trae las métricas de test de ambas y el job ajustó el test una vez más con la mejor

#### Scenario: Coincide con las métricas de la campaña
- **WHEN** se compara el `rmse_pond` y el F1 de test de la elegida en `control_test` con `metricas.parquet`
- **THEN** coinciden

### Requirement: Guardia de filas con h = 144
Antes de lanzar campañas, SHALL medirse sobre `data/`, con meteo e imputación causal (`fit` = `train` del test), para `h` ∈ {96, 144} y `m` ∈ {24, 48}: el porcentaje de pares con ambos estados finitos en 2024-01 a 2025-12-31 00:00, en el historial y en test; y el mínimo de pares por dimensión del estado en las 37 ventanas. Si con `h` = 144 y `m` = 48 el porcentaje de 2024-2025 es menor que 60, o el mínimo de pares por dimensión es menor que 5, SHALL detenerse la implementación para consultar.

#### Scenario: Bajo el umbral
- **WHEN** los pares con `h` = 144 y `m` = 48 en 2024-2025 son el 55 %
- **THEN** el implementador se detiene y consulta antes de seguir

#### Scenario: Pocos pares por dimensión
- **WHEN** la peor ventana tiene 3 pares por cada fila del estado
- **THEN** el implementador se detiene y consulta

## MODIFIED Requirements

### Requirement: Meteo en el estado
Con `meteo`, el estado SHALL ser `[MP 6×h ; meteo × m h]`: las 6 series de MP con `h` retardos y las series de meteo con `m` retardos (24 por defecto; 24 o 48 con `espacio = "ampliado"`), sin `blh`. Las series de meteo SHALL ser una lista fija de 5 (estación, variable) de SINCA, en este orden: Ñielol `pres`, Ñielol `temp`, Las Encinas `temp`, Las Encinas `wspd` y Padre Las Casas II `wspd` (D42), igual para las 37 ventanas y sin cálculo de cobertura. Las horas faltantes SHALL imputarse solo con la vecina (siguiente requisito); lo que quede sin imputar SHALL rellenarse con el último valor disponible de la serie (observado o imputado por la vecina) hasta 4 h consecutivas después de ese valor (sin interpolar), y una hora que quede sin valor SHALL dejar el estado sin usar. La meteo NO SHALL usar `interpolate_gaps` (MP sigue con D28). Cada serie SHALL normalizarse con la media y la desviación de sus valores observados (no imputados) en el `train` de la ventana. La predicción SHALL tomar solo las filas de MP en `t`.

#### Scenario: Series fijas
- **WHEN** se arma el frame con `meteo` sobre `data/validated/`
- **THEN** la meteo trae exactamente esas 5 series, en ese orden

#### Scenario: Dimensión del estado
- **WHEN** `h = 72` y hay 5 series de meteo
- **THEN** el estado tiene 6·72 + 5·24 = 552 filas, con las 6 de MP en `t` primero

#### Scenario: Hueco de meteo sin vecina
- **WHEN** falta una serie de meteo durante 5 h dentro de las 24 h del estado y la vecina tampoco tiene dato en esas horas
- **THEN** no hay predicción en esa `t`

#### Scenario: Sin fuga
- **WHEN** se cambian los valores de `valid` de una ventana
- **THEN** la media y la desviación de la meteo de esa ventana no cambian

### Requirement: Búsqueda y selección de 27
Con `espacio = "base"` (por defecto) la búsqueda SHALL probar 27 configuraciones por campaña: `h` ∈ {48, 72, 96} × `r` ∈ {64, 128, 256} × ridge `ε` ∈ {1e-2, 1e-3, 1e-4}, con `r` con tope en la dimensión del estado, en las 36 ventanas `valid`. La elegida SHALL ser una sola para las 6 series: la de menor media de `rmse_pond` (6 series × 36 ventanas), puntuada en las filas comunes de las 27 de cada ventana. Con ella se repasan las 36 ventanas y se ajusta el modelo del test con 2024-2025 (D15).

#### Scenario: 27 entradas
- **WHEN** termina la búsqueda
- **THEN** `configs.json` trae 27 entradas y una sola marcada como elegida

#### Scenario: Tope de rango
- **WHEN** `r` supera la dimensión del estado
- **THEN** el ajuste usa la dimensión del estado
