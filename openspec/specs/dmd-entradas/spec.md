# dmd-entradas Specification

## Purpose
TBD - created by archiving change dmd-entradas. Update Purpose after archive.
## Requirements
### Requirement: Entradas configurables
El modelo `dmd_entradas` SHALL aceptar `params.entradas` como lista sin repetidos de `meteo` y `calendario`; la lista vacía SHALL ser válida (control sin entradas) y el valor por defecto. Un valor fuera de ese conjunto, repetido o que no sea lista SHALL rechazarse antes de leer datos, con un error que nombre `params.entradas`. El modelo SHALL correr solo con el run `zona`.

#### Scenario: Control sin entradas
- **WHEN** la campaña trae `entradas = []`
- **THEN** el estado son las 6 series de MP con `h` retardos y no hay `B`

#### Scenario: Entrada inválida
- **WHEN** la campaña trae `entradas = ["blh"]`
- **THEN** el runner termina con error que menciona `params.entradas` y no lee datos

### Requirement: Meteo en el estado
Con `meteo`, el estado SHALL ser `[MP 6×h ; meteo × 24 h]`: las 6 series de MP con `h` retardos y las series de meteo con 24 retardos, sin `blh`. Las series de meteo SHALL ser una lista fija de 5 (estación, variable) de SINCA, en este orden: Ñielol `pres`, Ñielol `temp`, Las Encinas `temp`, Las Encinas `wspd` y Padre Las Casas II `wspd` (D42), igual para las 37 ventanas y sin cálculo de cobertura. Las horas faltantes SHALL imputarse solo con la vecina (siguiente requisito); lo que quede sin imputar SHALL rellenarse con el último valor disponible de la serie (observado o imputado por la vecina) hasta 4 h consecutivas después de ese valor (sin interpolar), y una hora que quede sin valor SHALL dejar el estado sin usar. La meteo NO SHALL usar `interpolate_gaps` (MP sigue con D28). Cada serie SHALL normalizarse con la media y la desviación de sus valores observados (no imputados) en el `train` de la ventana. La predicción SHALL tomar solo las filas de MP en `t`.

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

### Requirement: Imputación de meteo con la vecina
Con `meteo`, para cada ventana el modelo SHALL imputar `pres`, `temp` y `wspd` con `imputar_meteo` en modo `causal`, forzado al método `vecina` (sin perfil ni punto de rocío), con `fit` = `train` de la ventana, a partir de las series observadas de las 3 estaciones (también las que no están en el estado). Cada hora faltante con vecina observada en esa hora SHALL imputarse, también en huecos abiertos y desde la primera hora del hueco, hasta 720 h contadas desde el inicio del hueco; las horas siguientes SHALL quedar sin imputar. Ni el valor ni la disponibilidad de una hora imputada SHALL depender de datos posteriores a esa hora. Ningún valor observado SHALL cambiar y ninguno imputado SHALL usarse para imputar otro. La imputación SHALL hacerse una vez por ventana.

#### Scenario: Hueco de 10 h con vecina
- **GIVEN** `Ñielol|temp` con un hueco de 10 h y `Las Encinas|temp` observada
- **WHEN** se arma la ventana
- **THEN** las 10 h quedan con el valor de la regresión con la vecina y el estado de esas horas se puede usar

#### Scenario: Hueco corto con vecina
- **GIVEN** un hueco de 3 h con la vecina observada
- **WHEN** se arma la ventana
- **THEN** las 3 h se imputan con la vecina (ni se interpolan ni se arrastra el último valor)

#### Scenario: Hueco abierto
- **GIVEN** una serie que termina con 10 h faltantes y la vecina observada en esas horas
- **WHEN** se arma la ventana
- **THEN** esas 10 h se imputan

#### Scenario: Sin perfil
- **GIVEN** un hueco de 10 h sin vecina observada en esas horas
- **WHEN** se arma la ventana
- **THEN** no hay perfil de respaldo: solo las 4 primeras horas toman el último valor disponible y las 6 siguientes quedan sin valor

#### Scenario: Ffill corto
- **GIVEN** un hueco de 3 h sin vecina observada en esas horas
- **WHEN** se arma la ventana
- **THEN** las 3 h toman el último valor observado antes del hueco, sin usar el valor que lo cierra

#### Scenario: Ffill con tope
- **GIVEN** un hueco de 5 h sin vecina observada
- **WHEN** se arma la ventana
- **THEN** las 4 primeras horas toman el último valor observado y la quinta queda sin valor

#### Scenario: Ffill desde un valor imputado
- **GIVEN** un hueco de 10 h con la vecina observada solo en las 2 primeras horas
- **WHEN** se arma la ventana
- **THEN** las 2 primeras horas se imputan con la vecina, las 4 siguientes repiten el valor imputado de la hora 2 y las 4 últimas quedan sin valor

#### Scenario: Hueco inicial sin vecina
- **GIVEN** una serie que empieza con 3 h faltantes y sin vecina observada
- **WHEN** se arma la ventana
- **THEN** esas horas quedan sin valor (no hay valor previo)

#### Scenario: Sin dato futuro
- **GIVEN** la meteo de una ventana con datos hasta el final y la misma cortada en `t`
- **WHEN** se arman ambas con el mismo `fit`
- **THEN** los valores de meteo y las horas imputadas hasta `t` son idénticos

#### Scenario: Ajuste solo con el train
- **WHEN** se cambian los valores de `valid` de una ventana
- **THEN** el offset, la pendiente, el intercepto y la correlación de la vecina de esa ventana no cambian

#### Scenario: Tope de 720 h
- **GIVEN** un hueco de 800 h con la vecina observada en todas esas horas
- **WHEN** se imputa
- **THEN** las primeras 720 h del hueco se imputan y las 80 siguientes quedan sin imputar

### Requirement: Calendario como control
Con `calendario`, el control `c_t` SHALL tener 6 columnas: seno y coseno de `fourier_daily`, seno y coseno del día de la semana, `is_holiday` y `gec_window`, con los mismos valores que las features de LightGBM (una sola función compartida). SHALL calcularse sobre la grilla y 23 h más al final, y normalizarse con la media y la desviación del `train` de la ventana (desviación 0 → 1). `fourier_daily` SHALL medirse en UTC igual que LightGBM.

#### Scenario: Igual que LightGBM
- **WHEN** se calculan las columnas del calendario para un índice horario
- **THEN** coinciden con las de `build_features` en los mismos timestamps

#### Scenario: Futuro conocido
- **WHEN** `t` es la última hora con target
- **THEN** `c_t … c_{t+23}` existen y no dependen de datos de MP

### Requirement: Ajuste con control y ridge conjunto
El ajuste SHALL usar los pares `(x_t, c_t, x_{t+1})` del `train` con ambos estados finitos y `t+1` dentro del `train` (corte de 24 h). SHALL proyectar el estado a la base `V_r` de la SVD de `X1` y resolver por ridge, con un solo `λ = ε·σ₁²` para `[Ã B̃]` juntos, `x̃_{t+1} = Ã x̃_t + B̃ c_t`. Con pesos, cada par lleva el `w` de D29 calculado solo con las 6 series de MP. Sin calendario, `Ã` SHALL coincidir con el operador ridge del DMD de 009 para el mismo `ε`.

#### Scenario: Sistema con control
- **WHEN** se ajusta, con `r` igual al rango y `ε` casi nulo, un sistema lineal sintético con `A` y `B` conocidas
- **THEN** `Ã` y `B̃` reproducen la dinámica del sistema

#### Scenario: Sin control
- **WHEN** `entradas` no incluye `calendario`
- **THEN** `Ã` es igual al `K̃` que da `dmd.operator` con el mismo `ε`

#### Scenario: Peso solo con MP
- **WHEN** una serie de meteo toma un valor muy alto y MP no supera su umbral
- **THEN** el par pesa 1

### Requirement: Rollout con control
La predicción de `t` SHALL aplicar 24 pasos y devolver el promedio desnormalizado de las 6 series de MP: el paso 1 usa `c_t` y los pasos 2 a 24 usan `c_{t+1} … c_{t+23}`. El estado inicial SHALL exigir la fila `t` observada en las 6 series de MP (D28).

#### Scenario: Equivale a iterar
- **WHEN** se compara la predicción con iterar `x̃_{k+1} = Ã x̃_k + B̃ c_k` durante 24 pasos y promediar
- **THEN** coinciden dentro de la tolerancia numérica

#### Scenario: Sin control
- **WHEN** `B̃` es cero
- **THEN** la predicción es la del rollout autónomo de 009

### Requirement: Búsqueda y selección de 27
La búsqueda SHALL probar 27 configuraciones por campaña: `h` ∈ {48, 72, 96} × `r` ∈ {64, 128, 256} × ridge `ε` ∈ {1e-2, 1e-3, 1e-4}, con `r` con tope en la dimensión del estado, en las 36 ventanas `valid`. La elegida SHALL ser una sola para las 6 series: la de menor media de `rmse_pond` (6 series × 36 ventanas), puntuada en las filas comunes de las 27 de cada ventana. Con ella se repasan las 36 ventanas y se ajusta el modelo del test con 2024-2025 (D15).

#### Scenario: 27 entradas
- **WHEN** termina la búsqueda
- **THEN** `configs.json` trae 27 entradas y una sola marcada como elegida

#### Scenario: Tope de rango
- **WHEN** `r` supera la dimensión del estado
- **THEN** el ajuste usa la dimensión del estado

### Requirement: Medición de cobertura de estados
Antes de lanzar campañas, SHALL medirse sobre `data/` el porcentaje de pares de ajuste con ambos estados finitos, con y sin meteo (5 series con imputación, `fit` = `train` del test), para `h` = 48, 72 y 96, en 2024-2025 y en test. Si con `h = 96` y meteo el porcentaje de 2024-01 a 2025-12-31 00:00 es menor que 60 %, SHALL detenerse la implementación para consultar.

#### Scenario: Bajo el umbral
- **WHEN** los pares con `h = 96` y meteo en 2024-2025 son el 55 %
- **THEN** el implementador se detiene y consulta antes de seguir

