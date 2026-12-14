## MODIFIED Requirements

### Requirement: Params del modelo `koopman_hp`
El modelo `koopman_hp` SHALL correr solo con el run `zona` y aceptar `params.fase` (`busqueda` o `reajuste`), `params.aumentado` (bool), `params.decoder` (`mlp` o `lineal`), `params.w_lin_base` (positivo), `params.entradas` (solo `["meteo","calendario"]`), `params.h` (solo 144), `params.m` (solo 24), `params.semillas` (3 en reajuste; la búsqueda usa 1), `params.seed` (0), `params.paso_ventanas` (3), `params.tolerancia` (0,02), `params.ponderar` (bool, por defecto true), `params.factores_w_lin` (lista de números positivos, por defecto `[1, 5, 20]`), `params.params_r` (lista de `sigmoide` y/o `exp`, por defecto las dos) y `params.semillas_busqueda` (lista de enteros ≥ 0, por defecto `[seed]`; solo con `fase = busqueda`). `params.elegida` (`{w_lin_factor, param_r, corte}`, con `w_lin_factor` un número positivo, `param_r` ∈ {`sigmoide`, `exp`} y `corte` ∈ {15, 30, 45, 60}) SHALL ser obligatorio con `fase = reajuste` y rechazarse con `busqueda`. `fase`, `aumentado`, `decoder` y `w_lin_base` SHALL ser obligatorios salvo con `params.prueba = true`, caso en que SHALL rechazarse junto con `elegida`. Un valor inválido o un campo obligatorio ausente SHALL rechazarse antes de leer datos con un error que nombre `params.<campo>`. Importar `sinca.train.config` NO SHALL importar `torch`.

#### Scenario: Config válida
- **WHEN** la campaña trae `fase = "busqueda"`, `aumentado = true`, `decoder = "lineal"` y `w_lin_base = 0,85`
- **THEN** la validación devuelve `h` = 144, `m` = 24, `semillas` = 1, `paso_ventanas` = 3, `tolerancia` = 0,02, `ponderar` = true, `factores_w_lin` = [1, 5, 20], `params_r` = [`sigmoide`, `exp`] y `semillas_busqueda` = [0]

#### Scenario: Sin ponderación con 3 semillas
- **WHEN** la campaña trae `fase = "busqueda"`, `ponderar = false`, `factores_w_lin = [0.2, 1, 5]`, `params_r = ["sigmoide"]` y `semillas_busqueda = [0, 1, 2]`
- **THEN** la validación los acepta y los devuelve tal cual

#### Scenario: Lista vacía o repetida
- **WHEN** `factores_w_lin` es `[]` o `[1, 1]`, `params_r` es `[]` o `semillas_busqueda` es `[]` o `[0, 0]`
- **THEN** el runner termina con error que menciona `params.<campo>` y no lee datos

#### Scenario: Semillas de búsqueda en reajuste
- **WHEN** la campaña trae `fase = "reajuste"` y `semillas_busqueda`
- **THEN** el error menciona `params.semillas_busqueda`

#### Scenario: Reajuste sin elegida
- **WHEN** la campaña trae `fase = "reajuste"` y no trae `elegida`
- **THEN** el runner termina con error que menciona `params.elegida` y no lee datos

#### Scenario: Corte inválido
- **WHEN** `elegida.corte` es 20
- **THEN** el error menciona `params.elegida.corte`

#### Scenario: Prueba con campo medido
- **WHEN** la campaña trae `prueba = true` y `w_lin_base`
- **THEN** el runner termina con error que menciona `params.w_lin_base`

### Requirement: Pérdida ponderada y pérdidas por época
La pérdida SHALL ser `L_rec + L_pred + w_lin·L_lin` con K = {1, 4, 8, 12, 16, 20, 24}. `L_pred` SHALL ser Σ w·e² / Σ w sobre las filas, K y series con valores finitos del lote, con `w = 1 + max(0, y − umbral)`, y real a `t+k` en µg/m³ y umbral 50 (MP2.5) y 150 (MP10); con `ponderar = false`, `L_pred` SHALL ser la media de `e²` (todos los `w` valen 1). `L_lin` SHALL ser `num_lin / den_lin` sobre el `z` completo, con `num_lin` la media de ‖ẑ_{t+k} − z_{t+k}‖² y `den_lin` la media de ‖z_{t+k}‖², con gradiente en numerador, objetivo y denominador. El historial SHALL traer por época `rec`, `pred`, `lin`, `num_lin` y `den_lin`. Los valores de `w_lin` SHALL ser `w_lin_base` × cada factor de `factores_w_lin`.

#### Scenario: Peso de pico
- **GIVEN** un error idéntico en una hora de 150 µg/m³ de MP2.5 (w = 101) y en otra de 10 µg/m³ (w = 1)
- **WHEN** se calcula `L_pred` con `ponderar = true`
- **THEN** la hora de pico pesa 101 veces la otra y el divisor es la suma de pesos

#### Scenario: Sin ponderación
- **WHEN** se calcula `L_pred` con `ponderar = false` sobre las mismas entradas
- **THEN** el valor es la media de `e²` de las celdas válidas e igual a `koopman.perdida_pred` con todos los `w` en 1

#### Scenario: Denominador con gradiente
- **WHEN** se calcula `L_lin` y se hace `backward`
- **THEN** el gradiente llega a `z_{t+k}` por el numerador y por el denominador

#### Scenario: Historial
- **WHEN** se entrena 60 épocas
- **THEN** el historial trae 60 valores de `rec`, `pred`, `lin`, `num_lin` y `den_lin`, y `lin` = `num_lin` / `den_lin` en cada uno

### Requirement: Búsqueda y elección
Con `fase = "busqueda"`, la campaña SHALL correr los combos (`factores_w_lin` × `params_r`) en las 12 ventanas de `ventanas_busqueda(3)` y en la de test, con las semillas de `semillas_busqueda`. Los candidatos SHALL ser los pares (combo, corte) y el puntaje y el F1 de cada uno SHALL calcularse sobre el ensamble de las semillas (media de las predicciones; una fila sin todas las semillas queda fuera). El puntaje SHALL ser el `rmse_pond` medio de las 6 series y las 12 ventanas de búsqueda en filas comunes de los candidatos. La elegida SHALL ser la de mayor F1 del `ICAP_zona` entre los candidatos a ≤ 2 % del mejor `rmse_pond`; en empate, la de menor `rmse_pond`. El test NO SHALL intervenir en la elección; `configs.json` SHALL traer por candidato `test_rmse_pond` y `test_f1` solo como descripción, más las métricas de cada semilla. `hp_predicciones.parquet` SHALL traer las predicciones por semilla y la del ensamble. El identificador del combo SHALL ser `x<factor>_<param_r>`, sin decimales cuando el factor es entero (×1 → `x1_sigmoide`; ×0,2 → `x0.2_sigmoide`).

#### Scenario: Elegida dentro del 2 %
- **GIVEN** dos candidatos con `rmse_pond` 20,0 y 20,4
- **WHEN** el segundo tiene mayor F1
- **THEN** la elegida es el segundo; con 20,5 sería el primero

#### Scenario: Test no decide
- **WHEN** se cambian las predicciones de test de un candidato
- **THEN** la elegida no cambia

#### Scenario: Conteo con los defaults
- **WHEN** corre la búsqueda con 12 ventanas de búsqueda, test, 6 combos y 1 semilla
- **THEN** hay 78 entrenamientos de 60 épocas y 13 precalentados

#### Scenario: Conteo con 3 combos y 3 semillas
- **WHEN** corre la búsqueda con 12 ventanas de búsqueda, test, 3 combos y 3 semillas
- **THEN** hay 117 entrenamientos de 60 épocas y 39 precalentados

#### Scenario: Ensamble
- **WHEN** las semillas 0, 1 y 2 predicen 10,0, 12,0 y 14,0 en una fila
- **THEN** la fila del ensamble vale 12,0 y el puntaje del candidato se calcula con ella
