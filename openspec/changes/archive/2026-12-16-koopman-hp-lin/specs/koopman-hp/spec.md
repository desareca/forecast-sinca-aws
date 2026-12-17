## MODIFIED Requirements

### Requirement: Params del modelo `koopman_hp`
El modelo `koopman_hp` SHALL correr solo con el run `zona` y aceptar `params.fase` (`busqueda` o `reajuste`), `params.aumentado` (bool), `params.decoder` (`mlp` o `lineal`), `params.w_lin_base` (positivo), `params.entradas` (solo `["meteo","calendario"]`), `params.h` (solo 144), `params.m` (solo 24), `params.semillas` (3 en reajuste; la búsqueda usa 1), `params.seed` (0), `params.paso_ventanas` (3), `params.tolerancia` (0,02), `params.ponderar` (bool, por defecto true), `params.factores_w_lin` (lista de números positivos, por defecto `[1, 5, 20]`), `params.params_r` (lista de `sigmoide` y/o `exp`, por defecto las dos), `params.semillas_busqueda` (lista de enteros ≥ 0, por defecto `[seed]`; solo con `fase = busqueda`), `params.l_lin` (`z2` o `centrada`, por defecto `z2`) y `params.redes_busqueda` (`{ventanas, semillas}`: listas no vacías y sin repetidos, de nombres de ventana y de enteros ≥ 0 contenidos en `semillas_busqueda`; por defecto ausente; solo con `fase = busqueda`). `params.elegida` (`{w_lin_factor, param_r, corte}`, con `w_lin_factor` un número positivo, `param_r` ∈ {`sigmoide`, `exp`} y `corte` ∈ {15, 30, 45, 60}) SHALL ser obligatorio con `fase = reajuste` y rechazarse con `busqueda`. `fase`, `aumentado`, `decoder` y `w_lin_base` SHALL ser obligatorios salvo con `params.prueba = true`, caso en que SHALL rechazarse junto con `elegida`. Un valor inválido o un campo obligatorio ausente SHALL rechazarse antes de leer datos con un error que nombre `params.<campo>`. Importar `sinca.train.config` NO SHALL importar `torch`.

#### Scenario: Config válida
- **WHEN** la campaña trae `fase = "busqueda"`, `aumentado = true`, `decoder = "lineal"` y `w_lin_base = 0,85`
- **THEN** la validación devuelve `h` = 144, `m` = 24, `semillas` = 1, `paso_ventanas` = 3, `tolerancia` = 0,02, `ponderar` = true, `factores_w_lin` = [1, 5, 20], `params_r` = [`sigmoide`, `exp`], `semillas_busqueda` = [0], `l_lin` = `z2` y sin `redes_busqueda`

#### Scenario: Sin ponderación con 3 semillas
- **WHEN** la campaña trae `fase = "busqueda"`, `ponderar = false`, `factores_w_lin = [0.2, 1, 5]`, `params_r = ["sigmoide"]` y `semillas_busqueda = [0, 1, 2]`
- **THEN** la validación los acepta y los devuelve tal cual

#### Scenario: Pérdida centrada y redes
- **WHEN** la campaña trae `l_lin = "centrada"` y `redes_busqueda = {"ventanas": ["2023-07", "test"], "semillas": [0]}` con `semillas_busqueda = [0, 1, 2]`
- **THEN** la validación los acepta y los devuelve tal cual

#### Scenario: `l_lin` o `redes_busqueda` inválidos
- **WHEN** `l_lin` es `"rho2"`, o `redes_busqueda` trae `ventanas = []`, una semilla fuera de `semillas_busqueda`, o viene con `fase = "reajuste"`
- **THEN** el runner termina con error que menciona `params.l_lin` o `params.redes_busqueda` y no lee datos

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
La pérdida SHALL ser `L_rec + L_pred + w_lin·L_lin` con K = {1, 4, 8, 12, 16, 20, 24}. `L_pred` SHALL ser Σ w·e² / Σ w sobre las filas, K y series con valores finitos del lote, con `w = 1 + max(0, y − umbral)`, y real a `t+k` en µg/m³ y umbral 50 (MP2.5) y 150 (MP10); con `ponderar = false`, `L_pred` SHALL ser la media de `e²` (todos los `w` valen 1). Con `l_lin = "z2"` (por defecto), `L_lin` SHALL ser `num_lin / den_lin` sobre el `z` completo, con `num_lin` la media de ‖ẑ_{t+k} − z_{t+k}‖² y `den_lin` la media de ‖z_{t+k}‖², con gradiente en numerador, objetivo y denominador. Con `l_lin = "centrada"`, `L_lin` SHALL ser `num / (den + eps)` como en el requisito "Pérdida `L_lin` centrada" de `koopman-hp-lin`. El historial SHALL traer por época `rec`, `pred`, `lin`, `num_lin` y `den_lin` (y `eps_lin` con `centrada`); con `z2`, `lin` = `num_lin` / `den_lin`. Los valores de `w_lin` SHALL ser `w_lin_base` × cada factor de `factores_w_lin`.

#### Scenario: Peso de pico
- **GIVEN** un error idéntico en una hora de 150 µg/m³ de MP2.5 (w = 101) y en otra de 10 µg/m³ (w = 1)
- **WHEN** se calcula `L_pred` con `ponderar = true`
- **THEN** la hora de pico pesa 101 veces la otra y el divisor es la suma de pesos

#### Scenario: Sin ponderación
- **WHEN** se calcula `L_pred` con `ponderar = false` sobre las mismas entradas
- **THEN** el valor es la media de `e²` de las celdas válidas e igual a `koopman.perdida_pred` con todos los `w` en 1

#### Scenario: Denominador con gradiente
- **WHEN** se calcula `L_lin` con `z2` y se hace `backward`
- **THEN** el gradiente llega a `z_{t+k}` por el numerador y por el denominador

#### Scenario: Historial
- **WHEN** se entrena 60 épocas con `l_lin = "z2"`
- **THEN** el historial trae 60 valores de `rec`, `pred`, `lin`, `num_lin` y `den_lin`, y `lin` = `num_lin` / `den_lin` en cada uno

#### Scenario: Historial con pérdida centrada
- **WHEN** se entrena con `l_lin = "centrada"`
- **THEN** el historial trae además `eps_lin` y todos los valores son finitos

#### Scenario: Regresión con el default
- **WHEN** se entrena un caso sintético sin `l_lin` y con `l_lin = "z2"`
- **THEN** el historial es idéntico

### Requirement: Verificación de salidas
`verificar_salidas` SHALL devolver la lista de salidas obligatorias de la fase que faltan o están vacías (archivos de `zona/`, las 6 carpetas de serie con sus 3 predicciones y, en el reajuste, `redes/` con 120 archivos). Si se le pasa `redes_esperadas`, SHALL exigir ese número de `.pt` en `redes/` también en la búsqueda. SHALL correr al final de cada job y escribir `zona/verificacion.json`; en las campañas no aborta el job y en la prueba corta es parada.

#### Scenario: Falta un archivo
- **WHEN** `hp_error.parquet` no existe
- **THEN** la lista lo nombra y la prueba corta marca parada

#### Scenario: Archivo vacío
- **WHEN** `hp_curvas.json` existe sin curvas
- **THEN** la lista lo nombra

#### Scenario: Redes de la búsqueda
- **WHEN** la búsqueda corre con `redes_busqueda` y `redes/` trae menos `.pt` que `redes_esperadas`
- **THEN** la lista nombra `zona/redes/` con lo esperado y lo encontrado

#### Scenario: Búsqueda sin redes pedidas
- **WHEN** la búsqueda corre sin `redes_busqueda`
- **THEN** `redes/` no se exige y el resultado es el de antes
