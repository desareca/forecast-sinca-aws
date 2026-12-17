## MODIFIED Requirements

### Requirement: Params del modelo `koopman_hp`
El modelo `koopman_hp` SHALL correr solo con el run `zona` y aceptar `params.fase` (`busqueda` o `reajuste`), `params.aumentado` (bool), `params.decoder` (`mlp` o `lineal`), `params.w_lin_base` (positivo), `params.entradas` (solo `["meteo","calendario"]`), `params.h` (solo 144), `params.m` (solo 24), `params.semillas` (3 en reajuste; la búsqueda usa 1), `params.seed` (0), `params.paso_ventanas` (3), `params.tolerancia` (0,02), `params.ponderar` (bool, por defecto true), `params.factores_w_lin` (lista de números positivos, por defecto `[1, 5, 20]`), `params.params_r` (lista de `sigmoide` y/o `exp`, por defecto las dos), `params.semillas_busqueda` (lista de enteros ≥ 0, por defecto `[seed]`; solo con `fase = busqueda`), `params.l_lin` (`z2` o `centrada`, por defecto `z2`), `params.redes_busqueda` (`{ventanas, semillas}`: listas no vacías y sin repetidos, de nombres de ventana y de enteros ≥ 0 contenidos en `semillas_busqueda`; por defecto ausente; solo con `fase = busqueda`), `params.dinamica` (`modal` o `ridge_epoca`, por defecto `modal`), `params.capas` (2 enteros ≥ 1, por defecto `[512, 256]`), `params.d` (entero, por defecto 128), `params.dropout` (en [0, 1), por defecto 0), `params.weight_decay` (≥ 0, por defecto 0) y `params.cortes` (enteros crecientes ≥ 1, por defecto `[15, 30, 45, 60]`). `dinamica`, `capas`, `d`, `dropout`, `weight_decay` y `cortes` SHALL aceptarse solo con `fase = busqueda` y sin `prueba`; `dinamica = ridge_epoca` SHALL rechazarse con `aumentado = true`. `params.elegida` (`{w_lin_factor, param_r, corte}`, con `w_lin_factor` un número positivo, `param_r` ∈ {`sigmoide`, `exp`} y `corte` ∈ {15, 30, 45, 60}) SHALL ser obligatorio con `fase = reajuste` y rechazarse con `busqueda`. `fase`, `aumentado`, `decoder` y `w_lin_base` SHALL ser obligatorios salvo con `params.prueba = true`, caso en que SHALL rechazarse junto con `elegida`. Un valor inválido o un campo obligatorio ausente SHALL rechazarse antes de leer datos con un error que nombre `params.<campo>`. Importar `sinca.train.config` NO SHALL importar `torch`.

#### Scenario: Config válida
- **WHEN** la campaña trae `fase = "busqueda"`, `aumentado = true`, `decoder = "lineal"` y `w_lin_base = 0,85`
- **THEN** la validación devuelve `h` = 144, `m` = 24, `semillas` = 1, `paso_ventanas` = 3, `tolerancia` = 0,02, `ponderar` = true, `factores_w_lin` = [1, 5, 20], `params_r` = [`sigmoide`, `exp`], `semillas_busqueda` = [0], `l_lin` = `z2`, `dinamica` = `modal`, `capas` = [512, 256], `d` = 128, `dropout` = 0, `weight_decay` = 0, `cortes` = [15, 30, 45, 60] y sin `redes_busqueda`

#### Scenario: Sin ponderación con 3 semillas
- **WHEN** la campaña trae `fase = "busqueda"`, `ponderar = false`, `factores_w_lin = [0.2, 1, 5]`, `params_r = ["sigmoide"]` y `semillas_busqueda = [0, 1, 2]`
- **THEN** la validación los acepta y los devuelve tal cual

#### Scenario: Pérdida centrada y redes
- **WHEN** la campaña trae `l_lin = "centrada"` y `redes_busqueda = {"ventanas": ["2023-07", "test"], "semillas": [0]}` con `semillas_busqueda = [0, 1, 2]`
- **THEN** la validación los acepta y los devuelve tal cual

#### Scenario: Ridge por época y red regularizada
- **WHEN** la campaña trae `dinamica = "ridge_epoca"`, `capas = [128, 64]`, `d = 64`, `dropout = 0,1`, `weight_decay = 0,1` y `cortes = [5, 10, 15, 30]`
- **THEN** la validación los acepta y los devuelve tal cual

#### Scenario: Params nuevos inválidos
- **WHEN** `dinamica` es `"libre"`, `capas` tiene 3 valores, `dropout` es 1, `weight_decay` es -1, `cortes` es `[10, 5]`, o `dinamica = "ridge_epoca"` viene con `aumentado = true`
- **THEN** el runner termina con error que menciona `params.<campo>` y no lee datos

#### Scenario: Params nuevos fuera de la búsqueda
- **WHEN** la campaña trae `dropout = 0,1` con `fase = "reajuste"` o con `prueba = true`
- **THEN** el error menciona `params.dropout`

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
