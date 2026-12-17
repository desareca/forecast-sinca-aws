# koopman-hp

## Purpose

Modelo Koopman HP para la serie `zona`: red con aumentado o sin él, dinámica `P·M·P⁻¹` y parametrización de r, búsqueda de hiperparámetros y reajuste del modelo final, con sus salidas, diagnósticos, verificación y campañas.
## Requirements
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

### Requirement: Red y estado aumentado
El encoder SHALL ser el MLP de `ae_dmd` (984 → 512 → 256 → d con ReLU). El decoder SHALL ser el MLP de `ae_dmd` o una capa lineal sin bias de `d` a 864. Sin aumentado, `z = enc(x)` con d = 128. Con aumentado, `z = [V_rᵀx ; enc(x)]` con V_r (984 × 64) las 64 primeras direcciones de la SVD de X1 del train de la ventana y `enc(x)` de 64; V_r SHALL ser un buffer sin parámetros: ningún paso de entrenamiento SHALL cambiar `z[:, :64]` para un mismo `x`. El calendario SHALL entrar solo por `B`; la meteo, solo por el encoder.

#### Scenario: Formas
- **WHEN** se arma la red con aumentado y decoder lineal
- **THEN** `encode` pasa 984 entradas a 128, el decoder tiene 128 × 864 pesos y ningún bias

#### Scenario: Parte fija
- **WHEN** se entrena con aumentado y luego se codifica el mismo `x`
- **THEN** `z[:, :64]` es `V_rᵀx` (tolerancia 1e-6) y V_r no figura entre los parámetros

#### Scenario: Sin aumentado
- **WHEN** `aumentado = false`
- **THEN** la red no tiene V_r y `z` tiene 128 coordenadas de `enc(x)`

### Requirement: Dinámica `P·M·P⁻¹` y parametrización de r
La dinámica SHALL ser `z_k = A z_{k-1} + B c_{k-1}` con `A = P M P⁻¹`. `M` SHALL ser modal entrenable (bloques 2×2 `r R(θ)` y 1×1 `r`). P y M SHALL salir del precalentado (`A = A_ridge` al inicio salvo los modos recortados) y `B` partir en `B_ridge`. Con aumentado P SHALL ser entrenable, con P⁻¹ calculada en cada paso; sin aumentado SHALL ser fija. La parametrización de r SHALL ser `σ(p)` (`sigmoide`) o `1 − e^s` con `s ≤ ln 0,999` (`exp`), de modo que r ∈ [1e-3, 1). \|λ(A)\| = \|λ(M)\| SHALL ser menor que 1. `cond(P)` SHALL poder calcularse en cualquier momento.

#### Scenario: A inicial
- **GIVEN** una A de ridge con autovalores conocidos y módulo menor que 1
- **WHEN** se inicia la dinámica
- **THEN** `A` coincide con la de ridge (tolerancia 1e-8)

#### Scenario: Módulo menor que 1
- **WHEN** `p` o `s` toman valores arbitrarios (incluidos ±30) en ambas parametrizaciones
- **THEN** el módulo máximo de los autovalores de `A` es menor que 1

#### Scenario: Cota de s
- **WHEN** `param_r = "exp"` y `s` = +5
- **THEN** r = 1e-3 y el cálculo no produce valores negativos

#### Scenario: Precisión de P
- **WHEN** se arma la dinámica
- **THEN** `P` y `P⁻¹` son float64 y `A` solo se pasa a float32 en el rollout

#### Scenario: Invariantes tras entrenar
- **WHEN** termina un entrenamiento con cortes, con y sin aumentado y con las dos parametrizaciones de r
- **THEN** en cada corte \|λ(A)\| < 1 y `cond(P)` es finito, y con aumentado `z[:, :64]` es `V_rᵀx` (tolerancia 1e-6)

#### Scenario: P entrenable solo con aumentado
- **WHEN** se calcula una pérdida que depende de `A z`
- **THEN** con aumentado P recibe gradiente distinto de cero; sin aumentado P no es parámetro y no cambia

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

### Requirement: Entrenamiento con cortes
El entrenamiento SHALL ser una sola corrida de 60 épocas (Adam 1e-3, lote 256, sin scheduler ni early stopping) con cortes en las épocas 15, 30, 45 y 60. En cada corte SHALL copiarse la red y la dinámica, predecirse el tramo de la ventana (valid, o test) con las variantes aprendida, `@ridge` y `@pre`, y registrarse ρ(k), el error de red y de dinámica, los modos (r, θ) y `cond(P)`. El estado de un corte SHALL ser idéntico al de una corrida de esa cantidad de épocas con la misma semilla. El precalentado (AE β0 de 30 épocas y ridge 1e-4) SHALL calcularse una vez por (ventana, semilla) y compartirse entre los combos.

#### Scenario: Corte igual a corrida corta
- **WHEN** se compara la red del corte 15 de una corrida de 60 épocas con una corrida de 15 épocas y la misma semilla
- **THEN** los pesos coinciden (tolerancia 1e-6)

#### Scenario: Precalentado compartido
- **WHEN** se corren los 6 combos de una campaña en una ventana con una semilla
- **THEN** el AE β0 se entrena una vez y `@pre` es el mismo en los 6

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

### Requirement: Reajuste
Con `fase = "reajuste"`, la campaña SHALL entrenar la combinación de `params.elegida` en las 36 ventanas valid y en la de test con 3 semillas, hasta `elegida.corte` épocas (el test, 60 épocas con los 4 cortes y la predicción principal en `elegida.corte`). El ensamble SHALL ser la media de las 3 semillas. NO SHALL reutilizar resultados de la búsqueda. La semilla 0 SHALL reproducir la de la búsqueda (informativo, tolerancia 1e-4).

#### Scenario: Conteo
- **WHEN** corre el reajuste con la elegida
- **THEN** hay 111 entrenamientos (37 ventanas × 3 semillas) y los de valid paran en `E` épocas

#### Scenario: Test con todos los cortes
- **WHEN** termina el test
- **THEN** quedan sus predicciones en los 4 cortes y la principal es la del corte elegido

### Requirement: Salidas y diagnósticos
Cada campaña SHALL escribir las 6 carpetas de serie con `predictions.parquet`, `predictions_ridge.parquet`, `predictions_pre.parquet` y sus `metrics_*.json` (la búsqueda con la elegida en sus 12 ventanas y el test; el reajuste con las 37). En `zona/` SHALL escribir `hp_curvas.json`, `hp_linealidad.parquet`, `hp_error.parquet`, `hp_modos.parquet`, `hp_predicciones.parquet`, `configs.json`, `params.json` (con `koopman_hp` y `tiempos`) y `verificacion.json`. `hp_linealidad.parquet` SHALL traer por ventana, tramo, semilla, combo, corte, zona (GEC o fuera, por la hora local de la fila `t`), variante (aprendida o ridge) y k = 1…24: `num_lin`, `den_lin`, `quieto` (Σ‖z_t − z_{t+k}‖²) y `n`. `hp_error.parquet` SHALL traer la misma clave y la serie, con la SSE en µg/m³ del error de red y del de dinámica. `hp_modos.parquet` SHALL traer r y θ por bloque al inicio y en cada corte, y `cond_P`, también para el test. `hp_predicciones.parquet` SHALL traer las predicciones por hora: en la búsqueda, los 6 combos × 4 cortes × 13 ventanas con aprendida y ridge (y `@pre` una vez); en el reajuste, el test en los 4 cortes. `hp_curvas.json` SHALL traer las pérdidas por época por (ventana, semilla, combo) y la curva de `L_rec` del precalentado.

#### Scenario: Archivos de la búsqueda
- **WHEN** termina la búsqueda sintética
- **THEN** `zona/` trae los archivos `hp_*`, `configs.json` con 24 filas y su elegida, y `verificacion.json` sin faltantes

#### Scenario: ρ y movimiento
- **WHEN** se agrega `hp_linealidad` por combo y corte
- **THEN** ρ² = Σ`num_lin` / Σ`quieto` y el movimiento relativo del latente = Σ`quieto` / Σ`den_lin`

#### Scenario: cond(P) en el test
- **WHEN** se lee `hp_modos.parquet`
- **THEN** la ventana de test trae `cond_P` finito al inicio y en cada corte

#### Scenario: Zona por hora local
- **WHEN** una fila `t` cae el 15 de septiembre y otra el 16
- **THEN** la primera va a GEC y la segunda a fuera

### Requirement: Redes guardadas
El reajuste SHALL guardar en `zona/redes/<ventana>_s<semilla>_c<corte>.pt` la red, la dinámica (P, M y `B`) y, con aumentado, V_r: las 37 ventanas × 3 semillas en el corte elegido y las 3 semillas del test en los otros 3 cortes (120 archivos). En el mismo equipo, una red cargada SHALL reproducir la predicción de su corte (tolerancia 1e-5; se verifica en tests sintéticos). Al cargar en local redes entrenadas en EC2, la media de las 3 semillas SHALL reproducir la predicción de cada corte con diferencia máxima ≤ 1e-2 µg/m³ en todos los cortes; además, el `rmse_pond` de test recalculado con las redes cargadas SHALL coincidir con el importado a 1e-3.

#### Scenario: Reproducción
- **WHEN** se carga la red de la ventana de test, semilla 0, corte 30, y se predice el test en el mismo equipo
- **THEN** coincide con la predicción de ese corte (tolerancia 1e-5)
- **WHEN** se cargan en local las 3 redes de la ventana de test, entrenadas en EC2, en cada uno de los 4 cortes, y se promedia su predicción
- **THEN** coincide con la predicción de ese corte guardada en `hp_predicciones.parquet` con diferencia máxima ≤ 1e-2 µg/m³
- **WHEN** se recalcula el `rmse_pond` de test con las redes cargadas del corte elegido
- **THEN** coincide con el importado en `metricas.parquet` a 1e-3

#### Scenario: Conteo de archivos
- **WHEN** termina el reajuste con `E` = 45
- **THEN** `redes/` trae 111 archivos de corte 45 y 9 de test en los cortes 15, 30 y 60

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

### Requirement: Prueba corta
Con `params.prueba = true`, el modelo SHALL correr los 4 (aumentado, decoder): (1) `w_lin_base` = mediana de `L_rec⁰ / L_lin⁰` en las ventanas 2023-07, 2024-01, 2024-10 y 2025-04, con la curva de `L_rec` del precalentado; (2) las dos fases en versión reducida (búsqueda en 2023-07 y test con 2 combos —w ×1 con `sigmoide` y w ×20 con `exp`— y 1 semilla; reajuste de la elegida con 2 semillas), con 60 épocas y los 4 cortes. SHALL medir s/época (precalentado, entrenamiento, corte, SVD de V_r), calcular la cota por fase y reescribir `zona/prueba.json` tras cada caso con los chequeos: salidas faltantes o vacías, inf/NaN, \|λ\| ≥ 1, `cond(P)` no finito o > 1e8, red que no reproduce su corte (1e-5), `z[:, :64] ≠ V_rᵀx` con aumentado, y cota de una fase > 10 h.

#### Scenario: Cota
- **GIVEN** tiempos medidos de un caso
- **WHEN** se calcula la cota con E = 60
- **THEN** la búsqueda es `13·t_pre + 78·(60·t_ent + 4·t_corte) + 13·t_V` y el reajuste `111·(t_pre + 60·t_ent + t_corte) + 9·t_corte + 37·t_V`, en horas

#### Scenario: Parada por cond(P)
- **WHEN** `cond(P)` es 2e8
- **THEN** el chequeo marca parada; con 5e7 no

#### Scenario: Parada por cota
- **WHEN** la cota de una fase da 10,2 h
- **THEN** el chequeo marca parada; con 9,9 h no

### Requirement: Campañas y Modelos
Las campañas SHALL ser: la prueba `khp-prueba` (`max_runtime_s` 10800), 4 de búsqueda (`khp-mlp`, `khp-mlp-aug`, `khp-lin`, `khp-lin-aug`) y 4 de reajuste (`khp-mlp-aj`, `khp-mlp-aug-aj`, `khp-lin-aj`, `khp-lin-aug-aj`), con `ml.m5.2xlarge` on-demand y `max_runtime_s` = cota × 3 a múltiplo de 600 (mínimo 3600). El dashboard SHALL listar las de reajuste en Modelos con un descriptivo que nombre el modelo, el decoder y el estado, y SHALL dejarlas fuera de DMD, Diagnóstico y AE con su motivo; las de búsqueda SHALL quedar fuera de Modelos con motivo (no son el modelo final).

#### Scenario: Descriptivo
- **WHEN** la campaña es `koopman_hp`, `decoder = "lineal"` y `aumentado = true`
- **THEN** el descriptivo es `Koopman HP · lineal · aumentado`

#### Scenario: Búsqueda fuera de Modelos
- **WHEN** la campaña tiene `fase = "busqueda"`
- **THEN** no aparece en el selector de Modelos y su motivo dice que es una búsqueda

#### Scenario: Los JSON validan
- **WHEN** se validan los 9 JSON de `campaigns/khp-*.json` con `campaign.py`
- **THEN** pasan (nombres con la fecha ≤ 40 caracteres y `params` válidos)

