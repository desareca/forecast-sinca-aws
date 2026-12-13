# koopman Specification

## Purpose
TBD - created by archiving change koopman. Update Purpose after archive.
## Requirements
### Requirement: Params del modelo `koopman`
El modelo `koopman` SHALL correr solo con el run `zona` y aceptar `params.encoder` (`mlp` o `gru`), `params.entradas` (`["meteo"]` o `["meteo","calendario"]`), `params.h` (solo 144), `params.m` (solo 24), `params.semillas` (3), `params.seed` (0), `params.paso_ventanas` (3), `params.tolerancia` (0,02), `params.dinamica` (`modal` por defecto o `libre`), `params.inicio` (`precalentado` por defecto o `neutro`), `params.epocas` (`E`), `params.epocas_pre` (`E0`) y `params.w_lin` (`{"64": x, "128": y}` con valores positivos). `encoder`, `epocas`, `epocas_pre` y `w_lin` SHALL ser obligatorios, salvo con `params.prueba = true`, caso en que `encoder` SHALL seguir siendo obligatorio, SHALL rechazarse `epocas`, `epocas_pre`, `w_lin`, `dinamica` e `inicio`, y `entradas` SHALL ser `["meteo","calendario"]`. `dinamica = "libre"` con `inicio = "neutro"` SHALL rechazarse. Un valor inválido o un campo obligatorio ausente SHALL rechazarse antes de leer datos, con un error que nombre `params.<campo>`. Importar `sinca.train.config` NO SHALL importar `torch`.

#### Scenario: Config válida
- **WHEN** la campaña trae `encoder = "gru"`, `entradas = ["meteo"]`, `epocas = 30`, `epocas_pre = 15` y `w_lin = {"64": 1.2, "128": 0.9}`
- **THEN** la validación devuelve `h` = 144, `m` = 24, `semillas` = 3, `paso_ventanas` = 3, `tolerancia` = 0,02, `dinamica` = `modal` e `inicio` = `precalentado`

#### Scenario: Encoder inválido
- **WHEN** la campaña trae `encoder = "conv1d"`
- **THEN** el runner termina con error que menciona `params.encoder` y no lee datos

#### Scenario: Falta `w_lin`
- **WHEN** la campaña no es de prueba y no trae `w_lin`
- **THEN** el runner termina con error que menciona `params.w_lin` y no lee datos

#### Scenario: Prueba con campos medidos
- **WHEN** la campaña trae `prueba = true` y `epocas = 60`
- **THEN** el runner termina con error que menciona `params.epocas` y no lee datos

### Requirement: Redes y estado
El estado de entrada SHALL ser el de `ae_dmd` (MP `6×144` con el instante `t` primero y meteo `5×24`, D42). El encoder MLP SHALL ser el de `ae_dmd`. El encoder GRU SHALL leer las 144 h del MP del estado (`6×144`) agrupadas en 24 bloques de 6 h, del más antiguo al más reciente (`24×36`, cada bloque = 6 series × 6 h, sin promediar), aplicar una capa lineal 36→32 a cada bloque (pesos compartidos) y una GRU de 1 capa de estado oculto 64 sobre los 24 pasos (se usa el último estado), procesar la meteo con un MLP sobre las 5×24 entradas y concatenar ambas ramas en una capa lineal hacia `d`. El decoder SHALL ser el MLP común de `ae_dmd` y SHALL reconstruir solo el bloque MP. La meteo NO SHALL entrar al decoder ni a la dinámica; el calendario SHALL entrar solo por `B`, con las columnas de `CALENDARIO_COLS`.

#### Scenario: Formas del GRU
- **WHEN** se arma el modelo con `encoder = "gru"`, `h` = 144, `m` = 24 y `d` = 64
- **THEN** el encoder pasa un lote de 984 entradas a 64 y el decoder lo lleva a 864 salidas

#### Scenario: Formas intermedias del GRU
- **WHEN** un lote de MP `6×144` entra al encoder GRU
- **THEN** se agrupa en `24×36`, la lineal compartida lo lleva a `24×32`, la GRU da un estado de 64 y el encoder completo da `d`

#### Scenario: Orden de bloques del GRU
- **WHEN** dos estados difieren solo en el MP de la hora `t` (el primer retardo)
- **THEN** la GRU procesa esa hora en el último bloque (`t−5…t`), al final de la secuencia de 24 pasos, no al comienzo

#### Scenario: Las horas 25 a 144 alteran el encode
- **WHEN** dos estados difieren solo en el MP de las horas 25 a 144 atrás
- **THEN** la salida del encoder GRU es distinta

### Requirement: Dinámica modal entrenable
Con `dinamica = "modal"`, `A` SHALL ser diagonal por bloques: bloques 2×2 `σ(p_i)·R(θ_i)` con `R(θ) = [cos θ, −sin θ; sin θ, cos θ]` y bloques 1×1 `σ(p_i)`, con `p` y `θ` entrenados por gradiente, de modo que todos los autovalores tengan módulo menor que 1. `B` SHALL existir solo con calendario y SHALL ser entrenable. Con `dinamica = "libre"`, `A` SHALL ser una matriz completa entrenable. El rollout SHALL ser `z_{k} = A z_{k-1} + B c_{k-1}`.

#### Scenario: Módulo menor que 1
- **WHEN** `p` y `θ` toman valores arbitrarios (incluidos `p` muy grandes)
- **THEN** el módulo máximo de los autovalores de `A` es menor que 1

#### Scenario: Gradiente a `p` y `θ`
- **WHEN** se calcula una pérdida que depende de `A z`
- **THEN** `p` y `θ` reciben gradiente distinto de cero

#### Scenario: Sin calendario no hay `B`
- **WHEN** `entradas = ["meteo"]`
- **THEN** la dinámica no tiene `B`

### Requirement: Pérdida con linealidad
La pérdida SHALL ser `L = L_rec + L_pred + w_lin·L_lin` con `K = {1, 4, 8, 12, 16, 20, 24}`. `L_rec` SHALL ser el MSE de la reconstrucción del bloque MP en `t`. `L_pred` SHALL ser el MSE por paso: la media sobre K del error entre el MP decodificado de `ẑ_{t+k}` y el MP real de `t+k` (z-score), en las filas con `t + 24` dentro del `train` y valores finitos. `L_lin` SHALL ser la media sobre K de `‖ẑ_{t+k} − enc(x_{t+k})‖²` dividida por la media de `‖enc(x_{t+k})‖²`, con gradiente en el numerador, el objetivo y el denominador. `ẑ_{t+k}` SHALL salir del rollout desde `enc(x_t)` con `c_t … c_{t+k-1}`.

#### Scenario: `L_pred` por paso
- **GIVEN** un lote con errores conocidos en cada k de K
- **WHEN** se calcula `L_pred`
- **THEN** es la media de los errores por paso y no el error del promedio de los pasos

#### Scenario: Denominador con gradiente
- **WHEN** se calcula `L_lin` y se hace `backward`
- **THEN** el gradiente llega a `enc(x_{t+k})` por el numerador y por el denominador

#### Scenario: Dinámica exacta
- **GIVEN** latentes que siguen exactamente `z_{t+1} = A z_t`
- **WHEN** se calcula `L_lin` con esa `A`
- **THEN** vale 0 (tolerancia 1e-9)

### Requirement: Precalentado
Antes del entrenamiento conjunto, el modelo SHALL entrenar un AE β0 durante `E0` épocas (solo `L_rec`), ajustar A (y B con calendario) por ridge 1e-4 sobre los latentes del `train`, y descomponer `A_r = P M P⁻¹` con `M` modal: en cada par complejo `r = |λ|` y `θ = arg λ`, en cada real `σ(p) = λ`. Un módulo ≥ 1 SHALL quedar en `r` = 0,999; un λ real ≤ 0 SHALL quedar en 1e-3, y se SHALL informar cuántos fueron y el mayor \|λ\| entre ellos. `P⁻¹` SHALL absorberse en la última capa del encoder y `P` en la primera del decoder, sin cambiar la función de la red, y `B = P⁻¹ B_ridge`. Con `inicio = "neutro"`, el modelo SHALL usar la red del AE β0 sin P, bloques todos 2×2 con `θ` parejo en (0, π) y `r` = 0,9, y `B` en 0 con calendario. `w_lin` SHALL ser `L_rec⁰ / L_lin⁰` medido sobre la red precalentada con la A del ridge.

#### Scenario: Descomposición
- **GIVEN** una A con autovalores complejos y reales conocidos
- **WHEN** se arma `P` y `M`
- **THEN** `A P = P M` (tolerancia 1e-8) y `M` tiene la forma `r R(θ)` por par

#### Scenario: Absorción sin cambio de función
- **WHEN** se absorbe `P` en una red
- **THEN** `decode(encode(x))` y los pasos del rollout con `M` coinciden con los previos con `A_r` (tolerancia 1e-4)

#### Scenario: Módulo ≥ 1
- **WHEN** un par complejo tiene \|λ\| = 1,02
- **THEN** su `r` inicial es 0,999 y su `θ` es el de λ

#### Scenario: Real negativo
- **WHEN** A tiene un autovalor real −0,2
- **THEN** va a un bloque 1×1 con λ = 1e-3 y se informa 1 recorte con \|λ\| máximo 0,2

### Requirement: Entrenamiento fijo y búsqueda
El entrenamiento SHALL usar `E` épocas fijas, Adam con lr 1e-3, batch 256, sin early stopping, scheduler ni weight decay, y SHALL registrar la curva de `rmse_pond` del mes de valid cada 5 épocas solo como diagnóstico. La búsqueda SHALL probar d {64, 128} en las 12 ventanas de `ventanas_busqueda(3)` con 3 semillas, puntuar con el `rmse_pond` medio de las 6 series en las filas comunes de las 2 configs y elegir la de mayor F1 del `ICAP_zona` entre las configs a ≤ 2 % del mejor `rmse_pond`. El reajuste SHALL cubrir las 36 ventanas valid y el test con 3 semillas, reutilizando los resultados de las 12 ventanas de la búsqueda con la d elegida; el test SHALL entrenar con todo su train durante `E` épocas. `control_test` SHALL comparar la mejor por puntaje con la elegida.

#### Scenario: Épocas fijas
- **WHEN** `epocas` = 30
- **THEN** el historial trae 30 valores de `L_rec`, `L_pred` y `L_lin` y la curva de valid trae los puntos de las épocas 5, 10, …, 30

#### Scenario: Determinismo
- **WHEN** se entrena dos veces con la misma semilla y los mismos datos
- **THEN** los historiales y las predicciones coinciden (tolerancia 1e-6)

#### Scenario: Reutilización
- **WHEN** la d elegida ya se entrenó en las 12 ventanas de la búsqueda
- **THEN** el reajuste no las entrena de nuevo: hacen falta 75 entrenamientos nuevos con 3 semillas

#### Scenario: Selección dentro del 2 %
- **GIVEN** dos configs con `rmse_pond` 20,0 y 20,4
- **WHEN** la segunda tiene mayor F1
- **THEN** la elegida es la segunda; con 20,5 sería la primera

### Requirement: Salidas y variantes
La salida principal SHALL ser la predicción con la A aprendida. El run SHALL escribir además, por serie, `predictions_ridge.parquet` y `metrics_ridge.json` (latente final con A y B por ridge 1e-4) y `predictions_pre.parquet` y `metrics_pre.json` (precalentado: AE β0 con A y B por ridge, sin entrenamiento conjunto). En `zona/` SHALL escribir `configs.json` (2 configs y `control_test`), `params.json` con una sección `koopman` (encoder, entradas, d, `E`, `E0`, `w_lin`, K, dinámica, inicio), `koopman_curvas.json`, `koopman_linealidad.parquet`, `koopman_error.parquet` y `koopman_modos.parquet`. NO SHALL escribir `modos.parquet`, `operadores.npz` ni `reconstruccion.parquet`. Las salidas de `bc` de otros modelos NO SHALL cambiar.

#### Scenario: Archivos de la campaña
- **WHEN** termina el run `zona` sintético
- **THEN** cada una de las 6 carpetas trae `predictions.parquet`, `predictions_ridge.parquet`, `predictions_pre.parquet` y sus `metrics_*.json`, y `zona/` trae los archivos `koopman_*` y no trae `modos.parquet`

#### Scenario: Regresión de `bc`
- **WHEN** corre un modelo con salida alterna `bc` (`log-target`)
- **THEN** escribe `predictions_bc.parquet` y `metrics_bc.json` como antes

### Requirement: Diagnósticos de linealidad, error y modos
`koopman_linealidad.parquet` SHALL traer, por ventana, semilla, tramo (valid o test), zona (GEC o fuera), variante (aprendida o ridge) y k = 1…24, la suma de `‖ẑ_{t+k} − enc(x_{t+k})‖²`, la suma de `‖z_t − enc(x_{t+k})‖²` y `n`, de modo que `ρ(k) = sqrt(Σ num / Σ den)` pueda agregarse. `koopman_error.parquet` SHALL traer, con la misma clave y la serie, la SSE en µg/m³ del error de red (`dec(enc(x_{t+k}))` frente al real) y del de dinámica (`dec(ẑ_{t+k})` frente a `dec(enc(x_{t+k}))`). `koopman_modos.parquet` SHALL traer `r` y `θ` al inicio y al final por ventana y semilla. La zona SHALL asignarse por la hora local de la fila `t`.

#### Scenario: ρ(k) con dinámica exacta
- **GIVEN** un modelo cuyos latentes siguen exactamente `A`
- **WHEN** se calcula la linealidad
- **THEN** `ρ(k)` = 0 para todo k

#### Scenario: Zona por hora local
- **WHEN** una fila `t` cae el 15 de septiembre y otra el 16
- **THEN** la primera va a GEC y la segunda a fuera

### Requirement: Prueba corta
Con `params.prueba = true`, el modelo SHALL correr, con el encoder de la campaña (una campaña de prueba por encoder), con d = 128, 1 semilla y 60 épocas, en las ventanas 2023-07, 2024-01, 2024-10 y 2025-04: modal + precalentado (4 ventanas), libre + precalentado (2023-07 y 2024-01), modal + neutro sin calendario (2023-07 y 2024-01) y modal + precalentado + calendario (2023-07). SHALL medir `E0` con la curva de `L_rec` de valid del AE β0 y `E` con la de `rmse_pond` de valid del caso modal + precalentado, ambas sobre la media de las 4 ventanas, con la regla: primer múltiplo de 5 ≥ 10 donde la curva mejora menos de 1 % frente a 10 épocas antes (en la prueba la curva incluye la época 0, antes de entrenar). SHALL medir `w_lin` (mediana de las 4 ventanas) con d = 64 y d = 128, y escribir `zona/prueba.json` tras cada caso con curvas, tiempos, `lambda_max`, `cond(P)`, reales negativos recortados, `r` y `θ` al inicio y al final y los chequeos de parada.

#### Scenario: Regla de épocas
- **GIVEN** una curva con valores 100, 90, 85, 83,5, 83, 82,5 y 82,4 en las épocas 0, 5, 10, 15, 20, 25 y 30
- **WHEN** se aplica la regla (mejoras frente a 10 épocas antes: 15 %, 7,2 %, 2,4 %, 1,2 % y 0,7 % en las épocas 10, 15, 20, 25 y 30)
- **THEN** el resultado es 30

#### Scenario: Curva que no se aplana
- **WHEN** la curva baja más de 1 % entre las épocas 50 y 60
- **THEN** la regla devuelve `null` y el chequeo de la curva marca parada

#### Scenario: Chequeos
- **WHEN** el caso libre trae \|λ\| máximo 1,08
- **THEN** el chequeo de libre marca parada; con 1,03 no

#### Scenario: Modal contra libre
- **GIVEN** dos ventanas de libre, una con \|λ\| 1,3 y otra finita con `rmse_pond` 10,0 en la época `E`
- **WHEN** el modal tiene 10,6 en esa ventana
- **THEN** solo cuenta la segunda y el chequeo marca parada (6 % > 5 %); con 10,4 no

#### Scenario: Neutro por encoder
- **GIVEN** que en el MLP el neutro da 10,05 y el precalentado 10,00, y en el GRU 10,30 y 10,00
- **WHEN** se evalúa `usar_neutro`
- **THEN** el MLP usa `inicio = "neutro"` en sus dos campañas, el GRU `precalentado`, y ninguno marca parada

#### Scenario: Cota
- **GIVEN** tiempos medidos de un encoder y `E0`, `E`
- **WHEN** se calcula la cota
- **THEN** es `150·(t_pre + t_ent) + 111·t_post` en horas

### Requirement: Campañas y Modelos
Las campañas Koopman SHALL ser 4: `koop-mlp`, `koop-mlp-cal`, `koop-gru` y `koop-gru-cal` (D18), con `ml.m5.2xlarge` on-demand y `max_runtime_s` = cota × 3 a múltiplo de 600 (mínimo 3600). Las campañas `koop-prueba-mlp` y `koop-prueba-gru` (`max_runtime_s` 21600 cada una) SHALL lanzarse juntas con `lote`, concurrencia 2. El dashboard SHALL listar la campaña Koopman en Modelos con un descriptivo que nombre el modelo, el encoder y las entradas, y SHALL dejarla fuera de las secciones DMD, Diagnóstico y AE con su motivo.

#### Scenario: Descriptivo
- **WHEN** la campaña es `koopman`, `encoder = "gru"` y `entradas = ["meteo","calendario"]`
- **THEN** el descriptivo es `Koopman · GRU · meteo + calendario`

#### Scenario: Cobertura
- **WHEN** se reparte una campaña Koopman entre las secciones
- **THEN** entra en Modelos y queda excluida de DMD, Diagnóstico y AE, cada una con su motivo

#### Scenario: Los JSON validan
- **WHEN** se validan los 6 JSON de `campaigns/koop-*.json` con `campaign.py`
- **THEN** pasan (nombres con la fecha ≤ 40 caracteres y `params` válidos)

