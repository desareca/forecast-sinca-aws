# relanzamiento Specification

## Purpose
TBD - created by archiving change relanzamiento. Update Purpose after archive.
## Requirements
### Requirement: Bloques apartados sin calibrar
Con `params.calibracion = {modo: "apartar"}` el sistema SHALL apartar del entrenamiento los bloques de D65 (2 semanas por cada 14 del train de cada ventana), sin ajustar `a` ni `b` y sin calibrar ninguna salida. Los pares cuyo `[t−h+1, t+24]` toque un bloque SHALL quedar fuera del ajuste, precalentado incluido. El modo SHALL aceptarse solo con `ae_dmd` `busqueda = "fija"` y `koopman_hp` `fase = "fija"`, y SHALL rechazar `alpha` y `control`. Por ventana SHALL guardarse en `zona/bloques.json` las fechas de cada bloque, los pares de train perdidos y su %, y las filas y los días con episodio por serie dentro de los bloques.

#### Scenario: Sin fuga y sin calibrar
- **WHEN** se arma el ajuste de una ventana sintética con `apartar`
- **THEN** ningún par de entrenamiento cruza un bloque y la salida principal es igual a la predicción cruda de la red

#### Scenario: Registro de bloques
- **WHEN** se escribe `bloques.json` de una ventana sintética con episodios conocidos
- **THEN** trae las fechas de los bloques, el % de pares perdidos y los días con episodio por serie, iguales a lo calculado a mano

#### Scenario: Mismas fechas en AE y Koopman
- **WHEN** se comparan los `bloques.json` de una campaña AE y una Koopman con `h` = 144
- **THEN** las fechas de los bloques coinciden en las 37 ventanas

#### Scenario: Modo rechazado
- **WHEN** `dmd_entradas`, `log1p` o un flujo distinto de `fija` piden `apartar`, o `apartar` trae `alpha` o `control`
- **THEN** `config` falla antes de leer datos

### Requirement: Flujo fijo sin búsqueda
`ae_dmd` con `busqueda = "fija"` y `koopman_hp` con `fase = "fija"` SHALL entrenar las 36 ventanas valid y el test, con 3 semillas, épocas fijas, sin early stopping, sin búsqueda y sin elección. El modelo SHALL ser el de la última época; los cortes intermedios (`cortes`) SHALL ser informativos y llevar todas las salidas por corte. Sin `fija` ni `apartar`, AE y Koopman SHALL dar lo mismo que antes.

#### Scenario: Ventanas y cortes
- **WHEN** corre un flujo `fija` sintético con cortes [2] y 4 épocas
- **THEN** hay salidas de las 37 ventanas, de las 3 semillas y de los cortes 2 y 4, y no se corre ninguna búsqueda

#### Scenario: Regresión
- **WHEN** se corren AE y Koopman sin `fija` ni `apartar`
- **THEN** red, historial, predicciones y archivos son iguales a los de antes

### Requirement: Predicciones sin calibrar por corte
Ambos modelos SHALL guardar `hp_predicciones.parquet` con las predicciones sin calibrar de `valid`, `test` y `bloques`, por semilla y del ensamble (`semilla` = −1), en cada corte guardado. En `fija` sin `calibracion` de otro modo no SHALL existir columna ni variante calibrada.

#### Scenario: Semillas y ensamble
- **WHEN** se lee `hp_predicciones` de una campaña sintética con 3 semillas y 2 cortes
- **THEN** cada (ventana, tramo, corte) trae 3 filas por hora de semilla y 1 de ensamble, y el ensamble es la media de las 3

### Requirement: Salidas de AE
`ae_dmd` `fija` SHALL escribir `operadores.npz` (A, y B con calendario, por ventana y semilla), las redes del corte final de las 37 ventanas y 3 semillas (encoder y decoder), `hp_linealidad.parquet`, `hp_corte.parquet`, `hp_reconstruccion.parquet`, `hp_curvas.json` con el historial de todas las ventanas y `bloques.json`, con los formatos del diseño. `rmse_train` de `hp_corte` SHALL excluir las filas de los bloques.

#### Scenario: Red guardada
- **WHEN** se carga una red del corte final y se predice su ventana
- **THEN** la predicción coincide (1e-5) con la del ensamble de esa semilla en `hp_predicciones`

#### Scenario: Brecha sin bloques
- **WHEN** se calcula `hp_corte` de una ventana sintética
- **THEN** `n_train` cuenta solo filas fuera de los bloques

### Requirement: Salidas de Koopman HP
`koopman_hp` `fija` SHALL escribir `hp_corte` (modal y ridge), `hp_reconstruccion`, `hp_modos` y `hp_linealidad` por corte, `hp_curvas.json` con cada pérdida (`rec`, `pred`, `lin`, `num_lin`, `den_lin`) por época, una época 0 y `curva_pre`, y las redes del corte final con `V_r` de las 37 ventanas, 3 semillas y 2 combos. `w_lin` ×1 y ×5 SHALL compartir el precalentado y quedar ambos como modelos sin elección: ×1 en `predictions.parquet` y ×5 (aprendida, ensamble, corte final) en `predictions_x5.parquet` por serie, como salida alterna `@x5` registrada en `compare.ALTERNAS`. La época 0 SHALL medirse en el mismo modo que `w_lin_base` (sin dropout). `ridge_epoca` SHALL aceptar `aumentado`.

#### Scenario: Época 0
- **WHEN** corre un ajuste `fija` sintético
- **THEN** `historial` trae una época 0 con las 5 pérdidas finitas, antes de la época 1, y sin pasos del optimizador (los pesos no cambian)

#### Scenario: Época 0 reproduce `w_lin_base`
- **WHEN** se compara la época 0 de una ventana y semilla con la medición de `w_lin_base` sobre el mismo precalentado
- **THEN** `rec` / `lin` de la época 0 es igual al valor medido, y la mediana de ese cociente en 2023-07, 2024-01, 2024-10 y 2025-04 (semilla 0) es el `valor` de `w_lin_base.json`

#### Scenario: Salida alterna `@x5`
- **WHEN** se carga `<campaña>@x5` de una campaña Koopman `fija` sintética con `factores_w_lin` [1, 5]
- **THEN** `compare.load_campaign` la lee, trae las predicciones del combo ×5 y sus métricas se calculan al vuelo; `predictions.parquet` sigue siendo ×1

#### Scenario: Aumentado con ridge
- **WHEN** corre `ridge_epoca` con `aumentado` y `d` = 128
- **THEN** `z[:, :64]` es igual a `V_rᵀx` en cada corte, `A` tiene |λ| < 1 y la red guardada reproduce el corte (1e-5)

#### Scenario: Compartir precalentado
- **WHEN** corren `w_lin` ×1 y ×5 en una ventana y semilla
- **THEN** parten del mismo precalentado (mismos pesos iniciales)

### Requirement: `w_lin_base` medido por el job
Sin `params.w_lin_base`, el job SHALL medir `L_rec⁰/L_lin⁰` con el precalentado (pares sin bloques) de 2023-07, 2024-01, 2024-10 y 2025-04, usar la mediana como un solo valor en todas las ventanas, semillas y combos, y guardar el valor con los de cada ventana en `zona/w_lin_base.json`.

#### Scenario: Mediana y archivo
- **WHEN** se miden 4 valores conocidos en un caso sintético
- **THEN** `valor` es su mediana, `por_ventana` trae los 4 y el `w_lin` de cada combo es `valor` × su factor

### Requirement: Verificación de salidas
Ambos modelos SHALL escribir `zona/verificacion.json` con las listas `faltan` y `vacios`, que SHALL quedar vacías cuando están todas las salidas de `fija` (111 redes en AE y 222 en Koopman).

#### Scenario: Salida faltante
- **WHEN** falta `hp_reconstruccion.parquet`, una red o `predictions_x5.parquet` de una serie (Koopman)
- **THEN** `faltan` lo nombra

#### Scenario: Salida vacía
- **WHEN** un parquet obligatorio no tiene filas
- **THEN** `vacios` lo nombra

