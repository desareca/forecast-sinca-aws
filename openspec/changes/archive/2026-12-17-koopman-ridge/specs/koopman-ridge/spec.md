# koopman-ridge

## Purpose

Dinámica por ridge en cada época, red regularizada, RMSE de train y valid por corte, 4 campañas de búsqueda y regla de lectura (D64).

## ADDED Requirements

### Requirement: Dinámica por ridge en cada época
Con `dinamica = "ridge_epoca"`, al inicio de cada época `A` y `B` SHALL calcularse con `aedmd.ridge_latente` (ridge 1e-4) sobre todos los pares del train, con el encoder en modo evaluación y sin gradiente. `A` y `B` SHALL quedar fijas durante la época y sin gradiente; el optimizador SHALL ver solo la red. La pérdida SHALL ser la de `koopman_hp` con `l_lin` configurada; el gradiente SHALL llegar a encoder y decoder. En cada corte, `A` y `B` SHALL recalcularse con la red de ese corte y SHALL ser las que predicen (`aprendida`); `@ridge` SHALL seguir siendo el ridge 1e-4 sin recortar y `@pre` no cambia. Con `dinamica = "modal"` el comportamiento SHALL ser el de antes, con el mismo historial y la misma búsqueda.

#### Scenario: A y B fijas en la época
- **WHEN** se entrena una época con `ridge_epoca`
- **THEN** `A` y `B` son idénticas en todos los lotes de la época, la dinámica no aporta parámetros al optimizador y ningún parámetro de la dinámica recibe gradiente

#### Scenario: Ridge recuperado
- **GIVEN** pares latentes sin ruido generados con una `A` y una `B` conocidas, estables
- **WHEN** `DinamicaRidge.actualizar` los procesa
- **THEN** `A` y `B` coinciden con las conocidas (1e-6) y `recortes` = 0

#### Scenario: A del corte
- **WHEN** termina el corte 5
- **THEN** la `A` y la `B` de la copia son el ridge de la red de ese corte (1e-9) y no las del inicio de la época

#### Scenario: Regresión con `modal`
- **WHEN** se entrena un caso sintético sin `dinamica` y con `dinamica = "modal"`
- **THEN** el historial y las predicciones son idénticos

### Requirement: Estabilidad de A
`estabilizar(A)` SHALL dejar `A` sin tocar si todos los autovalores tienen módulo < 1. Si no, SHALL llevar a 0,999 el módulo de cada autovalor con módulo ≥ 1, con el mismo ángulo, y devolver la parte real de `V Λ' V⁻¹`. SHALL informar `recortes` (autovalores recortados, cada uno del par), `rho_ridge` (máximo módulo antes de recortar) y `cond_V`. El historial SHALL traer `recortes` y `rho_ridge` por época.

#### Scenario: Autovalor fuera del disco
- **WHEN** `A` tiene un autovalor real 1,05 y el resto con módulo < 0,9
- **THEN** `recortes` = 1, `rho_ridge` = 1,05 y el autovalor máximo de la `A` devuelta es 0,999

#### Scenario: Par complejo
- **WHEN** `A` tiene un par `1,02·e^{±iθ}`
- **THEN** `recortes` = 2, la `A` devuelta es real y el par queda en `0,999·e^{±iθ}`

#### Scenario: Sin recorte
- **WHEN** todos los autovalores tienen módulo < 1
- **THEN** la `A` devuelta es idéntica y `recortes` = 0

### Requirement: Red regularizada
`koopman_hp` SHALL armar el encoder `dim → c1 → c2 → d` y el decoder MLP `d → c2 → c1 → 6h` con `capas = [c1, c2]` y `d`. Con `dropout > 0` SHALL insertar `Dropout` solo después de cada ReLU, nunca sobre `z` ni sobre la salida del decoder; con `dropout = 0` NO SHALL insertar nada y los nombres del `state_dict` SHALL ser los de antes. Con `weight_decay > 0` SHALL usar AdamW (lr 1e-3) con el decay solo sobre los parámetros de la red, en el precalentado y en el entrenamiento; con 0 SHALL usar Adam. La red SHALL estar en modo `train` al entrenar y en `eval` al calcular el ridge, evaluar los cortes y guardar. La llave del cache del precalentado SHALL incluir `capas`, `dropout` y `weight_decay`. `serializar_red` SHALL guardar `capas`, `dropout` y la dinámica (`A` y `B` con `ridge_epoca`), y `cargar_red` SHALL reconstruirlas.

#### Scenario: Defaults iguales
- **WHEN** se arma la red con `capas = [512, 256]`, `d = 128` y `dropout = 0`
- **THEN** los nombres y formas del `state_dict` y la salida con la misma semilla son idénticos a los de antes

#### Scenario: Dropout solo en capas internas
- **WHEN** se arma la red con `dropout = 0,5`
- **THEN** la última capa del encoder y la del decoder son `Linear`, en `eval` dos pasadas dan lo mismo y en `train` no

#### Scenario: Weight decay
- **WHEN** `weight_decay = 0,1` y se entrena con gradiente cero
- **THEN** los pesos de la red se encogen y los de la dinámica no; con `weight_decay = 0` no cambian

#### Scenario: Red guardada con dropout
- **WHEN** se serializa y se carga una red de `capas = [128, 64]`, `d = 64` y `dropout = 0,1`
- **THEN** reproduce la predicción de su corte (1e-5)

### Requirement: RMSE de train y de valid por corte
Con `ridge_epoca` la búsqueda SHALL escribir `zona/hp_corte.parquet` con una fila por (ventana, tramo, semilla, combo, corte): `rmse_train`, `rmse_eval` (tramo `valid`, o `test` en la ventana de test), `n_train`, `n_eval`, `recortes` y `rho_ridge`. RMSE SHALL ser la media de las 6 series de `metrics.rmse` (sin pesos, µg/m³) de la variante `aprendida`, sobre las filas con predicción y real finitos. `rmse_eval` SHALL usar todas las filas del tramo; `rmse_train`, una de cada 6 horas del train. `verificar_salidas` SHALL exigir `hp_corte.parquet` solo con `ridge_epoca`.

#### Scenario: Una fila por corte
- **WHEN** corre una búsqueda sintética con 2 combos, 2 semillas, 1 ventana, test y cortes (1, 2)
- **THEN** `hp_corte` trae 2 × 2 × 2 × 2 = 16 filas, todas finitas

#### Scenario: Valor a mano
- **GIVEN** una predicción con error constante de 2 µg/m³ en todas las series
- **WHEN** se calcula el RMSE
- **THEN** da 2

#### Scenario: Train por una de cada 6 horas
- **WHEN** se predicen las filas pedidas con `predecir_filas_hp`
- **THEN** coinciden con `aedmd.predict_range_ae` en esas filas (1e-6)

#### Scenario: Sin ridge no hay tabla
- **WHEN** una búsqueda corre con `dinamica = "modal"`
- **THEN** no escribe `hp_corte.parquet` y `verificar_salidas` no lo pide

### Requirement: `w_lin_base` y cota por campaña
`w_lin_base` de cada campaña SHALL ser la mediana de 2023-07, 2024-01, 2024-10 y 2025-04 (sin aumentado, decoder MLP, semilla 0), con el precalentado de sus params, la `A` estabilizada y `medir_w_lin_hp` con `l_lin = "centrada"`; un valor no finito o ≤ 0 SHALL detener el trabajo. `cota_horas_hp` SHALL aceptar `epocas` y `n_cortes`; con los valores por defecto (60 y 4) SHALL dar lo mismo que antes. `max_runtime_s` SHALL ser la cota × 3 a múltiplo de 600. Si la suma de las 4 cotas pasa de 18 h, el lote NO SHALL lanzarse.

#### Scenario: Cota con defaults
- **WHEN** se calcula la cota de búsqueda con 6 combos, 1 semilla, `epocas = 60` y `n_cortes = 4`
- **THEN** da el mismo valor que antes del change

#### Scenario: Cota con 30 épocas
- **WHEN** se calcula con 2 combos, 3 semillas, `epocas = 30` y `n_cortes = 4`
- **THEN** da `13·3·pre + 78·(30·ent + 4·corte)` en horas

### Requirement: Campañas `khp-rid-a` a `khp-rid-d`
El change SHALL correr 4 campañas de búsqueda con `koopman_hp`, run `zona`, `ml.m5.2xlarge` on-demand, con `dinamica = "ridge_epoca"`, `l_lin = "centrada"`, `aumentado = false`, `decoder = "mlp"`, `ponderar = false`, `entradas = ["meteo","calendario"]`, `factores_w_lin = [1, 5]`, `params_r = ["sigmoide"]`, `semillas_busqueda = [0, 1, 2]`, `cortes = [5, 10, 15, 30]` y `redes_busqueda = {ventanas: ["2023-07","2024-01","2024-10","2025-04","test"], semillas: [0]}`. `capas`, `d`, `dropout` y `weight_decay` SHALL ser: A = 512/256, 128, 0, 0; B = 512/256, 128, 0,1, 0,1; C = 128/64, 64, 0, 0; D = 128/64, 64, 0,1, 0,1. Las ventanas SHALL ser las 12 de `ventanas_busqueda(3)` más test. Las campañas NO SHALL tener reajuste. El lote SHALL lanzarse con concurrencia 2, por el implementador, con las llaves de `sinca-local` (D4).

#### Scenario: Campañas válidas
- **WHEN** se validan `campaigns/khp-rid-a.json` a `khp-rid-d.json` con `campaign.py`
- **THEN** son válidas, con 2 combos y 3 semillas, sin `elegida`, y cada nombre con fecha tiene ≤ 40 caracteres

#### Scenario: Salidas completas
- **WHEN** termina una campaña
- **THEN** `configs.json` trae 8 filas con `por_semilla` de 3, `zona/redes/` trae 40 `.pt`, `hp_corte.parquet` trae train y valid en todos los cortes y `verificacion.json` no trae faltantes

### Requirement: Regla de lectura
`scripts/analisis_koopman_ridge.py` SHALL leer `data/training/` de las 4 campañas y de `khp-mlp-lc` y escribir `data/comparacion/koopman-ridge-*.md`. La elegida de cada campaña SHALL ser, entre sus 8 candidatos (ensamble de 3 semillas), la de mayor F1 del `ICAP_zona` entre las que están a ≤ 2 % del mejor `rmse_pond`. La referencia SHALL ser `@pre` de `khp-mlp-lc` con el ensamble como media de las semillas 0, 1 y 2. Sobre las filas comunes de las 4 elegidas y la referencia, en valid, una campaña SHALL contar como "mejora" si (i) `rmse_pond` < 0,98 × la referencia y F1 ≥ referencia − 0,03, o (ii) F1 ≥ referencia + 0,03 y `rmse_pond` ≤ 1,02 × la referencia. Con las filas de `khp-mlp-lc` solas, `@pre` SHALL dar F1 0,77 y `rmse_pond` 18,59; si no, el análisis SHALL detenerse. Si ninguna campaña mejora, el implementador SHALL detenerse y consultar, con la propuesta de cerrar la línea Koopman. SHALL informarse y NO decidir: `khp-rid-a` contra `khp-mlp-lc` (×1 y ×5, cortes 15 y 30), el DMDc cal, el test, la brecha `rmse_train` / `rmse_eval`, el sesgo de picos, ρ a k = 24, ρ sin las 2 direcciones principales, los recortes y el control `@pre` de A contra `lc`.

#### Scenario: Mejora por RMSE
- **WHEN** una campaña baja `rmse_pond` 3 % y F1 baja 0,03 exactos
- **THEN** cuenta como mejora

#### Scenario: Bordes
- **WHEN** `rmse_pond` baja exactamente 2 % con F1 igual, o F1 sube 0,03 exactos con `rmse_pond` +2 % exactos
- **THEN** el primero no cuenta (no baja "más de 2 %") y el segundo sí cuenta

#### Scenario: Ninguna mejora
- **WHEN** las 4 campañas quedan fuera de (i) y (ii)
- **THEN** el análisis deja las tablas, el implementador se detiene y propone cerrar la línea Koopman

#### Scenario: Control
- **WHEN** `@pre` calculado solo en las filas de `khp-mlp-lc` no da F1 0,77 y `rmse_pond` 18,59
- **THEN** el análisis se detiene
