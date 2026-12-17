# koopman-hp-lin

## Purpose

Redes de la búsqueda, `w_lin_base` medido de nuevo, campaña `khp-mlp-lc`, análisis pareado y regla de lectura (D63).

## Requirements

### Requirement: Pérdida `L_lin` centrada
Con `l_lin = "centrada"`, para cada fila `t` válida, `zbar_t` SHALL ser la media de `z_{t+k}` con k ∈ {0, 1, 4, 8, 12, 16, 20, 24}. `num` SHALL ser la media sobre filas y k ∈ {1, 4, 8, 12, 16, 20, 24} de ‖ẑ_{t+k} − z_{t+k}‖²; `den`, la media sobre filas y los 8 puntos de ‖z_{t+k} − zbar_t‖²; `eps`, 1e-3 × la varianza total de z en el lote (varianza por dimensión sobre las filas y los 8 puntos, sumada sobre las dimensiones). `L_lin` SHALL ser `num / (den + eps)` con el divisor acotado por 1e-12, calculado después de promediar el lote (no por fila). El gradiente SHALL pasar por `num`, `den` y `eps`; k = 0 SHALL entrar solo en `zbar` y `den`. Con `l_lin = "z2"` la pérdida NO SHALL cambiar. ρ contra "nada cambia" SHALL seguir saliendo en `hp_linealidad` como diagnóstico.

#### Scenario: Predicción exacta
- **WHEN** ẑ_{t+k} = z_{t+k} en todas las filas
- **THEN** `L_lin` = 0

#### Scenario: Escala y desplazamiento
- **WHEN** se reemplaza z por `a·z + b` (a ≠ 0) en ẑ, z_t y z_{t+k}
- **THEN** `L_lin` no cambia (tolerancia 1e-6 en float64)

#### Scenario: Ruido puro
- **WHEN** z es ruido iid de media 0 y ẑ = 0, con muchas filas
- **THEN** `L_lin` ≈ 8/7 ≈ 1,14 (entre 1,05 y 1,2)

#### Scenario: Latente constante
- **WHEN** z es constante en el lote
- **THEN** `L_lin` es finito (0 si ẑ = z) y el gradiente es finito

#### Scenario: Gradiente
- **WHEN** se hace `backward` sobre `L_lin`
- **THEN** el gradiente llega a ẑ, a z_t y a z_{t+k}, y es finito

#### Scenario: Valor a mano
- **GIVEN** un lote de 2 filas con d = 1 y valores conocidos
- **WHEN** se calcula `L_lin`
- **THEN** coincide con `num / (den + eps)` hecho a mano

### Requirement: `w_lin_base` con la misma pérdida
`medir_w_lin_hp` SHALL usar la pérdida de la campaña: con `z2`, el resultado de `koopman.medir_w_lin`; con `centrada`, `L_rec⁰ / L_lin⁰`, con `L_lin⁰` la media de `L_lin` centrada sobre lotes de 256 de los pares del train (orden aleatorio con la semilla del caso, `A` y `B` del ridge, sin gradiente). El `w_lin_base` de `khp-mlp-lc` SHALL ser la mediana de 2023-07, 2024-01, 2024-10 y 2025-04 (sin aumentado, decoder MLP, semilla 0), medida en una prueba corta local; un valor no finito o ≤ 0 SHALL detener el trabajo.

#### Scenario: Default
- **WHEN** `l_lin = "z2"`
- **THEN** `medir_w_lin_hp` devuelve lo mismo que `koopman.medir_w_lin`

#### Scenario: Centrada
- **WHEN** `l_lin = "centrada"` sobre pares sintéticos
- **THEN** devuelve un valor finito y positivo

### Requirement: Redes de la búsqueda
Con `redes_busqueda`, la búsqueda SHALL guardar en `zona/redes/<ventana>_<combo>_s<semilla>_c<corte>.pt` la red, la dinámica y, con aumentado, V_r, de cada (ventana, combo, semilla, corte) con la ventana y la semilla pedidas; las redes SHALL serializarse al terminar cada corte y no acumularse como objetos de torch. Para `khp-mlp-lc` SHALL ser las de semilla 0 en 2023-07, 2024-01, 2024-10, 2025-04 y test, con los 3 combos y los 4 cortes (60 archivos). Una red cargada SHALL reproducir la predicción de su corte (tolerancia 1e-5, en el mismo equipo). Sin `redes_busqueda` la búsqueda NO SHALL guardar redes.

#### Scenario: Conteo
- **WHEN** una búsqueda sintética con 2 combos, cortes (1, 2) y `redes_busqueda = {ventanas: [A, test], semillas: [0]}` termina
- **THEN** `redes/` trae 2 × 2 × 2 = 8 archivos con el nombre nuevo

#### Scenario: Sin pedirlas
- **WHEN** la búsqueda corre sin `redes_busqueda`
- **THEN** no hay archivos en `redes/`

#### Scenario: Reproducción
- **WHEN** se carga una red guardada de la búsqueda y se predice su tramo
- **THEN** coincide con la predicción de su corte (tolerancia 1e-5)

### Requirement: Campaña `khp-mlp-lc`
El change SHALL correr una campaña de búsqueda con `koopman_hp`, run `zona`, `ml.m5.2xlarge` on-demand: `khp-mlp-lc`. Params iguales a los de `khp-mlp-sp` (`fase = "busqueda"`, `aumentado = false`, `decoder = "mlp"`, `ponderar = false`, `entradas = ["meteo","calendario"]`, `factores_w_lin = [0.2, 1, 5]`, `params_r = ["sigmoide"]`, `semillas_busqueda = [0, 1, 2]`) salvo `l_lin = "centrada"`, `w_lin_base` (el medido) y `redes_busqueda`. Cortes 15/30/45/60 y ventanas: las 12 de `ventanas_busqueda(3)` más test. `max_runtime_s` SHALL ser la cota × 3 a múltiplo de 600, con la cota calculada con los tiempos reales de `khp-mlp-sp`. La campaña NO SHALL tener reajuste. Se lanza con `campaign.py start`, por el implementador, con las llaves de `sinca-local` (D4).

#### Scenario: Params de la campaña
- **WHEN** se valida `campaigns/khp-mlp-lc.json` con `campaign.py`
- **THEN** pasa con 3 combos, 3 semillas, `ponderar = false`, `l_lin = "centrada"` y 60 redes esperadas, y su nombre con fecha queda en 40 caracteres o menos

#### Scenario: Cota
- **GIVEN** los tiempos reales de `khp-mlp-sp`
- **WHEN** se calcula la cota
- **THEN** da ≈ 6,4 h (≤ 10 h) y `max_runtime_s` = cota × 3, múltiplo de 600

### Requirement: Análisis pareado y regla de lectura
`scripts/analisis_koopman_hp_lin.py` SHALL leer `data/training/` de `khp-mlp-lc` y `khp-mlp-sp` y escribir `data/comparacion/koopman-hp-lin-*.md`. ρ = √(Σ num / Σ quieto) de `hp_linealidad` (valid, GEC y fuera juntos). `M_rho(s)` SHALL ser la mediana sobre k ∈ {4, 8, 12, 16, 20, 24} de la mediana de ρ(k) entre las 12 ventanas de búsqueda, para la semilla s; el ρ de un (factor, corte) SHALL ser la mediana de `M_rho(0)`, `M_rho(1)` y `M_rho(2)`. La regla, fijada antes de lanzar (D63), SHALL leerse en valid con la elegida de cada campaña y SHALL dar "mejora" solo si se cumplen las cuatro: (a1) la elegida de `khp-mlp-lc` tiene ρ < 1; (a2) en el factor de esa elegida, ρ de `khp-mlp-lc` es menor que el de `khp-mlp-sp` en al menos 3 de los 4 cortes; (b) F1 del `ICAP_zona` del ensamble de las 3 semillas no baja más de 0,03; (c) `rmse_pond` del ensamble no empeora más de 2 %, en filas comunes de las dos. Control: la elegida de `khp-mlp-sp` SHALL dar ρ = 1,03 (dos decimales) con la mediana de 3 semillas; si no, el análisis SHALL detenerse. SHALL informarse y NO decidir: el pareado por factor y corte (ρ, F1, `rmse_pond`, tp/fp/fn/tn), el test, GEC / fuera, el sesgo de picos, ρ de `@ridge` y F1 y `rmse_pond` de `@ridge` y `@pre`, para las dos campañas. Si no hay mejora, el implementador SHALL detenerse y consultar, sin lanzar nada más.

#### Scenario: Bordes
- **WHEN** F1 baja exactamente 0,03, `rmse_pond` sube exactamente 2 %, la elegida de `khp-mlp-lc` tiene ρ = 0,99 y su ρ es menor que el de `khp-mlp-sp` en 3 de los 4 cortes de su factor
- **THEN** la regla da mejora

#### Scenario: ρ no baja de 1
- **WHEN** ρ de la elegida de `khp-mlp-lc` es 1,00
- **THEN** (a1) falla y el análisis lo anota como parada y consulta

#### Scenario: Menos de 3 cortes
- **WHEN** ρ de `khp-mlp-lc` es menor que el de `khp-mlp-sp` en solo 2 de los 4 cortes del factor elegido
- **THEN** (a2) falla y el análisis lo anota como parada y consulta

#### Scenario: Mediana de 3 semillas
- **WHEN** las 3 semillas de un (factor, corte) dan `M_rho` 1,03 / 1,09 / 0,98
- **THEN** su ρ es 1,03

#### Scenario: Control
- **WHEN** el análisis lee la elegida de `khp-mlp-sp`
- **THEN** su ρ con la mediana de 3 semillas es 1,03 (dos decimales); si no, el análisis se detiene

#### Scenario: Lo informado no decide
- **WHEN** el sesgo de picos, el test, ρ de `@ridge` o F1 y `rmse_pond` de `@ridge` y `@pre` son mejores o peores
- **THEN** la regla se lee solo con (a1), (a2), (b) y (c) y esas cifras se informan
