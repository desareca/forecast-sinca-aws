# rho-dmdc Specification

## Purpose
TBD - created by archiving change rho-dmdc. Update Purpose after archive.
## Requirements
### Requirement: Funciones puras de ρ
`src/sinca/train/rho_dmdc.py` SHALL ofrecer funciones puras sobre arreglos (sin `torch`, sin leer disco) que avanzan k pasos con `K`, `B` y el control (una vez, hasta k = 24), arman `x̂_{t+k} = U x̃_{t+k}`, y calculan por fila `‖x̂_{t+k} − x_{t+k}‖²` y `‖x_t − x_{t+k}‖²` en estado completo y en el bloque MP (las 6 primeras columnas, el instante más reciente). La agregación SHALL sumar `num`, `quieto` y `n` por (ventana, tramo, k, zona) y calcular ρ = √(Σnum / Σquieto).

#### Scenario: Dinámica exacta
- **GIVEN** estados generados por `x̃_{t+1} = K x̃_t + B c_t` con `U` ortonormal
- **WHEN** se calcula ρ para todo k
- **THEN** ρ = 0 (tolerancia numérica)

#### Scenario: K = I sin control
- **GIVEN** `K = I` y sin `B`
- **WHEN** se calcula ρ
- **THEN** ρ = 1, porque `x̂_{t+k} = x_t`

#### Scenario: Valores a mano
- **GIVEN** un caso de 2 filas con `num` y `quieto` conocidos
- **WHEN** se agrega
- **THEN** ρ coincide con la cifra calculada a mano, y la zona GEC / fuera separa las filas por la hora local de `t`

#### Scenario: Bloque MP
- **WHEN** se pide el bloque MP de un estado de `states_in`
- **THEN** son sus 6 primeras columnas (instante `t`) y la medida solo usa esas

#### Scenario: Paso k igual a `dmdc`
- **WHEN** se compara el paso k del rollout con `dmdc.rollout_regressors` (`A^k` y la suma por `B`)
- **THEN** coinciden con tolerancia numérica

### Requirement: Datos y filas
El script SHALL armar las ventanas con el código del job (`zona_frame.load`, `zona_frame.ventana_data`, `dmdc.states_in`, `dmd.state_mask`) y NO SHALL reimplementar estados, imputación ni máscara. Una fila SHALL entrar si el estado completo en `t` y `t+k` es finito y observado, el control de `t .. t+k-1` es finito, el real de MP en `t+k` es finito, y `t ∈ [lo, fin−k]` del tramo (`valid` en las 36 ventanas, `test` en la 37.ª). La ventana `test` SHALL usar `zona/meteo_test.parquet` si existe.

#### Scenario: Sin datos
- **WHEN** falta `data/validated/` o un `operadores.npz` no trae `K`, `U` o (con calendario) `B` de una ventana
- **THEN** el script se detiene con un mensaje claro y no escribe una tabla parcial

### Requirement: Tabla comparativa
`scripts/rho_dmdc.py` SHALL escribir `data/comparacion/rho-dmdc.md` con ρ por k ∈ {1, 4, 8, 12, 16, 20, 24} para `dmda-meteo-cal-sin-pesos-20261205-1959` y `dmda-meteo-sin-pesos-20261205-1958`, en estado completo y bloque MP, valid (mediana entre ventanas) y test, GEC / fuera / juntos, más valid en las 13 ventanas de `khp-mlp-sp`. SHALL incluir la columna de `khp-mlp-sp` (semilla 0, `hp_linealidad`, variante aprendida), marcada como referencia en espacio latente.

#### Scenario: Referencia
- **WHEN** se lee la tabla
- **THEN** la columna `khp-mlp-sp` aparece rotulada "latente, solo referencia" y no entra en la regla

### Requirement: Regla D62
El veredicto SHALL usar `dmda-meteo-cal-sin-pesos`, bloque MP, k ∈ {4, 8, 12, 16, 20, 24}: `M_test` = mediana de ρ_test(k) (GEC y fuera juntos) y `M_valid` = mediana sobre esos k de la mediana de ρ(k) entre las 36 ventanas valid. Con ambas < 1, la línea Koopman sigue; con ambas ≥ 1, se cierra y `dashboard-koopman` se descarta; si quedan a lados distintos de 1, SHALL haber parada y consulta. El script SHALL imprimir y escribir `M_test`, `M_valid` y el veredicto.

#### Scenario: Lados distintos
- **WHEN** `M_test = 0,97` y `M_valid = 1,04`
- **THEN** el veredicto es "parada y consulta" y no se decide por test

#### Scenario: Ambos bajo 1
- **WHEN** `M_test = 0,92` y `M_valid = 0,95`
- **THEN** el veredicto es "Koopman sigue"

