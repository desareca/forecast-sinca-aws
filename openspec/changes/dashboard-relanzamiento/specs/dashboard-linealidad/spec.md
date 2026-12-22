## MODIFIED Requirements

### Requirement: Linealidad ρ por horizonte

La página Linealidad SHALL calcular ρ(k) = √(Σ `num_lin` / Σ `quieto`) sumando las ventanas de la selección, para k = 1…24, desde `zona/hp_linealidad.parquet` (`rl-khp-*` y `rl-ae-*`) o, en las DMD/DMDc, desde `data/comparacion/rho-dmd-offline.parquet` (`num`, `quieto`, `version`; sin `den_lin`). SHALL ofrecer modelo, tramo (valid o test), zona (`gec` o `fuera`), variante o versión, semilla y corte; semilla y corte SHALL ofrecerse solo si hay más de un valor. `@x5` SHALL filtrar el combo `x5_sigmoide`. SHALL graficar ρ contra k por variante y, cuando haya `den_lin`, SHALL graficar `quieto / den_lin` (Σ `quieto` / Σ `den_lin`, sumando ventanas) como referencia, no la suma cruda de `den_lin`. Cuando `pre` no esté en el archivo, SHALL decirlo y no calcularlo.

#### Scenario: Una variante
- **GIVEN** `rl-khp-ridge` con variantes `aprendida` y `ridge`
- **WHEN** se elige la zona `gec` y tramo `valid`
- **THEN** hay dos curvas de ρ contra k

#### Scenario: Referencia quieto/den_lin
- **GIVEN** un `hp_linealidad.parquet` con `quieto` = 2 y `den_lin` = 4 en todas las filas
- **WHEN** se grafica la referencia
- **THEN** vale 0,5 y no la suma de `den_lin`

#### Scenario: Filtro de corte
- **GIVEN** `rl-khp-ridge` con cortes 10, 20 y 30
- **WHEN** se arma el selector
- **THEN** se ofrece el filtro de corte

#### Scenario: DMD offline
- **GIVEN** `dmd-sin-pesos` con filas en `rho-dmd-offline.parquet`
- **WHEN** se abre Linealidad
- **THEN** se grafica ρ por versión desde `num` y `quieto`, sin referencia `den_lin`

#### Scenario: `pre` ausente
- **GIVEN** un `hp_linealidad.parquet` sin variante `pre`
- **WHEN** se abre Linealidad
- **THEN** se avisa que `pre` no se guarda y no se grafica
