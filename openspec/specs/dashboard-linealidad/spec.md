# dashboard-linealidad Specification

## Purpose
TBD - created by archiving change dashboard-koopman-calibracion. Update Purpose after archive.
## Requirements
### Requirement: Linealidad ρ por horizonte

La página Linealidad SHALL calcular, desde `zona/hp_linealidad.parquet`, ρ(k) = √(Σ `num_lin` / Σ `quieto`) sumando las ventanas de la selección, para k = 1…24. SHALL ofrecer campaña, tramo (valid o test), zona (`gec` o `fuera`), variante, semilla y corte; semilla y corte SHALL ofrecerse solo si hay más de un valor. SHALL graficar ρ contra k por variante y SHALL mostrar `den_lin` como referencia contra 0. Cuando `pre` no esté en el archivo, SHALL decirlo y no calcularlo.

#### Scenario: Una variante
- **GIVEN** `cal-khp-lc` con variantes `aprendida` y `ridge`
- **WHEN** se elige la zona `gec` y tramo `valid`
- **THEN** hay dos curvas de ρ contra k

#### Scenario: Filtro de corte
- **GIVEN** `khp-rid-a` con cortes 5, 10, 15 y 30
- **WHEN** se arma el selector
- **THEN** se ofrece el filtro de corte

#### Scenario: `pre` ausente
- **GIVEN** un `hp_linealidad.parquet` sin variante `pre`
- **WHEN** se abre Linealidad
- **THEN** se avisa que `pre` no se guarda y no se grafica

### Requirement: Brecha train/test de Koopman HP

Linealidad SHALL mostrar, desde `zona/hp_corte.parquet`, la brecha `rmse_eval / rmse_train` por ventana, tramo y corte (y semilla o combo si hay más de uno), más una tabla de `rmse_train` contra `rmse_eval`. Una campaña sin `hp_corte.parquet` SHALL mostrarse como no aplicable.

#### Scenario: Campaña con `hp_corte`
- **GIVEN** `cal-khp-rid-c`
- **WHEN** se abre Linealidad
- **THEN** se ve la brecha por ventana en valid y test

#### Scenario: Campaña sin `hp_corte`
- **GIVEN** `cal-khp-lc`
- **WHEN** se abre Linealidad
- **THEN** se informa que no tiene `hp_corte`

