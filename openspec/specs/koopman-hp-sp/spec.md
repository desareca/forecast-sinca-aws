# koopman-hp-sp

## Purpose

TBD

## Requirements

### Requirement: Campañas de búsqueda sin ponderación
El change SHALL correr 2 campañas de búsqueda con `koopman_hp`, run `zona`, `ml.m5.2xlarge` on-demand: `khp-mlp-sp` (`aumentado = false`) y `khp-mlp-aug-sp` (`aumentado = true`). Params: `fase = "busqueda"`, `decoder = "mlp"`, `ponderar = false`, `factores_w_lin = [0.2, 1, 5]`, `params_r = ["sigmoide"]`, `semillas_busqueda = [0, 1, 2]` y el `w_lin_base` de su homóloga de `koopman-hp` (0,854 para mlp; 1,185 para mlp-aug). Los cortes SHALL ser 15/30/45/60 y las ventanas, las 12 de `ventanas_busqueda(3)` más test. `max_runtime_s` SHALL ser la cota × 3 a múltiplo de 600, con la cota calculada con los tiempos reales de `koopman-hp` y los 117 entrenamientos. Las campañas NO SHALL tener reajuste en este change. El lote SHALL lanzarse con concurrencia 2, por el implementador, con las llaves de `sinca-local` (D4, D54).

#### Scenario: Params de las campañas
- **WHEN** se validan `campaigns/khp-mlp-sp.json` y `campaigns/khp-mlp-aug-sp.json` con `campaign.py`
- **THEN** pasan con 3 combos, 3 semillas y `ponderar = false`, y sus nombres con fecha quedan en 40 caracteres o menos

#### Scenario: Cota
- **GIVEN** los tiempos reales de `koopman-hp` (mlp y mlp-aug)
- **WHEN** se calcula la cota de cada campaña
- **THEN** da ≈ 6,4 h y ≈ 6,7 h (ambas ≤ 10 h) y el `max_runtime_s` queda en la cota × 3, múltiplo de 600

#### Scenario: Sin reajuste
- **WHEN** se revisan las campañas del change
- **THEN** no hay ninguna con `fase = "reajuste"`

### Requirement: Análisis pareado y regla de lectura
`scripts/analisis_koopman_hp_sp.py` SHALL leer `data/training/` de las 2 campañas nuevas y de `khp-mlp` y `khp-mlp-aug`, y escribir `data/comparacion/koopman-hp-sp-*.md` con dos análisis. (1) Pareado con semilla 0, en ×1 y ×5, por corte (15/30/45/60) y sobre los días de búsqueda (~220): tp, fp, fn y tn del `ICAP_zona`, sesgo medio, sesgo de picos, `rmse_pond` y F1, de la campaña sin pesos frente a su homóloga con pesos, en filas comunes. (2) Efecto de aumentado y de `w_lin` con las 3 semillas: media y rango entre semillas de cada métrica. La regla, fijada antes de lanzar (D61), SHALL leerse pareada con semilla 0, en ×1 y ×5, en los 4 cortes, sobre los días de búsqueda: la ponderación se confirma si, en al menos 3 de los 4 cortes de cada factor, `fp ≤ 20` y el sesgo de picos es ≤ 0. El sesgo medio y el corte elegido (ensamble de 3 semillas) SHALL informarse y NO SHALL decidir; `khp-mlp-aug-sp` SHALL informarse y NO SHALL decidir. Si la regla no se cumple, el implementador SHALL detenerse y consultar, sin lanzar nada más.

#### Scenario: Lectura de la regla
- **WHEN** en ×1 los 4 cortes dan fp ≤ 20 y sesgo de picos ≤ 0, y en ×5 solo 2 cortes
- **THEN** la regla no se cumple para ×5 y el análisis lo anota como parada y consulta

#### Scenario: Sesgo medio no decide
- **WHEN** el fp baja a ≤ 20 y el sesgo de picos es ≤ 0, pero el sesgo medio queda en +0,8 µg/m³
- **THEN** la regla se cumple en ese corte y el sesgo medio se informa

#### Scenario: Tablas
- **WHEN** termina el análisis
- **THEN** hay una tabla por corte con las 2 campañas y sus homólogas, y una tabla por (aumentado, factor) con media y rango de las 3 semillas
