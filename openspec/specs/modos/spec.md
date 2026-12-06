# modos Specification

## Purpose
TBD - created by archiving change dmd. Update Purpose after archive.
## Requirements
### Requirement: Contrato de `modos.parquet`
`zona/modos.parquet` SHALL tener una fila por modo, con las columnas `ventana`, `familia`, `semilla`, `replica`, `k`, `lambda_re`, `lambda_im`, `modulo`, `periodo_h`, `vida_media_h` y un peso por serie (`peso_<slug>`, suma 1 por modo). Cubre las 37 ventanas (36 + `test`) con `replica = 0` (ajuste original) y `semilla = 0`. `periodo_h` y `vida_media_h` SHALL ser nulos cuando no están definidos (autovalor real positivo; módulo ≥ 1). El módulo de modos SHALL ser independiente del DMD: acepta autovalores y modos de cualquier ajuste y la columna `semilla`, para que AE+DMD lo reutilice.

#### Scenario: Cobertura
- **WHEN** termina una campaña DMD
- **THEN** `modos.parquet` tiene filas con `replica = 0` para las 37 ventanas

#### Scenario: Autovalor oscilante
- **WHEN** un modo tiene `λ = 0.9·e^{iπ/12}`
- **THEN** su `periodo_h` es 24 y su `vida_media_h` es `−ln 2 / ln 0.9`

#### Scenario: Otro modelo, otra semilla
- **WHEN** se cargan autovalores de un ajuste con semilla 3
- **THEN** las filas respetan el mismo contrato con `semilla = 3`

#### Scenario: Familia
- **WHEN** el modelo es el DMD de este change
- **THEN** `familia` vale `dmd`; AE+DMD usará otro valor sin cambiar las columnas

### Requirement: Peso de cada modo por temporada
`zona/modos_temporada.parquet` SHALL traer, por ventana y modo, la energía media de la amplitud `|b_k(t)|²` en las horas de la ventana GEC (1 abr–15 sep, `gec_window` de `build_features`) y en las demás, calculada sobre el `train` de la ventana con el `K` de esa ventana. NO SHALL ajustarse un DMD por temporada.

#### Scenario: Modo estacional
- **WHEN** la amplitud de un modo es 2 en horas GEC y 1 en las demás
- **THEN** su energía GEC es 4 y la del resto 1

### Requirement: Configs y operadores
`zona/configs.json` SHALL listar las configuraciones de la búsqueda (48 en `dmd`, 27 en `dmd_entradas` con `espacio = "base"` y 72 con `"ampliado"`) con su puntaje (media de `rmse_pond`) y marcar la elegida; con `"ampliado"` SHALL traer además los campos de F1 y `control_test` (spec `dmd-entradas`). `zona/operadores.npz` SHALL guardar, por ventana, `K`, la base del SVD y la media y desviación del z-score. En `dmd_entradas` con calendario SHALL guardar además, por ventana, `B` (en coordenadas reducidas) y la media y desviación del control; la dimensión del estado SHALL quedar anotada en `zona/params.json`, porque con meteo la base no tiene `6·h` filas. Con meteo, `zona/meteo_test.parquet` SHALL guardar la meteo imputada y en z-score de la ventana `test` (columnas = las series de meteo, índice = la grilla de la ventana) y `operadores.npz` SHALL traer `test_meteo_media` y `test_meteo_desv`, la media y desviación con que se normalizó.

#### Scenario: Configs completas
- **WHEN** se abre `configs.json` de una campaña `dmd`
- **THEN** trae 48 entradas con puntaje y una sola marcada como elegida

#### Scenario: Configs de entradas
- **WHEN** se abre `configs.json` de una campaña `dmd_entradas` con `espacio` base
- **THEN** trae 27 entradas con puntaje y una sola marcada como elegida

#### Scenario: Configs ampliadas
- **WHEN** se abre `configs.json` de una campaña con `espacio = "ampliado"`
- **THEN** trae 72 entradas con puntaje y F1, una sola marcada como elegida, y `control_test`

#### Scenario: Operadores con control
- **WHEN** se abre `operadores.npz` de una campaña con calendario
- **THEN** cada ventana trae `K`, `U`, `B`, la media y desviación del z-score y la del control

#### Scenario: Dimensión del estado
- **WHEN** la campaña usa meteo
- **THEN** `U` tiene `dim_estado` filas (más que 6·h) y `zona/params.json` registra ese número

#### Scenario: Meteo de test guardada
- **WHEN** la campaña usa meteo
- **THEN** `zona/meteo_test.parquet` tiene las 5 series en z-score, igual a la meteo con que el job predijo el test, y `operadores.npz` trae `test_meteo_media` y `test_meteo_desv`

#### Scenario: Sin meteo
- **WHEN** la campaña no usa meteo
- **THEN** no hay `zona/meteo_test.parquet`

### Requirement: Bootstrap por bloques
Después de la selección, y solo con la configuración elegida, SHALL hacerse un bootstrap de bloques de 7 días con ~100 réplicas en los ajustes `2023-01`, `2025-01` y `test`, en el mismo job. Cada réplica remuestrea con reposición los bloques de pares del `train` de ese ajuste, reajusta y agrega sus modos a `modos.parquet` con `replica` 1…B. La semilla del remuestreo SHALL ir en `params.json` y fijar el resultado.

#### Scenario: Tres ajustes
- **WHEN** termina el bootstrap con B = 100
- **THEN** `modos.parquet` tiene réplicas 1…100 solo para `2023-01`, `2025-01` y `test`

#### Scenario: Reproducible
- **WHEN** se repite con la misma semilla de remuestreo
- **THEN** los autovalores de cada réplica son los mismos

#### Scenario: Solo la elegida
- **WHEN** se hace el bootstrap
- **THEN** todas las réplicas usan `h`, `r` y control de la configuración elegida

