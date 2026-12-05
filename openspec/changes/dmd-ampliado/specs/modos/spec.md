## MODIFIED Requirements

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
