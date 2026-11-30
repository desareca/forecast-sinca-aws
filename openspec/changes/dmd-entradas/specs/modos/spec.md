## MODIFIED Requirements

### Requirement: Configs y operadores
`zona/configs.json` SHALL listar las configuraciones de la búsqueda (48 en `dmd`, 27 en `dmd_entradas`) con su puntaje (media de `rmse_pond`) y marcar la elegida. `zona/operadores.npz` SHALL guardar, por ventana, `K`, la base del SVD y la media y desviación del z-score. En `dmd_entradas` con calendario SHALL guardar además, por ventana, `B` (en coordenadas reducidas) y la media y desviación del control; la dimensión del estado SHALL quedar anotada en `zona/params.json`, porque con meteo la base no tiene `6·h` filas.

#### Scenario: Configs completas
- **WHEN** se abre `configs.json` de una campaña `dmd`
- **THEN** trae 48 entradas con puntaje y una sola marcada como elegida

#### Scenario: Configs de entradas
- **WHEN** se abre `configs.json` de una campaña `dmd_entradas`
- **THEN** trae 27 entradas con puntaje y una sola marcada como elegida

#### Scenario: Operadores con control
- **WHEN** se abre `operadores.npz` de una campaña con calendario
- **THEN** cada ventana trae `K`, `U`, `B`, la media y desviación del z-score y la del control

#### Scenario: Dimensión del estado
- **WHEN** la campaña usa meteo
- **THEN** `U` tiene `dim_estado` filas (más que 6·h) y `zona/params.json` registra ese número
