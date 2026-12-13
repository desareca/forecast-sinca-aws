## MODIFIED Requirements

### Requirement: Salida alterna `@bc` en la comparación
`scripts/compare.py` y `scripts/split_gec.py` SHALL aceptar `<campaña>@bc`, `<campaña>@ridge` y `<campaña>@pre`: leen `predictions_bc.parquet`, `predictions_ridge.parquet` o `predictions_pre.parquet` de la carpeta de `<campaña>` y el nombre en las tablas SHALL ser el pedido (`<campaña>@<sufijo>`). Los descartes SHALL buscarse con el nombre base. Para una alterna NO SHALL correr `check_metricas` (no tiene `metricas.parquet`), pero SÍ `check_target`. Un sufijo distinto de `bc`, `ridge` o `pre`, o una campaña sin el archivo de la alterna pedida, SHALL terminar con error. Las horas comunes SHALL ser la intersección de las claves de todas las campañas dadas, alternas incluidas.

#### Scenario: Leer la alterna
- **WHEN** se compara `X` y `X@bc`
- **THEN** `X` usa `predictions.parquet`, `X@bc` usa `predictions_bc.parquet` y ambas comparten las horas comunes

#### Scenario: Variantes Koopman
- **WHEN** se compara `K`, `K@ridge` y `K@pre`
- **THEN** cada una lee su archivo (`predictions.parquet`, `predictions_ridge.parquet`, `predictions_pre.parquet`), con los nombres `K`, `K@ridge` y `K@pre` en las tablas, y comparten las horas comunes

#### Scenario: Sufijo inválido
- **WHEN** se pide `X@zz`
- **THEN** el script termina con error que nombra el sufijo

#### Scenario: Sin alterna
- **WHEN** se pide `X@bc` y `X` no tiene `predictions_bc.parquet`
- **THEN** el script termina con error que nombra `predictions_bc.parquet`

#### Scenario: Sin variante Koopman
- **WHEN** se pide `X@pre` y `X` no tiene `predictions_pre.parquet`
- **THEN** el script termina con error que nombra `predictions_pre.parquet`

#### Scenario: Descarte por nombre base
- **WHEN** `X` está descartada y se pide `X@ridge`
- **THEN** `X@ridge` queda fuera como `X`
