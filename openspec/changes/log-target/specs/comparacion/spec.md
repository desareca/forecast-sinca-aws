## ADDED Requirements

### Requirement: Salida alterna `@bc` en la comparación
`scripts/compare.py` y `scripts/split_gec.py` SHALL aceptar `<campaña>@bc`: leen `predictions_bc.parquet` de la carpeta de `<campaña>` y el nombre en las tablas SHALL ser `<campaña>@bc`. Los descartes SHALL buscarse con el nombre base. Para `@bc` NO SHALL correr `check_metricas` (la alterna no tiene `metricas.parquet`), pero SÍ `check_target`. Un sufijo distinto de `bc`, o una campaña sin `predictions_bc.parquet`, SHALL terminar con error. Las horas comunes SHALL ser la intersección de las claves de todas las campañas dadas, `@bc` incluidas.

#### Scenario: Leer la alterna
- **WHEN** se compara `X` y `X@bc`
- **THEN** `X` usa `predictions.parquet`, `X@bc` usa `predictions_bc.parquet` y ambas comparten las horas comunes

#### Scenario: Sufijo inválido
- **WHEN** se pide `X@zz`
- **THEN** el script termina con error que nombra el sufijo

#### Scenario: Sin alterna
- **WHEN** se pide `X@bc` y `X` no tiene `predictions_bc.parquet`
- **THEN** el script termina con error que nombra `predictions_bc.parquet`

#### Scenario: Descarte por nombre base
- **WHEN** `X` está descartada y se pide `X@bc`
- **THEN** `X@bc` queda fuera como `X`

### Requirement: Sesgo y picos en la partición GEC
`scripts/split_gec.py` SHALL entregar, además de `rmse_pond` y `rmse`, `sesgo`, `rmse_picos` y `sesgo_picos` por campaña, zona y tramo, como media de las series con valor en esa zona y tramo, con `n` = número de series con valor. Las métricas de picos SHALL usar `y > umbral` (D21); una zona sin picos en ninguna serie NO SHALL escribir valor. Las filas y columnas anteriores NO SHALL cambiar.

#### Scenario: Sesgo por zona
- **WHEN** las predicciones de una zona sobreestiman en promedio
- **THEN** `sesgo` de esa zona es positivo

#### Scenario: Picos
- **GIVEN** una serie con horas sobre el umbral dentro de GEC y ninguna fuera
- **WHEN** se parte
- **THEN** `rmse_picos` y `sesgo_picos` tienen valor en GEC y no se escriben fuera de GEC

#### Scenario: Filas anteriores intactas
- **WHEN** corre el script
- **THEN** `rmse_pond`, `rmse` y las filas de episodios son las de antes
