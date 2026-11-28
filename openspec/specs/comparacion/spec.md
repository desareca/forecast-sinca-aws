# comparacion

## Purpose

Comparación de campañas ya importadas sobre sus horas comunes, con verificación de consistencia contra `metricas.parquet`.

## Requirements

### Requirement: Horas comunes
`scripts/compare.py` SHALL recibir 2 o más campañas ya importadas y calcular las horas comunes como la intersección, por serie, ventana, tramo y `timestamp`, de sus `predictions.parquet`. Las métricas SHALL calcularse con todas las horas de cada campaña y con las comunes.

#### Scenario: Intersección
- **WHEN** la persistencia no predice una hora (hueco en las 24 h previas) y LightGBM sí
- **THEN** esa hora cuenta en "todas" de LightGBM y no en las comunes

#### Scenario: Mismo real
- **WHEN** se comparan dos campañas en una hora común
- **THEN** su `y_true` es el mismo; si difiere, el script falla

### Requirement: Métricas de la comparación
Por campaña, serie y base (todas o comunes), SHALL calcularse `rmse`, `rmse_pond`, `mae`, `sesgo`, `rmse_picos` y `sesgo_picos` en `valid` (media de las ventanas con filas), `test` y `ref` (sobre todas sus filas). SHALL incluir el promedio de las 6 series y el `icap_zona` (`rmse` y `recall` y `precision` de episodios, con las horas de las 6 series completas de cada base).

#### Scenario: Valid por ventana
- **WHEN** se calcula `valid` con horas comunes
- **THEN** cada métrica es la media de las ventanas que tienen filas comunes

#### Scenario: `icap_zona` en comunes
- **WHEN** se calcula el `icap_zona` con horas comunes
- **THEN** solo cuentan las horas comunes de las 6 series

### Requirement: Consistencia con `metricas.parquet`
Las métricas de "todas" SHALL coincidir con las de `metricas.parquet` de cada campaña. Si alguna difiere, el script SHALL terminar con error y nombrar campaña, serie y métrica.

#### Scenario: Coinciden
- **WHEN** se compara una campaña importada sin cambios
- **THEN** "todas" de `valid` (media) y de `test` igualan las filas de `metricas.parquet`

#### Scenario: Difieren
- **WHEN** `metricas.parquet` tiene un valor distinto al recalculado
- **THEN** el script termina con error que nombra la campaña, la serie y la métrica

### Requirement: Tabla resumen
El script SHALL escribir `data/comparacion/<nombre>.md` y un `.parquet` largo. La tabla SHALL mostrar, por serie y modelo, `valid` (media de ventanas) y `test`, con todas las horas y con las comunes, más una fila de promedio y una de `icap_zona`.

#### Scenario: Estructura
- **WHEN** se comparan persistencia, A y B
- **THEN** la tabla tiene una fila por serie, la fila de promedio y la de `icap_zona`, y columnas `valid` y `test` de cada modelo en ambas bases
