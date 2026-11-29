## MODIFIED Requirements

### Requirement: Métricas de la comparación
Por campaña, serie y base (todas o comunes), SHALL calcularse `rmse`, `rmse_pond`, `mae`, `sesgo`, `rmse_picos` y `sesgo_picos` en `valid` (media de las ventanas con filas), `test` y `ref` (sobre todas sus filas). SHALL incluir el promedio de las 6 series y el `icap_zona` (`rmse` y la clasificación de episodios: matriz de confusión, `accuracy`, `recall`, `precision` y `f1`, con las horas de las 6 series completas de cada base).

#### Scenario: Valid por ventana
- **WHEN** se calcula `valid` con horas comunes
- **THEN** cada métrica es la media de las ventanas que tienen filas comunes

#### Scenario: `icap_zona` en comunes
- **WHEN** se calcula el `icap_zona` con horas comunes
- **THEN** solo cuentan las horas comunes de las 6 series

#### Scenario: Clasificación en comunes
- **WHEN** se calcula la clasificación del `icap_zona` con horas comunes
- **THEN** la matriz de confusión suma los días que tienen las 6 series en las horas comunes

### Requirement: Tabla resumen
El script SHALL escribir `data/comparacion/<nombre>.md` y un `.parquet` largo. La tabla SHALL mostrar, por serie y modelo, `valid` (media de ventanas) y `test`, con todas las horas y con las comunes, más una fila de promedio y una de `icap_zona`, y un bloque con la clasificación del `icap_zona` (matriz de confusión, `accuracy`, `recall`, `precision` y `f1`) por modelo y base.

#### Scenario: Estructura
- **WHEN** se comparan persistencia, A y B
- **THEN** la tabla tiene una fila por serie, la fila de promedio y la de `icap_zona`, y columnas `valid` y `test` de cada modelo en ambas bases

#### Scenario: Bloque de clasificación
- **WHEN** se comparan persistencia, A, B y las dos campañas DMD
- **THEN** el `.md` trae una fila de clasificación del `icap_zona` por cada una de las 5 campañas y base

## ADDED Requirements

### Requirement: Campañas multiserie en la comparación
`compare.py` SHALL leer las predicciones de una campaña multiserie desde las 6 carpetas `<slug>/` que escribe `zona`, y tratarla como cualquier campaña de 6 series. Las horas comunes SHALL incluir solo las horas en que todas las campañas comparadas tienen predicción, de modo que las filas sin estado usable del DMD queden fuera de las comunes.

#### Scenario: DMD frente a persistencia
- **WHEN** el DMD no predice una hora por un hueco largo y la persistencia sí
- **THEN** esa hora cuenta en "todas" de la persistencia y no en las comunes

#### Scenario: Consistencia
- **WHEN** se compara una campaña DMD importada sin cambios
- **THEN** "todas" iguala las filas de su `metricas.parquet`
