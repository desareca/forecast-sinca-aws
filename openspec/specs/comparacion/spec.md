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

### Requirement: Consistencia con `metricas.parquet`
Las métricas de "todas" SHALL coincidir con las de `metricas.parquet` de cada campaña. Si alguna difiere, el script SHALL terminar con error y nombrar campaña, serie y métrica.

#### Scenario: Coinciden
- **WHEN** se compara una campaña importada sin cambios
- **THEN** "todas" de `valid` (media) y de `test` igualan las filas de `metricas.parquet`

#### Scenario: Difieren
- **WHEN** `metricas.parquet` tiene un valor distinto al recalculado
- **THEN** el script termina con error que nombra la campaña, la serie y la métrica

### Requirement: Tabla resumen
El script SHALL escribir `data/comparacion/<nombre>.md` y un `.parquet` largo. La tabla SHALL mostrar, por serie y modelo, `valid` (media de ventanas) y `test`, con todas las horas y con las comunes, más una fila de promedio y una de `icap_zona`, y un bloque con la clasificación del `icap_zona` (matriz de confusión, `accuracy`, `recall`, `precision` y `f1`) por modelo y base.

#### Scenario: Estructura
- **WHEN** se comparan persistencia, A y B
- **THEN** la tabla tiene una fila por serie, la fila de promedio y la de `icap_zona`, y columnas `valid` y `test` de cada modelo en ambas bases

#### Scenario: Bloque de clasificación
- **WHEN** se comparan persistencia, A, B y las dos campañas DMD
- **THEN** el `.md` trae una fila de clasificación del `icap_zona` por cada una de las 5 campañas y base

### Requirement: Descartes en la comparación
`compare.py` SHALL excluir por defecto, según el `descartes.json` de `data/training/<campaña>/`, las campañas descartadas (con un aviso que nombra la campaña) y los runs descartados de las demás. Un run descartado SHALL dejar a su campaña sin esa serie: sin promedio de las 6 series ni `icap_zona`, y esa serie queda fuera de las horas comunes. Con `--incluir-descartes` NO SHALL filtrar nada. Si tras excluir quedan menos de 2 campañas, el script SHALL terminar con error.

#### Scenario: Campaña descartada
- **WHEN** se comparan persistencia, A y B, y B está descartada
- **THEN** la comparación se hace con persistencia y A, y el script avisa que excluyó B

#### Scenario: Run descartado
- **WHEN** el run `pm25-enc` de A está descartado
- **THEN** A no tiene `pm25-enc`, promedio ni `icap_zona`, y `pm25-enc` no cuenta en las horas comunes

#### Scenario: Menos de 2 campañas
- **WHEN** quedan menos de 2 campañas tras excluir
- **THEN** el script termina con error

#### Scenario: Con el flag
- **WHEN** se corre con `--incluir-descartes`
- **THEN** las campañas y runs descartados entran como cualquier otro y la consistencia con `metricas.parquet` se verifica igual

### Requirement: Copia local de descartes
Si falta `descartes.json` en `data/training/<campaña>/`, `compare.py` SHALL avisar con una línea que nombra la campaña y pide correr `import_run.py`, y SHALL seguir sin excluir nada de esa campaña.

#### Scenario: Copia ausente
- **WHEN** una campaña importada antes de este change no tiene `descartes.json` local
- **THEN** el script avisa que corra `import_run.py <campaña>` y compara igual

#### Scenario: Copia vacía
- **WHEN** `descartes.json` local está vacío
- **THEN** el script no avisa

### Requirement: Campañas con distintas series
`compare.py` SHALL aceptar campañas con distintos conjuntos de series. Las horas comunes SHALL incluir solo las series presentes en todas; el promedio de las 6 series y el `icap_zona` SHALL calcularse solo para las campañas y bases que tengan las 6 series, y quedar vacíos en las demás.

#### Scenario: Una serie frente a seis
- **WHEN** se comparan la persistencia (6 series) y una campaña de 1 serie
- **THEN** la comparación incluye esa serie en las dos, y las comunes no traen promedio ni `icap_zona`

### Requirement: Campañas multiserie en la comparación
`compare.py` SHALL leer las predicciones de una campaña multiserie desde las 6 carpetas `<slug>/` que escribe `zona`, y tratarla como cualquier campaña de 6 series. Las horas comunes SHALL incluir solo las horas en que todas las campañas comparadas tienen predicción, de modo que las filas sin estado usable del DMD queden fuera de las comunes.

#### Scenario: DMD frente a persistencia
- **WHEN** el DMD no predice una hora por un hueco largo y la persistencia sí
- **THEN** esa hora cuenta en "todas" de la persistencia y no en las comunes

#### Scenario: Consistencia
- **WHEN** se compara una campaña DMD importada sin cambios
- **THEN** "todas" iguala las filas de su `metricas.parquet`

### Requirement: Partición GEC y fuera de GEC
`scripts/split_gec.py` SHALL recibir 1 o más campañas importadas y calcular, sobre las horas comunes de las campañas dadas (D23), las métricas separadas en GEC (1 abr–15 sep) y fuera de GEC, por campaña y tramo (`valid` con las ventanas juntas, `test` y `ref`). La hora SHALL asignarse por el `timestamp` de la fila `t` en hora local. Por zona SHALL entregar `rmse_pond` y `rmse` (medias de las 6 series) y, del `ICAP_zona`, el F1 con tp, fp, fn, tn y días, calculados con las horas de esa zona. Un F1 sin denominador SHALL quedar nulo. NO SHALL modificar `metricas.parquet`. Salida: `data/comparacion/<nombre>-gec.md` y `.parquet`.

#### Scenario: Corte de GEC
- **GIVEN** predicciones con horas del 15 y del 16 de septiembre
- **WHEN** se parten
- **THEN** las del 15 van a GEC y las del 16 a fuera de GEC

#### Scenario: Horas comunes
- **WHEN** una campaña no predice una hora que otra sí
- **THEN** esa hora no cuenta en ninguna de las dos zonas

#### Scenario: F1 nulo
- **WHEN** una zona no tiene episodios reales ni predichos
- **THEN** el F1 queda nulo y tp, fp, fn, tn y días se informan igual

#### Scenario: Metricas.parquet intacto
- **WHEN** corre el script
- **THEN** ningún `metricas.parquet` cambia
