## MODIFIED Requirements

### Requirement: Métricas por serie
Cada evaluación SHALL calcular `rmse`, `rmse_pond`, `mae`, `sesgo`, `rmse_picos` y `sesgo_picos` sobre las filas con real y predicho. `rmse_pond = sqrt(Σ w·e² / Σ w)` con `w = 1 + max(0, y - umbral)`, umbral 150 para MP10 y 50 para MP2.5. `sesgo` es la media de `predicho - real`. `rmse_picos` y `sesgo_picos` SHALL calcularse solo sobre las filas con `y > umbral` (estricto). Cada valor SHALL ir con su propio `n`: el número de filas evaluadas, o el de filas con pico en las dos métricas de picos. Sin filas con pico, el valor SHALL ser nulo y `n` = 0.

#### Scenario: Valores conocidos
- **WHEN** se evalúa MP2.5 con real `[10, 200]` y predicho `[10, 100]`
- **THEN** `rmse` ~ 70.71, `rmse_pond` ~ 99.67, `mae` = 50, `sesgo` = -50 y `n` = 2

#### Scenario: Picos
- **WHEN** se evalúa MP2.5 con real `[10, 200, 60]` y predicho `[10, 100, 60]`
- **THEN** `rmse_picos` ~ 70.71, `sesgo_picos` = -50 y su `n` = 2, mientras el `n` de `rmse` es 3

#### Scenario: Umbral estricto
- **WHEN** el real vale exactamente el umbral (50 en MP2.5)
- **THEN** esa fila no entra en las métricas de picos

#### Scenario: Sin picos
- **WHEN** ninguna fila supera el umbral
- **THEN** `rmse_picos` y `sesgo_picos` son nulos y su `n` es 0

### Requirement: Tabla `metricas.parquet`
Las métricas de una campaña SHALL guardarse en una tabla larga con las columnas `campaña`, `serie`, `ventana`, `tramo` (`train`, `valid`, `test` o `ref`), `métrica`, `valor` y `n`. Por serie SHALL incluir, para `train` y `valid`, las filas `ventana = media` y `ventana = sd` sobre las ventanas, además del test y el tramo `ref`. Los valores nulos NO SHALL entrar en `media` ni `sd`.

#### Scenario: Agregado por serie
- **WHEN** se consulta una serie en `valid` con `ventana = media`
- **THEN** el valor es el promedio de las 36 ventanas de esa serie y `sd` su desviación

#### Scenario: Media de picos
- **WHEN** solo 10 de las 36 ventanas tienen picos
- **THEN** `rmse_picos` con `ventana = media` es el promedio de esas 10 y su `n` es 10
