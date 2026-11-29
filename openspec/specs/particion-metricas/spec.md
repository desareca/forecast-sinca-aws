# particion-metricas

## Purpose

Partición compartida del entrenamiento (ventanas, corte de 24 h, test y tramo de referencia) y las métricas comunes: por serie, por campaña y del `ICAP_zona`.
## Requirements
### Requirement: Ventanas deslizantes con corte de 24 h
La partición SHALL definir 36 ventanas, una por mes de valid desde 2023-01 hasta 2025-12. El train SHALL cubrir los 24 meses previos al inicio de valid y terminar 24 h antes de ese inicio.

#### Scenario: Primera ventana
- **WHEN** se pide la ventana `2023-01`
- **THEN** valid va del 2023-01-01 00:00 al 2023-01-31 23:00 y el train del 2021-01-01 00:00 al 2022-12-31 00:00

#### Scenario: Sin fuga
- **WHEN** se revisan todas las ventanas
- **THEN** en ninguna el train contiene una fila `t` con `t + 24 h` posterior al inicio de valid

### Requirement: Test fijo y tramo de referencia
El test SHALL cubrir del 2026-01-01 al 2026-11-22 (día completo). El modelo del test SHALL ajustarse con las filas del 2024-01-01 al 2025-12-31 00:00. El tramo `ref` SHALL ir del 2026-07-01 al 2026-10-04 (día completo), dentro del test.

#### Scenario: Ajuste del test
- **WHEN** se pide el train del test
- **THEN** su última fila es la del 2025-12-31 00:00 y ninguna cae en 2026

#### Scenario: Referencia dentro del test
- **WHEN** se compara `ref` con el test
- **THEN** todas las filas de `ref` pertenecen al test

### Requirement: Tabla de partición por campaña
`partition.parquet` SHALL ser una tabla larga con `ventana`, `tramo`, `ini` y `fin` (inclusive): tramos `train` y `valid` por cada ventana mensual, y para la ventana `test` los tramos `train`, `test` y `ref`.

#### Scenario: Tamaño
- **WHEN** se genera `partition.parquet`
- **THEN** tiene 75 filas (36 ventanas × 2 tramos + 3 de la ventana `test`)

### Requirement: Métricas por serie
Cada evaluación SHALL calcular `rmse`, `rmse_pond`, `mae`, `sesgo`, `rmse_picos` y `sesgo_picos` sobre las filas con real y predicho. `rmse_pond = sqrt(Σ w·e² / Σ w)` con `w = 1 + max(0, y − umbral)`, umbral 150 para MP10 y 50 para MP2.5. `sesgo` es la media de `predicho − real`. `rmse_picos` y `sesgo_picos` SHALL calcularse solo sobre las filas con `y > umbral` (estricto). Cada valor SHALL ir con su propio `n`: el número de filas evaluadas, o el de filas con pico en las dos métricas de picos. Sin filas con pico, el valor SHALL ser nulo y `n` = 0.

#### Scenario: Valores conocidos
- **WHEN** se evalúa MP2.5 con real `[10, 200]` y predicho `[10, 100]`
- **THEN** `rmse` ≈ 70.71, `rmse_pond` ≈ 99.67, `mae` = 50, `sesgo` = −50 y `n` = 2

#### Scenario: Picos
- **WHEN** se evalúa MP2.5 con real `[10, 200, 60]` y predicho `[10, 100, 60]`
- **THEN** `rmse_picos` ≈ 70.71, `sesgo_picos` = −50 y su `n` = 2, mientras el `n` de `rmse` es 3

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

### Requirement: Resumen de campaña solo con las 6 series
El resumen de campaña (serie `_campana`) SHALL promediar las 6 series por ventana y para `valid` (media de ventanas), `test` y `ref`. Si falta alguna de las 6 corridas, el resumen NO SHALL calcularse y el run `_campaña` SHALL registrar el motivo.

#### Scenario: Campaña completa
- **WHEN** las 6 corridas terminaron bien
- **THEN** `_campana` tiene `rmse_pond` de `test` igual al promedio de las 6 series

#### Scenario: Corrida faltante
- **WHEN** una de las 6 corridas falló
- **THEN** no hay filas `_campana` ni `icap_zona`, y el run `_campaña` lleva el tag `incompleta`

### Requirement: Métricas del `ICAP_zona` de campaña
Con las 6 series, el `ICAP_zona` real y predicho SHALL calcularse con `sinca.ingest.icap` sobre el target y la predicción (promedios de 24 h), solo en horas con las 6 series completas. SHALL registrarse `rmse` del `ICAP_zona` horario (serie `icap_zona`, por ventana de `valid` con `media` y `sd`, `test` y `ref`) y, por día con `ICAP_zona > 100`, la clasificación de episodios sobre los días agrupados de cada tramo (`valid`, `test`, `ref`): la matriz de confusión (`tp`, `fp`, `fn`, `tn`, con `n` igual al total de días), `accuracy` (`n` igual al total de días), `recall` y `precision` (`n` igual a su denominador) y `f1` (`n` igual a `2·tp + fp + fn`). Una métrica sin denominador NO SHALL escribirse. Las métricas de clasificación valen para todas las campañas.

#### Scenario: Día de episodio
- **WHEN** el real del día supera 100 y el predicho también
- **THEN** el día cuenta como acierto para `recall` y para `precision`

#### Scenario: Sin episodios en el tramo
- **WHEN** el denominador de `recall` o `precision` es 0
- **THEN** no se escribe esa fila

#### Scenario: Matriz de confusión
- **WHEN** en 10 días hay 3 con real > 100 y predicho > 100, 1 con real > 100 y predicho ≤ 100, 2 con real ≤ 100 y predicho > 100, y 4 con ambos ≤ 100
- **THEN** `tp` 3, `fn` 1, `fp` 2, `tn` 4, `accuracy` 0.7, `recall` 0.75, `precision` 0.6 y `f1` 2·3/(2·3+2+1) = 0.667

#### Scenario: F1 sin denominador
- **WHEN** ningún día tiene real ni predicho > 100
- **THEN** no se escribe `f1`, y `accuracy` vale 1 con `tn` igual al total de días

#### Scenario: Campañas anteriores
- **WHEN** se reimporta la persistencia, LightGBM A o B sin reentrenar
- **THEN** su `metricas.parquet` trae las métricas nuevas con las mismas `recall` y `precision` de antes

