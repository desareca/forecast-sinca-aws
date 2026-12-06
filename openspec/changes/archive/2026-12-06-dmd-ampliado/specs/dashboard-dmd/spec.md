## MODIFIED Requirements

### Requirement: Importancia DMD
La pestaña DMD de Diagnóstico SHALL calcular el SHAP lineal exacto de la predicción del test con el `K`, `B` y la base de la ventana `test` (`operadores.npz`) y los estados de las horas del test (`validated/`, regla estricta de D28; con meteo, la meteo imputada que guardó el job en `zona/meteo_test.parquet` sin llamar a la imputación; si la campaña no la trae (011), reimputada en local con el código del job: `ventana_data`, `fit` = train del test). Los grupos SHALL ser: MP, serie × retardo (0–5, 6–23, 24–47, 48–71, 72–95, 96–119 y 120–143 h; los que no existen con `h` menor se recortan); meteo, uno por serie sumando sus `m` retardos (`retardos_meteo` de `zona/params.json`; 24 si falta); y calendario, hora, día de la semana, feriado y GEC (`B̃·c` del rollout de 24 h). El valor base es el estado 0 y `c` = 0 en z-score (la media del train de la ventana), de modo que Σ SHAP + media de la serie = `y_pred`, tanto el recalculado en local (`dmdc.predict_range`) como el `predictions.parquet` del job. SHALL mostrar el % por salida y los µg/m³, un heatmap salida × entrada (%, con las columnas de meteo y calendario si la campaña las tiene), barras por retardo y la tabla de aporte propio frente a las otras 5 series, ambas solo sobre MP y con el % sobre el total de la salida, y una nota de una línea con las diferencias frente a LightGBM. Un caption SHALL dar el reparto MP / meteo / calendario. Si `media`/`desv` (o `cmedia`/`cdesv`) de `validated/` no calzan con `operadores.npz` (tolerancia 1e-6), SHALL mostrar un error y no el gráfico. El cálculo SHALL ser al vuelo con caché. NO SHALL haber SHAP de LightGBM ni de AE+DMD.

#### Scenario: Suma exacta
- **GIVEN** la ventana `test` de una campaña DMD, con o sin meteo y calendario
- **WHEN** se suman los SHAP de todos los grupos y la media del train de la serie
- **THEN** el resultado iguala `y_pred` del test (`dmdc.predict_range`; tolerancia numérica ≈ 1e-6) en cada hora usable y salida

#### Scenario: Suma exacta frente al job
- **GIVEN** la ventana `test` de una campaña DMD y el `predictions.parquet` de cada serie (tramo `test`) escrito por el job
- **WHEN** se suman los SHAP de todos los grupos y la media del train de la serie, y se comparan por `timestamp` con el `y_pred` del job
- **THEN** el conjunto de horas es el mismo en ambos sentidos (por serie, las horas del SHAP con target finito son exactamente las filas del job: ninguna del job falta en el SHAP y ninguna del SHAP con target falta en el job) y los valores coinciden (atol 1e-6 µg/m³ con datos sintéticos; en las campañas reales, 1e-4 µg/m³ por diferencias de BLAS). Esto cubre la meteo reimputada, que la guardia de calce (`media`/`desv`) no ve

#### Scenario: Porcentaje por salida
- **GIVEN** los aportes absolutos de una salida
- **WHEN** se normalizan
- **THEN** suman 100 % sumando todos los grupos (MP, meteo y calendario)

#### Scenario: Grupos de retardo
- **GIVEN** `h = 72`, `h = 96`, `h = 48`, `h = 144` y `h = 24`
- **WHEN** se agrupan los retardos
- **THEN** quedan 4 grupos (0–5, 6–23, 24–47, 48–71 h), 5 (suma 72–95 h), 3 (0–5, 6–23, 24–47 h), 7 (suma 72–95, 96–119 y 120–143 h) y 2 (0–5 y 6–23 h)

#### Scenario: Grupos con meteo y calendario
- **GIVEN** una campaña con meteo (5 series) y calendario
- **WHEN** se arman los grupos
- **THEN** hay los de MP, 5 de meteo (uno por serie) y 4 de calendario (hora, día de la semana, feriado, GEC)

#### Scenario: Datos locales distintos
- **GIVEN** un `validated/` cuya media de MP del train difiere de `operadores.npz`
- **WHEN** se abre la pestaña
- **THEN** se muestra un error y no el gráfico

#### Scenario: Meteo guardada
- **GIVEN** una campaña con `zona/meteo_test.parquet`
- **WHEN** se abre la pestaña
- **THEN** el SHAP usa esa meteo, no llama a la imputación y la suma exacta se cumple contra `predictions.parquet` del job

#### Scenario: Campaña de 011
- **GIVEN** una campaña sin `zona/meteo_test.parquet` ni `retardos_meteo`
- **WHEN** se abre la pestaña
- **THEN** la meteo se reimputa en local y los retardos de meteo son 24, con el mismo resultado que antes de este change

#### Scenario: Meteo con 48 retardos
- **GIVEN** una campaña con `retardos_meteo` = 48
- **WHEN** se arman los grupos de meteo
- **THEN** hay uno por serie sumando sus 48 retardos y la suma exacta se cumple
