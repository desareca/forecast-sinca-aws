## ADDED Requirements

### Requirement: Cobertura de las páginas DMD
Las 5 páginas de DMD SHALL ofrecer toda campaña no descartada y no `FALLIDA` que tenga `zona/modos.parquet`, sin excluir por transformación. Diagnóstico → DMD SHALL ofrecer las que tengan además `zona/operadores.npz` y no sean log1p. Las campañas fuera de cada una SHALL listarse con su motivo (`sin modos DMD: modelo <x>`, `log1p: Σ SHAP + media ≠ y_pred (expm1)`, `sin operadores`). Una campaña log1p SHALL mostrar en las páginas DMD un aviso de que sus modos y operadores están en espacio log1p y no se comparan con los de su homóloga.

#### Scenario: Campaña log en las páginas DMD
- **GIVEN** una campaña con `modos.parquet` y `params.transformacion = "log1p"`
- **WHEN** se arma el selector de Resumen, Espectro, Estabilidad, Familias y Energía
- **THEN** aparece, con el aviso del espacio log1p

#### Scenario: Campaña log en Diagnóstico → DMD
- **GIVEN** la misma campaña
- **WHEN** se arma el selector de Diagnóstico → DMD
- **THEN** no aparece y su motivo es `log1p: Σ SHAP + media ≠ y_pred (expm1)`

#### Scenario: AE
- **GIVEN** una campaña AE sin `modos.parquet`
- **WHEN** se abre una página DMD
- **THEN** figura en "Fuera de esta sección" con `sin modos DMD: modelo ae_dmd`

### Requirement: Las páginas DMD leen el precálculo
Resumen, Espectro, Estabilidad, Familias, Energía y la pestaña DMD de Diagnóstico SHALL leer SHAP, empuje, condición, formas, emparejamientos, estabilidad, energía, reparto, espectro y resumen de `data/precalc/<campaña>/`, sin calcularlos al abrirse la página. Una página NO SHALL leer `operadores.npz` ni llamar a la imputación de meteo. Si falta un archivo, SHALL mostrar un error con el comando exacto de `scripts/precalc_dmd.py` y no calcular. Si `fuentes.json` indica que una fuente cambió, SHALL mostrar un aviso con las fuentes y el comando con `--forzar`, y seguir mostrando lo guardado. Las cifras SHALL ser las que daba el cálculo directo.

#### Scenario: Falta el precálculo
- **GIVEN** una campaña sin `data/precalc/<campaña>/shap.npz`
- **WHEN** se abre Diagnóstico → DMD
- **THEN** se muestra un error con `precalc_dmd.py <campaña>` y no se calcula

#### Scenario: Fuente cambiada
- **GIVEN** un `operadores.npz` con otra fecha de modificación que la de `fuentes.json`
- **WHEN** se abre una página de esa campaña
- **THEN** se muestra un aviso con `--forzar` y la página sigue mostrando lo guardado

#### Scenario: Sin cálculo al abrir
- **GIVEN** el precálculo completo de una campaña
- **WHEN** se abre cada página DMD
- **THEN** no se llama a `dmd_shap.cargar`, `empuje.calcular`, `modes.condicion` ni a la imputación de meteo

#### Scenario: Igual que el cálculo directo
- **GIVEN** el precálculo de una campaña y el cálculo directo con las mismas fuentes
- **WHEN** se comparan SHAP, empuje, condición y resumen
- **THEN** coinciden (atol 1e-6)

### Requirement: Las campañas con transformación no entran al SHAP
`listar_dmd` NO SHALL excluir por `params.transformacion`: las campañas log1p con `modos.parquet` SHALL entrar a las páginas DMD (con el aviso del espacio log1p). La pestaña DMD de Diagnóstico y el precálculo del SHAP SHALL excluir las campañas cuyo `zona/params.json` traiga `params.transformacion = "log1p"`, porque Σ SHAP + media = `y_pred` no vale con `expm1`. Sin ese archivo o sin ese campo NO SHALL filtrar. `listar` (Modelos) NO SHALL cambiar y las campañas log SHALL cargar ahí con la salida principal.

#### Scenario: Campaña log
- **WHEN** una campaña tiene `modos.parquet` y `params.transformacion = "log1p"`
- **THEN** `listar_dmd` la incluye, la pestaña de SHAP no, y `listar` sí

#### Scenario: Campaña sin transformación
- **WHEN** una campaña DMD no trae `transformacion`
- **THEN** `listar_dmd` y la pestaña de SHAP la incluyen como antes

## MODIFIED Requirements

### Requirement: Energía y método
Energía y método SHALL mostrar, por ventana, la energía GEC y la del resto del modo elegido, el número de condición de la matriz de modos y el reparto de energía por banda (%). La condición SHALL leerse del precálculo (`condicion.json`, calculada con `eig(K)` de cada ventana de `operadores.npz`, alineada con `modos.parquet` mediante `sinca.train.modos.ordered_indices`). NO SHALL haber bootstrap de energía ni de importancia. En las campañas con calendario SHALL mostrar además el empuje del calendario, leído del precálculo (`empuje.parquet`): por ventana (36 valid y `test`), la razón `‖B̃·c_t‖ / ‖Ã·x̃_t‖` en el estado reducido, con mediana y p5–p95 sobre las horas usables del tramo `valid` (el `test` en la 37ª), con `c_t` en z-score y la meteo reimputada con el `fit` de cada ventana. Sin calendario SHALL mostrar un aviso. Una ventana sin horas usables SHALL quedar vacía, sin error.

#### Scenario: Reparto
- **GIVEN** energías de modos repartidas en las bandas diario, semidiario, lento y otras
- **WHEN** se calcula el reparto
- **THEN** suma 100 % por ventana

#### Scenario: Condición
- **GIVEN** un `K` diagonalizable con autovectores ortogonales
- **WHEN** se calcula la condición
- **THEN** vale 1

#### Scenario: Empuje del calendario
- **GIVEN** `Ã = 0` y `B̃c_t` de norma 1 en las horas de una ventana
- **WHEN** se calcula la razón
- **THEN** es muy grande (o infinita) y mediana y p5–p95 se calculan sobre las horas finitas; con `B̃ = 0` la razón es 0

#### Scenario: Campaña sin calendario
- **GIVEN** una campaña con `entradas = []` o `["meteo"]`
- **WHEN** se abre Energía y método
- **THEN** el empuje del calendario muestra un aviso y el resto de la página se ve igual

### Requirement: Importancia DMD
La pestaña DMD de Diagnóstico SHALL mostrar el SHAP lineal exacto de la predicción del test, leído del precálculo (`shap.npz`). El script SHALL calcularlo con el `K`, `B` y la base de la ventana `test` (`operadores.npz`) y los estados de las horas del test (`validated/`, regla estricta de D28; con meteo, la meteo imputada que guardó el job en `zona/meteo_test.parquet` sin llamar a la imputación; si la campaña no la trae (011), reimputada con el código del job: `ventana_data`, `fit` = train del test). Los grupos SHALL ser: MP, serie × retardo (0–5, 6–23, 24–47, 48–71, 72–95, 96–119 y 120–143 h; los que no existen con `h` menor se recortan); meteo, uno por serie sumando sus `m` retardos (`retardos_meteo` de `zona/params.json`; 24 si falta); y calendario, hora, día de la semana, feriado y GEC (`B̃·c` del rollout de 24 h). El valor base es el estado 0 y `c` = 0 en z-score (la media del train de la ventana), de modo que Σ SHAP + media de la serie = `y_pred`, tanto el recalculado (`dmdc.predict_range`) como el `predictions.parquet` del job. SHALL mostrar el % por salida y los µg/m³, un heatmap salida × entrada (%, con las columnas de meteo y calendario si la campaña las tiene), barras por retardo y la tabla de aporte propio frente a las otras 5 series, ambas solo sobre MP y con el % sobre el total de la salida, y una nota de una línea con las diferencias frente a LightGBM. Un caption SHALL dar el reparto MP / meteo / calendario. Si `media`/`desv` (o `cmedia`/`cdesv`) de `validated/` no calzan con `operadores.npz` (tolerancia 1e-6), el script NO SHALL escribir el SHAP y SHALL informarlo; la página SHALL mostrar el error de precálculo faltante. La página NO SHALL calcular al abrirse. NO SHALL haber SHAP de LightGBM, de AE+DMD ni de campañas log1p.

#### Scenario: Suma exacta
- **GIVEN** la ventana `test` de una campaña DMD, con o sin meteo y calendario
- **WHEN** se suman los SHAP de todos los grupos y la media del train de la serie
- **THEN** el resultado iguala `y_pred` del test (`dmdc.predict_range`; tolerancia numérica ≈ 1e-6) en cada hora usable y salida

#### Scenario: Suma exacta frente al job
- **GIVEN** la ventana `test` de una campaña DMD y el `predictions.parquet` de cada serie (tramo `test`) escrito por el job
- **WHEN** se suman los SHAP de todos los grupos y la media del train de la serie, y se comparan por `timestamp` con el `y_pred` del job
- **THEN** el conjunto de horas es el mismo en ambos sentidos (por serie, las horas del SHAP con target finito son exactamente las filas del job: ninguna del job falta en el SHAP y ninguna del SHAP con target falta en el job) y los valores coinciden (atol 1e-6 µg/m³ con datos sintéticos; en las campañas reales, 1e-4 µg/m³ por diferencias de BLAS). Esto cubre la meteo reimputada, que la guardia de calce (`media`/`desv`) no ve

#### Scenario: Suma exacta con el SHAP leído
- **GIVEN** el `shap.npz` de una campaña, leído por el dashboard
- **WHEN** se suman los SHAP de todos los grupos y la media
- **THEN** el resultado iguala `predicho` y el `y_pred` del job, igual que el cálculo directo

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
- **WHEN** corre el script de precálculo
- **THEN** no escribe `shap.npz`, informa el motivo y la pestaña muestra el error de precálculo faltante

#### Scenario: Meteo guardada
- **GIVEN** una campaña con `zona/meteo_test.parquet`
- **WHEN** corre el script de precálculo
- **THEN** el SHAP usa esa meteo, no llama a la imputación y la suma exacta se cumple contra `predictions.parquet` del job

#### Scenario: Campaña de 011
- **GIVEN** una campaña sin `zona/meteo_test.parquet` ni `retardos_meteo`
- **WHEN** corre el script de precálculo
- **THEN** la meteo se reimputa con el código del job y los retardos de meteo son 24, con el mismo resultado que antes de este change

#### Scenario: Meteo con 48 retardos
- **GIVEN** una campaña con `retardos_meteo` = 48
- **WHEN** se arman los grupos de meteo
- **THEN** hay uno por serie sumando sus 48 retardos y la suma exacta se cumple

## REMOVED Requirements

### Requirement: Las campañas con transformación no entran a las páginas DMD
**Reason**: reemplazado por "Las campañas con transformación no entran al SHAP": las log1p entran a las páginas DMD y solo quedan fuera del SHAP.
**Migration**: usar `listar_dmd` sin filtro por transformación y el filtro de log1p solo en Diagnóstico → DMD y en el precálculo del SHAP.
