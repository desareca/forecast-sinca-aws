# dashboard-modelos Specification

## Purpose
Sección Modelos del dashboard (008): selector de campañas, base de horas comunes o todas, y las páginas Resumen, Ventanas, Test, Episodios y Diagnóstico. Lee `data/training/` sin escribir y respeta los descartes (D24).
## Requirements
### Requirement: Selector de campañas
La barra lateral de Modelos SHALL ofrecer un multiselect con las carpetas de `data/training/` que tengan `metricas.parquet` y `resumen.json`, excluyendo las campañas descartadas (campaña o algún run, D24) y las de estado `FALLIDA`. El estado SHALL leerse de `resumen.json` o, si falta, derivarse de `corridas`. La lectura SHALL aceptar `resumen.json` doble codificado. Por defecto SHALL preseleccionar `persistencia-20261127-2352`, `lightgbm-a-20261128-1127` y `lightgbm-b-20261128-1128` si existen. La selección SHALL persistir entre las páginas de Modelos.

#### Scenario: Campaña descartada
- **GIVEN** una campaña con `descartes.json` que la descarta
- **WHEN** se arma el selector
- **THEN** no aparece

#### Scenario: Sin resumen
- **GIVEN** una carpeta con `metricas.parquet` pero sin `resumen.json`
- **WHEN** se arma el selector
- **THEN** no aparece

#### Scenario: Estado derivado
- **GIVEN** un `resumen.json` sin `estado` y con una corrida `FAILED` y las demás `SUCCEEDED`
- **WHEN** se lee el estado
- **THEN** es `PARCIAL`

#### Scenario: Doble codificado
- **GIVEN** un `resumen.json` que es un string JSON con el documento dentro
- **WHEN** se lee
- **THEN** se obtienen las corridas igual que en un `resumen.json` normal

### Requirement: Horas comunes o todas
La barra lateral de Modelos SHALL ofrecer "comunes" (por defecto) y "todas". "Todas" SHALL usar `metricas.parquet` y las predicciones de cada campaña. "Comunes" SHALL calcularse al vuelo con `sinca.train.compare` sobre las campañas seleccionadas, con caché; con una sola campaña SHALL equivaler a "todas". Un `CompareError` SHALL mostrarse como error de la página, sin excepción. Las páginas SHALL leer `data/training/` sin escribir.

#### Scenario: Comunes por defecto
- **WHEN** se abre Modelos con la selección por defecto
- **THEN** las métricas salen de `compare.build` y las páginas con predicciones usan solo las horas comunes

#### Scenario: Una campaña
- **WHEN** se selecciona una sola campaña con "comunes"
- **THEN** los valores son los de "todas"

#### Scenario: Error de comparación
- **WHEN** `compare` lanza `CompareError` con la selección
- **THEN** la página muestra el mensaje y no se cae

### Requirement: Resumen de modelos
Resumen SHALL mostrar una tarjeta por campaña (estado, `rmse_pond` de test, diferencia contra la persistencia y `rmse_pond` de valid), la tabla de `rmse_pond` (6 series y promedio por modelo, con valid media ± sd y test), la grilla de `rmse`, `mae`, `sesgo`, `rmse_picos` y `sesgo_picos`, y el bloque `icap_zona` (rmse, recall y precisión). Resaltará el mejor por fila y por tramo (en sesgo, el más cercano a 0). La sd de valid SHALL calcularse desde las ventanas (`ddof=1`). El promedio SHALL ser la media de las series con valor, mostrado "x (k/6)". El tramo `ref` NO SHALL mostrarse.

#### Scenario: Cifras del baseline
- **GIVEN** las tres campañas del baseline con horas comunes
- **WHEN** se calcula el promedio de `rmse_pond`
- **THEN** valid vale 18.46 / 19.41 / 19.28 y test 25.11 / 23.58 / 23.26 (persistencia / A / B)

#### Scenario: Promedio de picos
- **GIVEN** `rmse_picos` con valor en 4 de las 6 series
- **WHEN** se calcula el promedio
- **THEN** es la media de esas 4 y se muestra "x (4/6)"

#### Scenario: Mejor en sesgo
- **GIVEN** sesgos de -3, +1 y +8 en la misma fila
- **WHEN** se resalta el mejor
- **THEN** es +1

### Requirement: Ventanas
Ventanas SHALL graficar, por modelo, una línea sobre las 36 ventanas valid con la banda GEC, filtrable por serie (o promedio) y por métrica, y una tabla con las 5 ventanas de mayor error (en sesgo, por valor absoluto).

#### Scenario: Mayor error
- **GIVEN** una serie con errores conocidos por ventana
- **WHEN** se piden las 5 de mayor error
- **THEN** salen ordenadas de mayor a menor

### Requirement: Test
Test SHALL mostrar, por serie, el valor real contra el predicho de cada modelo (horario, con barra de rango y línea de umbral del contaminante) y la vista por mes del tramo test. La vista por mes SHALL ofrecer la serie (una de las 6 o `zona`, la media de las series con valor con `k/6`) y la métrica (`rmse_pond`, `rmse`, `sesgo` o `f1` del `ICAP_zona`), como tabla campañas × mes y como barras agrupadas, calculadas con la misma métrica y umbral que `compare`. Con `f1` SHALL mostrar junto a cada mes los días de episodio (días con `ICAP_zona` real > 100) y los días totales; sin días de episodio el F1 queda vacío. Cada mes SHALL llevar la marca `GEC`, `parcial` o `fuera` según cuántos de sus días caen entre `GEC_START` y `GEC_END`.

#### Scenario: Error por mes
- **GIVEN** predicciones de test en varios meses
- **WHEN** se calcula el error mensual
- **THEN** hay un valor por mes y por modelo, calculado con la misma métrica de `compare`

#### Scenario: F1 con días de episodio
- **GIVEN** un mes del test con 3 días de `ICAP_zona` real > 100, 2 bien clasificados y 1 no
- **WHEN** se elige `f1`
- **THEN** el mes muestra 3 días de episodio y el F1 de la clasificación del mes

#### Scenario: Mes sin episodios
- **GIVEN** un mes sin días de `ICAP_zona` real > 100
- **WHEN** se elige `f1`
- **THEN** el F1 queda vacío y los días de episodio valen 0

#### Scenario: Marca de época
- **GIVEN** los meses de enero, mayo y septiembre
- **WHEN** se arma la vista por mes
- **THEN** quedan marcados `fuera`, `GEC` y `parcial`

### Requirement: Episodios por modelo
Episodios SHALL calcular, por modelo y tramo (`valid` | `test`), la matriz de confusión diaria de `ICAP_zona > 100` con la definición de `aggregate.episode_rows` (hora 23:00, solo horas con las 6 series), y mostrar recall, precisión, F1, accuracy, tasa de falsas alarmas y conteos, una franja diaria (acierto, perdido, falsa alarma, normal) y la tabla de días con fallo, filtrable por modelo. Recall y precisión SHALL coincidir con las filas `icap_zona` de `metricas.parquet` en "todas".

#### Scenario: KPIs
- **GIVEN** una matriz con TP 8, FN 2, FP 4 y TN 86
- **WHEN** se calculan los KPIs
- **THEN** recall 0.80, precisión 0.667, F1 0.727, accuracy 0.94 y tasa de falsas alarmas 4/90

#### Scenario: Coincide con metricas.parquet
- **GIVEN** una campaña con las 6 series y "todas"
- **WHEN** se calculan recall y precisión de `valid` y `test`
- **THEN** son iguales a las filas `recall` y `precision` de `icap_zona`

#### Scenario: Sin icap_zona
- **GIVEN** una campaña sin las 6 series
- **WHEN** se abre Episodios
- **THEN** la página avisa que esa campaña no tiene `icap_zona`

### Requirement: Diagnóstico
Diagnóstico SHALL tener dos pestañas: LightGBM y DMD. LightGBM SHALL conservar sin cambios su comportamiento: listar solo las campañas con `diagnostico.json` y mostrar cada bloque solo si el json lo trae (importancia de variables en % por serie con campañas lado a lado, features excluidas con su cobertura y la tabla de configuraciones ordenada por puntaje con la elegida marcada, filtrable por serie). DMD SHALL listar solo las campañas con `zona/operadores.npz` y mostrar la importancia por SHAP lineal (requirement `Importancia DMD` de `dashboard-dmd`). Una pestaña sin campañas aplicables SHALL avisarlo sin error.

#### Scenario: Persistencia
- **GIVEN** la persistencia seleccionada sin `diagnostico.json`
- **WHEN** se abre la pestaña LightGBM
- **THEN** no aparece en la página y no hay error

#### Scenario: Importancia en porcentaje
- **GIVEN** una importancia cruda de 3 variables con 50, 30 y 20
- **WHEN** se normaliza
- **THEN** suman 100 % por serie

#### Scenario: Pestaña DMD
- **GIVEN** una campaña DMD con `zona/operadores.npz`
- **WHEN** se abre la pestaña DMD
- **THEN** muestra su importancia SHAP y la pestaña LightGBM no cambia

#### Scenario: Sin campañas DMD
- **GIVEN** solo campañas LightGBM seleccionadas
- **WHEN** se abre la pestaña DMD
- **THEN** avisa que no hay campañas DMD y no lanza excepción

### Requirement: Descriptivo de campañas y grupos
Cada opción del selector de campañas de Modelos, DMD y AE SHALL mostrar el nombre sin el sufijo `-AAAAMMDD-HHMM` y un descriptivo (modelo, entradas y variante) leído de `campaign.json` y `zona/params.json`; el valor de la opción SHALL seguir siendo el nombre completo. Cada grupo SHALL mostrar la fecha y el descriptivo de las familias que contiene con su cantidad. NO SHALL haber un mapa manual de fechas. Un campo ausente o desconocido SHALL omitir esa parte, sin error.

#### Scenario: Campaña AE con búsqueda GEC
- **GIVEN** `campaign.json` con `modelo = "ae_dmd"`, `encoder = "mlp"`, `beta = 0.5`, `entradas = ["meteo"]` y `busqueda = "gec"`
- **WHEN** se arma la opción del selector
- **THEN** muestra `AE MLP · β 0,5 · meteo · búsqueda GEC` junto al nombre

#### Scenario: Grupo con dos changes
- **GIVEN** el grupo `2026-12-07` con 4 campañas `ae-dmd-gec` y 3 con `log1p`
- **WHEN** se arma el selector de grupos
- **THEN** la opción muestra la fecha y las dos familias con 4 y 3

#### Scenario: Sin campaign.json
- **GIVEN** una carpeta sin `campaign.json`
- **WHEN** se arma su opción
- **THEN** se muestra solo el nombre

### Requirement: Cobertura con motivo
Cada sección (Modelos, DMD, Diagnóstico → DMD, AE) SHALL tener una regla de pertenencia y SHALL repartir toda campaña no descartada y no `FALLIDA` entre las incluidas y las excluidas. Las excluidas SHALL listarse en la barra lateral, en un expander "Fuera de esta sección", con el motivo en una línea. Las campañas descartadas (D24) NO SHALL listarse.

#### Scenario: Partición completa
- **GIVEN** un conjunto de campañas de todos los modelos
- **WHEN** se calcula la cobertura de cada sección
- **THEN** incluidas + excluidas = las campañas no descartadas y no `FALLIDA`, sin repetidas

#### Scenario: Motivo visible
- **GIVEN** una campaña LightGBM y la sección DMD
- **WHEN** se abre una página DMD
- **THEN** el expander lista la campaña con `sin modos DMD: modelo lightgbm_b`

### Requirement: Variantes `@bc` como campañas
El selector de Modelos SHALL ofrecer `<campaña>@bc` para toda campaña con `predictions_bc.parquet` y `metrics_bc.json` en todos sus runs. El estado SHALL ser el de la campaña base. Todas las páginas de Modelos con predicciones o tabla SHALL aceptarlas, en horas comunes y en todas. En "todas" las métricas SHALL calcularse con las predicciones alternas, no con `metricas.parquet`. Una campaña sin esas salidas NO SHALL ofrecer la variante.

#### Scenario: Campaña log
- **GIVEN** una campaña con `predictions_bc.parquet` y `metrics_bc.json` en sus 6 runs
- **WHEN** se arma el selector
- **THEN** aparecen la campaña y `<campaña>@bc`

#### Scenario: Sin salida alterna
- **GIVEN** una campaña sin `predictions_bc.parquet`
- **WHEN** se arma el selector
- **THEN** no aparece `@bc`

#### Scenario: @bc sola en todas las horas
- **WHEN** se elige solo `<campaña>@bc` con base "todas"
- **THEN** la tabla se calcula con sus predicciones alternas y no falla por falta de `metricas.parquet`

### Requirement: GEC y fuera de GEC
La página Época y nivel SHALL mostrar, por campaña seleccionada, zona (GEC y fuera) y tramo (`valid` con las 36 ventanas juntas, `test` y `ref`), `rmse_pond`, `rmse`, `sesgo`, `rmse_picos`, `sesgo_picos` y la clasificación del `ICAP_zona` (`tp`, `fp`, `fn`, `tn`, `dias`, `f1`), sobre las horas comunes de la selección (con una sola campaña, todas sus horas). La zona SHALL ser GEC si el mes y día locales de la fila `t` están entre `GEC_START` y `GEC_END`. NO SHALL escribir en `data/`.

#### Scenario: Reparto por zona
- **GIVEN** predicciones con filas en julio y en octubre
- **WHEN** se calcula el reparto
- **THEN** las de julio van a GEC y las de octubre a fuera de GEC

#### Scenario: Igual que gec.build
- **GIVEN** las mismas campañas que una corrida de `scripts/split_gec.py`
- **WHEN** se abre la página
- **THEN** los valores coinciden con los de `gec.build`

### Requirement: Sesgo por nivel de concentración
La página Época y nivel SHALL mostrar el sesgo por nivel de concentración, con el nivel = 100 × `y_true` / umbral del contaminante (MP2.5 50, MP10 150), en los intervalos `[0, 25)`, `[25, 50)`, `[50, 100)`, `[100, 150)` y `[150, ∞)` (%). Por serie, campaña y tramo SHALL calcular `n` horas, el sesgo medio (ŷ − y, µg/m³) y el sesgo % = Σ(ŷ − y) / Σy × 100; el valor mostrado SHALL ser la media de las series con valor con `k/6`. La vista por defecto SHALL ser µg/m³ y el % una alternativa. La página SHALL llevar escrita la advertencia de que el nivel se asigna con el valor real y que por eso el sesgo sale negativo en los niveles altos aun sin sesgo del modelo.

#### Scenario: Niveles
- **GIVEN** una serie MP2.5 (umbral 50) con `y_true` 10, 20, 40, 60 y 80
- **WHEN** se asignan los niveles
- **THEN** los valores son 20, 40, 80, 120 y 160 % del umbral y quedan en `[0, 25)`, `[25, 50)`, `[50, 100)`, `[100, 150)` y `[150, ∞)`, uno en cada intervalo

#### Scenario: Sesgo
- **GIVEN** un nivel con `y_true` 100 y 200 y `y_pred` 90 y 160
- **WHEN** se calcula
- **THEN** el sesgo vale −25 µg/m³ y −16,7 %

#### Scenario: Nivel sin horas
- **GIVEN** un tramo sin horas en un nivel
- **WHEN** se muestra
- **THEN** el valor queda vacío con `n = 0`, sin error

### Requirement: Combinación por época
La página Época y nivel SHALL permitir elegir una campaña A (en GEC) y una B (fuera de GEC), cualquier par del selector (incluye `@bc`). La predicción combinada SHALL tomar `y_pred` de A en las filas GEC y de B en las demás, sobre las horas comunes de A y B, con la zona por la hora local de la fila `t`. SHALL mostrar, en `valid`, `test` y `ref`, las métricas de la combinación, de A sola y de B sola sobre esas mismas horas. Se calcula al vuelo y NO SHALL guardarse. La página SHALL avisar que elegir el par mirando el test lo contamina.

#### Scenario: Elección por fila
- **GIVEN** A con `y_pred` 1 y B con `y_pred` 2 en todas las horas, una fila de julio y una de octubre
- **WHEN** se combina
- **THEN** la de julio vale 1 (A, GEC) y la de octubre vale 2 (B, fuera)

#### Scenario: Horas comunes
- **GIVEN** A y B con horas distintas
- **WHEN** se combina
- **THEN** la combinación, A y B se evalúan sobre las horas presentes en ambas

#### Scenario: A igual a B
- **WHEN** se elige la misma campaña como A y B
- **THEN** la combinación da las mismas métricas que la campaña sola

