## ADDED Requirements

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

## MODIFIED Requirements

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
