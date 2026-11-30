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
Test SHALL mostrar, por serie, el valor real contra el predicho de cada modelo (horario, con barra de rango y línea de umbral del contaminante) y el `rmse_pond` por mes del tramo test, por modelo.

#### Scenario: Error por mes
- **GIVEN** predicciones de test en varios meses
- **WHEN** se calcula el error mensual
- **THEN** hay un valor por mes y por modelo, calculado con la misma métrica de `compare`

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
