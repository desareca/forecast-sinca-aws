# dashboard-ae Specification

## Purpose
TBD - created by archiving change dashboard-ae-dmd. Update Purpose after archive.
## Requirements
### Requirement: Sección AE y selector
El menú SHALL tener una sección AE, después de DMD, con las páginas Reconstrucción, Entrenamiento y Configs. El selector (grupo y campaña, con el descriptivo) SHALL ofrecer toda campaña no descartada y no `FALLIDA` con `modelo = ae_dmd` y `zona/reconstruccion.parquet`, incluidas las log1p. Las demás SHALL listarse en "Fuera de esta sección" con `no es AE`. Reconstrucción SHALL permitir varias campañas; Entrenamiento y Configs, una. Solo lectura.

#### Scenario: Doce campañas AE
- **GIVEN** las 12 campañas AE (6 de `ae-dmd`, 4 de `ae-dmd-gec` y 2 log1p)
- **WHEN** se arma el selector de AE
- **THEN** aparecen las 12 y no las DMD, LightGBM ni persistencia

#### Scenario: Campaña no AE
- **GIVEN** una campaña DMDc
- **WHEN** se abre una página de AE
- **THEN** figura en "Fuera de esta sección" con `no es AE`

### Requirement: Reconstrucción por serie
Reconstrucción SHALL mostrar, por serie, el valor real de MP contra el reconstruido de cada campaña elegida en µg/m³ (tramo test, con rango deslizable), y el `rmse` y el sesgo por mes por serie. El índice de tiempo SHALL armarse con `periods = filas` de `reconstruccion.parquet` desde el inicio del test de la partición y SHALL verificarse que cubre las horas del tramo `test` de `predictions.parquet`; si no calza, SHALL mostrar un error. El valor real SHALL salir de `validated/`. La reconstrucción de valid NO SHALL ofrecerse: ninguna campaña la guarda y la página SHALL decirlo. En las campañas log1p, la reconstrucción SHALL leerse como está (ya en µg/m³) y `rmse_rec` SHALL rotularse como z-log, no comparable con el de su homóloga.

#### Scenario: Índice de tiempo
- **GIVEN** un `reconstruccion.parquet` de 7800 filas y un test que parte el 2026-01-01 00:00
- **WHEN** se arma el índice
- **THEN** va de 2026-01-01 00:00 en pasos de 1 h y cubre todas las horas del tramo `test` de `predictions.parquet`

#### Scenario: Índice que no calza
- **GIVEN** un `reconstruccion.parquet` que no cubre las horas del test
- **WHEN** se abre la página
- **THEN** se muestra un error y no el gráfico

#### Scenario: Valid
- **WHEN** se abre Reconstrucción
- **THEN** solo se ve el test y un texto dice que valid no está guardada

#### Scenario: Error mensual
- **GIVEN** un real y un reconstruido con error constante de 2 µg/m³ en un mes
- **WHEN** se calcula el error mensual
- **THEN** el `rmse` del mes vale 2 y el sesgo vale +2 o −2 según el signo

### Requirement: Curvas de entrenamiento
Entrenamiento SHALL mostrar, de las campañas fijas (`ae-dmd` y log1p), las curvas por época del test (`entrenamiento.json`: `rec` y `pred` por semilla; los nulos de `pred` con β = 0 quedan vacíos). En `ae-dmd-gec` SHALL además mostrar (`curvas.json`): la curva de un (d, ventana, semilla) elegido con el `rmse_pond` por ridge, la mejor época, las bajadas de lr y la época de parada; el histograma de las mejores épocas y de las épocas totales de la búsqueda y del reajuste; y las épocas del test (E) y la época de su bajada de lr. Sin `curvas.json` SHALL mostrar solo lo de `entrenamiento.json`.

#### Scenario: Parada marcada
- **GIVEN** una curva de `curvas.json` con `epocas = 20`, `mejor_epoca = 15` y `baja_lr = [8]`
- **WHEN** se muestra
- **THEN** quedan marcadas la época 15 (mejor), la 8 (baja de lr) y la 20 (parada)

#### Scenario: Campaña fija
- **GIVEN** una campaña de `ae-dmd` sin `curvas.json`
- **WHEN** se abre Entrenamiento
- **THEN** se ven las curvas de `entrenamiento.json` por semilla y no las de la búsqueda

#### Scenario: Pred nula
- **GIVEN** `pred` con valores nulos (β = 0)
- **WHEN** se grafica
- **THEN** la curva de `pred` queda vacía y `rec` se ve completa

### Requirement: Configs de la búsqueda
Configs SHALL mostrar la tabla de `configs.json` de la campaña: config (d y ridge), `puntaje`, `f1`, `tp`, `fp`, `fn`, `dias`, `rmse_rec`, `lambda_max`, `mejor_epoca_mediana` (si existe), `en_tolerancia` y `elegida`; y `control_test` (la mejor por `rmse_pond` frente a la elegida, con `rmse_pond` y F1 del test). La elegida SHALL ir marcada.

#### Scenario: Tabla de la búsqueda
- **GIVEN** un `configs.json` de `ae-dmd-gec` con 9 configs
- **WHEN** se abre Configs
- **THEN** la tabla tiene 9 filas, con la elegida marcada y la columna `mejor_epoca_mediana`

#### Scenario: Sin mejor época
- **GIVEN** un `configs.json` de `ae-dmd` con 12 configs sin `mejor_epoca_mediana`
- **WHEN** se abre Configs
- **THEN** la tabla tiene 12 filas y esa columna no aparece

