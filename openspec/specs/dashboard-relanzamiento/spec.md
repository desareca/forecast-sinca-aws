# dashboard-relanzamiento Specification

## Purpose
TBD - created by archiving change dashboard-relanzamiento. Update Purpose after archive.
## Requirements
### Requirement: Lista de modelos visibles

El dashboard SHALL mostrar solo los modelos de `config/dashboard-modelos.json`, un JSON versionado y editable por el operador con `visibles` (nombres de `campaign.json.nombre`, con `@x5` donde corresponda) y `sin_selector` (los visibles sin selector de calibración). Todo lo que no esté en `visibles` SHALL quedar oculto en todas las secciones, sin motivo ni expander. Cada nombre SHALL resolverse a la carpeta más nueva de `data/training/` con ese `campaign.json.nombre` que no esté descartada (D24). Un nombre sin carpeta SHALL avisarse y omitirse. El archivo inicial SHALL traer 20 visibles: `rl-ae-mlp`, `rl-ae-mlp-cal`, `rl-ae-conv`, `rl-khp-modal`, `rl-khp-modal@x5`, `rl-khp-ridge`, `rl-khp-ridge@x5`, las 10 DMD/DMDc de D67, `lightgbm-a`, `lightgbm-b` y `persistencia`; y 6 en `sin_selector`: `dmd-con-pesos`, `dmd-cal-con-pesos`, `dmd-meteo-con-pesos`, `lightgbm-a`, `lightgbm-b` y `persistencia`.

#### Scenario: Visibles
- **GIVEN** el archivo inicial y las campañas de `data/training/`
- **WHEN** se arma el selector de Modelos
- **THEN** aparecen 20 modelos y ninguna campaña `cal-*`, `calep-*`, `khp-*`, `koop-*` ni `aedmd*`

#### Scenario: Repetida
- **GIVEN** `dmd-con-pesos-20261129-0055` (descartada) y `-0127`
- **WHEN** se resuelve `dmd-con-pesos`
- **THEN** la carpeta es `-0127`

#### Scenario: Nombre sin carpeta
- **GIVEN** un nombre de `visibles` sin carpeta
- **WHEN** se arma el selector
- **THEN** se avisa y el resto aparece

### Requirement: Selector de calibración

Cada modelo SHALL aparecer una vez, sin calibrar por defecto. Bajo el multiselect de la barra lateral de Modelos y de Calibración, cada modelo elegido que no esté en `sin_selector` SHALL tener un selector `sin calibrar` / `V0` / `V2+V4+V1`, que SHALL resolverse a las salidas `predictions.parquet`, `predictions_v0.parquet` y `predictions_v241.parquet` de la campaña (en `@x5`: `predictions_x5.parquet`, `predictions_x5_v0.parquet` y `predictions_x5_v241.parquet`). Los modelos en `sin_selector` NO SHALL tener selector. `@bc` NO SHALL mostrarse. La elección SHALL persistir entre páginas. Las comparaciones entre modelos SHALL abrir en horas comunes, con el radio `Comunes` / `Todas las horas`.

#### Scenario: Modelo con selector
- **GIVEN** `rl-khp-ridge@x5` elegido y el selector en V0
- **WHEN** se cargan las predicciones
- **THEN** se lee `predictions_x5_v0.parquet` y el modelo aparece una vez

#### Scenario: Modelo sin selector
- **GIVEN** `dmd-con-pesos` elegido
- **WHEN** se arma la barra lateral
- **THEN** no hay selector de calibración y se lee `predictions.parquet`

#### Scenario: Persistencia entre páginas
- **GIVEN** `rl-ae-mlp` en V2+V4+V1 en Resumen
- **WHEN** se abre Ventanas
- **THEN** sigue en V2+V4+V1

#### Scenario: Horas comunes por defecto
- **WHEN** se abre Modelos por primera vez
- **THEN** la base es `Comunes`

### Requirement: Resumen de Calibración por versión

Calibración SHALL ofrecer los 14 modelos con selector. Resumen SHALL mostrar por modelo tres filas (sin calibrar, V0, V2+V4+V1), en las horas comunes de las tres versiones, con valid y test de: `rmse_pond`, F1, `fn`, `fp`, `rmse` (sin ponderar), `sesgo`, `sesgo_picos`, `recall` y `precision`; y la diferencia de V0 y de V2+V4+V1 contra sin calibrar en `rmse_pond` y F1 con IC 95 % por bloques de semanas (`bootstrap_diferencia`, semilla 0, 1000 réplicas). NO SHALL mostrar veredicto D65 ni G2. `rmse_pond` y F1 SHALL coincidir (±0,01) con `data/comparacion/calibracion-offline.parquet`.

#### Scenario: Tres versiones
- **GIVEN** `rl-ae-mlp`
- **WHEN** se abre Resumen
- **THEN** hay tres filas con las mismas horas comunes y las columnas pedidas en valid y test

#### Scenario: Cifras de la tabla offline
- **GIVEN** `dmd-sin-pesos`
- **WHEN** se calculan sus métricas
- **THEN** `rmse_pond` y F1 de valid y test coinciden (±0,01) con `calibracion-offline.parquet`

#### Scenario: Diferencia con IC
- **GIVEN** una versión idéntica a sin calibrar
- **WHEN** se calcula la diferencia
- **THEN** vale 0 y el IC incluye el 0

### Requirement: Coeficientes por modelo

Coeficientes SHALL leer `a`, `b` (V0 y V2+V4+V1) y `c` (V2+V4+V1) de `zona/calibracion_v0.json` y `zona/calibracion_v241.json` de cada modelo elegido, por ventana y serie. Cada modelo SHALL traer sus propios controles (ventana y serie, y semilla o combo solo si el archivo trae más de uno; `@x5` fija `x5_sigmoide` y el modelo sin `@x5` fija `x1_sigmoide`); NO SHALL haber controles globales entre modelos. NO SHALL mostrarse G2.

#### Scenario: Controles por modelo
- **GIVEN** `rl-ae-mlp` y `dmd-sin-pesos` elegidos
- **WHEN** se abre Coeficientes
- **THEN** cada uno tiene sus selectores de ventana y serie, independientes

#### Scenario: Combo por entrada
- **GIVEN** `rl-khp-ridge@x5`
- **WHEN** se leen los coeficientes
- **THEN** solo se usan las filas con `combo = x5_sigmoide`

### Requirement: Bloques por modelo

Bloques SHALL mostrar, desde `zona/bloques.json` de cada modelo elegido, los pares de train perdidos y su porcentaje por ventana y los días con episodio por serie. Los modelos sin `bloques.json` (DMD/DMDc) SHALL indicar `no aplica: calibra con todo el train`. La tabla SHALL tener altura según el número de filas.

#### Scenario: AE con bloques
- **GIVEN** `rl-ae-conv`
- **WHEN** se abre Bloques
- **THEN** se ven las 37 ventanas con su porcentaje perdido

#### Scenario: DMD sin bloques
- **GIVEN** `dmd-sin-pesos`
- **WHEN** se abre Bloques
- **THEN** se muestra `no aplica: calibra con todo el train`

### Requirement: Series por modelo

Series SHALL graficar, por modelo y con ventana y serie propias, el observado, sin calibrar, V0 y V2+V4+V1, con el umbral del contaminante y las franjas GEC. El observado SHALL verse sobre el fondo oscuro del gráfico (color claro; hoy `#111827` no se ve).

#### Scenario: Cuatro trazas
- **GIVEN** `rl-khp-modal`
- **WHEN** se elige una ventana y una serie
- **THEN** se ven observado, sin calibrar, V0 y V2+V4+V1

#### Scenario: Observado visible
- **WHEN** se grafica el observado
- **THEN** su color tiene contraste con el fondo del gráfico

### Requirement: Sección AE con los modelos visibles

La sección AE SHALL ofrecer los `rl-ae-*` y los `rl-khp-*` (con `@x5` como entrada propia: el mismo run con el combo `x5_sigmoide`), que traigan `zona/hp_curvas.json`. Los demás SHALL listarse en "Fuera de esta sección" con `sin hp_curvas`. Reconstrucción SHALL abrir con todas las campañas del grupo elegido; Entrenamiento y Configs, una a la vez.

#### Scenario: Siete entradas
- **GIVEN** los 20 modelos visibles
- **WHEN** se arma el selector de AE
- **THEN** aparecen 7 (3 `rl-ae-*` y 4 `rl-khp-*`)

#### Scenario: Reconstrucción con todo el grupo
- **GIVEN** el grupo `Koopman`
- **WHEN** se abre Reconstrucción
- **THEN** están elegidas sus 4 entradas

### Requirement: Reconstrucción desde hp_reconstruccion

Reconstrucción SHALL leer `zona/hp_reconstruccion.parquet` (valid y test, con `timestamp`) del corte final y el ensamble (`semilla = -1`) por defecto, y graficar por serie el valor real contra el reconstruido en µg/m³, con el `rmse` y el sesgo por mes. El valor real SHALL salir de `validated/`.

#### Scenario: Valid y test
- **GIVEN** `rl-ae-mlp`
- **WHEN** se abre Reconstrucción
- **THEN** se puede ver valid y test, y el corte por defecto es 30

### Requirement: Entrenamiento desde hp_curvas

Entrenamiento SHALL graficar `zona/hp_curvas.json` por ventana y semilla (y combo en Koopman): las pérdidas por época (`rec`, `pred`, y `lin`, `num_lin`, `den_lin` cuando existan), la época 0 de Koopman y la `curva_pre` del precalentado. Los nulos de `pred` (β 0) SHALL quedar vacíos.

#### Scenario: Koopman con época 0
- **GIVEN** `rl-khp-ridge` con 31 entradas en `historial` (época 0 a 30)
- **WHEN** se abre Entrenamiento
- **THEN** la curva parte en la época 0 y se ve `curva_pre`

#### Scenario: AE sin época 0
- **GIVEN** `rl-ae-conv` con 30 entradas
- **WHEN** se abre Entrenamiento
- **THEN** se ven `rec` desde la época 1 y `pred` vacío

### Requirement: Configs de los relanzados

Configs SHALL mostrar la tabla de `zona/configs.json` de la campaña: `d`, `ridge` o combo, `corte`, `puntaje` y `elegida` según existan, sin exigir campos de la búsqueda GEC.

#### Scenario: Una config
- **GIVEN** `rl-ae-mlp` con `configs` de una fila
- **WHEN** se abre Configs
- **THEN** la tabla tiene 1 fila marcada

### Requirement: Espectro de AE desde operadores

Para los `rl-ae-*`, Espectro y Estabilidad SHALL calcular los autovalores de la `A` de `zona/operadores.npz` por ventana y semilla, y mostrar módulo, período, vida media y banda con las mismas reglas que Koopman HP (solo `θ ≥ 0`; vida media vacía con módulo ≥ 1).

#### Scenario: Autovalores de A
- **GIVEN** una `A` diagonal con 0,9 y 0,5
- **WHEN** se calculan los modos
- **THEN** los módulos son 0,9 y 0,5 y la vida media del primero es ln 0,5 / ln 0,9

### Requirement: Tablas de Dinámica con altura por filas

Las tablas de Resumen de Dinámica y de Bloques SHALL tener altura según su número de filas, sin altura fija.

#### Scenario: Pocas filas
- **GIVEN** una tabla de 3 filas
- **WHEN** se muestra
- **THEN** no deja un espacio vacío de altura fija

