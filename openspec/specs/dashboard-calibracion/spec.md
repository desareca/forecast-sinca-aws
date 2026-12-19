# dashboard-calibracion Specification

## Purpose
TBD - created by archiving change dashboard-koopman-calibracion. Update Purpose after archive.
## Requirements
### Requirement: Predicciones V2+V4+V1 como variante `@v241`

`scripts/calibracion_variantes.py` SHALL ofrecer `--guardar` para calcular V2+V4+V1 en valid y test de las campañas `cal-dmdc`, `cal-ae-b0`, `cal-khp-lc` y `cal-khp-rid-c`, y escribir por run `<campaña>/<slug>/predictions_v241.parquet` con las columnas `ventana, tramo, timestamp, y_true, y_pred`, más `<campaña>/zona/calibracion_v241.json` con `a`, `b`, `c` y `n` por ventana, serie y (si aplica) semilla, combo y corte. NO SHALL reentrenar, NO SHALL usar AWS y NO SHALL sobrescribir archivos existentes salvo los dos anteriores. El ajuste SHALL ser: DMDc por ventana sobre todo el train (`operadores.npz`); AE sobre el promedio de semillas, anotado en el JSON; Koopman por `(ventana, semilla, combo, corte)` y predicción promediada sobre las 3 semillas. Las ventanas SHALL ser las presentes en las predicciones de la campaña; no se inventan. Sin `--guardar` el script SHALL comportarse como antes.

#### Scenario: Archivo por run
- **GIVEN** la campaña `cal-dmdc` con sus 6 runs
- **WHEN** se corre con `--guardar`
- **THEN** cada run tiene `predictions_v241.parquet` con `tramo` en `valid` y `test` y `y_true` igual al de `predictions.parquet`

#### Scenario: AE sobre el ensamble
- **GIVEN** `cal-ae-b0` con 3 semillas
- **WHEN** se ajusta V2+V4+V1
- **THEN** el ajuste usa el promedio de semillas de los bloques y `calibracion_v241.json` lo anota

#### Scenario: Koopman por semilla
- **GIVEN** `cal-khp-lc` con 3 semillas y las 13 ventanas de búsqueda
- **WHEN** se ajusta y aplica V2+V4+V1
- **THEN** la predicción guardada es el promedio de las semillas y el JSON trae una fila por semilla

#### Scenario: Alternativa de Koopman
- **GIVEN** `cal-khp-lc` sin `predictions_bc.parquet`
- **WHEN** se corre con `--guardar`
- **THEN** se escribe desde `hp_predicciones.parquet` (`variante = sin_calibrar`, semilla `-1`, combo y corte elegidos)

### Requirement: Roles de calibración por modelo

La sección Calibración SHALL resolver, por `campaign.json.nombre` y tomando la carpeta más nueva si hay varias, los roles original, alternativa (`@bc`), G1 V0, G1 `@v241`, G2 control y G2 calibrado de cada modelo (DMDc, AE β0, khp-lc, khp-rid-c). DMDc NO SHALL tener roles G2. Un rol ausente SHALL mostrarse como faltante, sin error.

#### Scenario: Los cuatro modelos
- **GIVEN** las campañas importadas de `calibracion-salida`
- **WHEN** se abre Calibración
- **THEN** hay filas para DMDc, AE β0, khp-lc y khp-rid-c, con G2 solo en los tres últimos

#### Scenario: Rol faltante
- **GIVEN** una campaña sin `calep-khp-lc-ctl`
- **WHEN** se arma el Resumen
- **THEN** la fila del control queda vacía y la página no falla

### Requirement: Resumen de Calibración

Resumen SHALL mostrar por modelo una tabla con los roles como filas y `rmse_pond`, F1, fn y fp en valid y test, sobre las horas comunes de los roles de ese modelo. SHALL mostrar la diferencia de `rmse_pond` y F1 contra la referencia (G1 → alternativa; G2 → control), con intervalo del 95 % por bloques de semanas (`bootstrap_diferencia`, semilla 0, 1000 réplicas) y el veredicto de la regla D65 (i)/(ii); si el intervalo incluye 0 SHALL decirlo. Las filas original y alternativa SHALL informar sin veredicto. NO SHALL leer `data/validated/`: los suficientes por semana se arman desde las predicciones (`tramos`, `index`, `target` = `y_true`, `umbrales` de `config`).

#### Scenario: Diferencia con IC
- **GIVEN** G1 V2+V4+V1 y su alternativa con predicciones en las mismas horas
- **WHEN** se calcula la diferencia
- **THEN** se muestran `rmse_pond` y F1 de diferencia y su IC por semanas

#### Scenario: Referencia del Grupo 2
- **GIVEN** `calep-khp-rid-c` y `calep-khp-rid-c-ctl`
- **WHEN** se lee la regla
- **THEN** la diferencia es contra el control y aparece el veredicto de D65

#### Scenario: DMDc sin Grupo 2
- **GIVEN** el modelo DMDc
- **WHEN** se arma la tabla
- **THEN** no hay filas de control ni calibrado por época

#### Scenario: Nota de AE
- **GIVEN** el modelo AE β0
- **WHEN** se arma la tabla
- **THEN** la fila de AE lleva la nota `AE · V2+V4+V1 ajustado sobre el promedio de semillas (no por semilla)`

### Requirement: Coeficientes de calibración

Coeficientes SHALL mostrar `a`, `b` y `c` por ventana y serie para el Grupo 1 y por época para el Grupo 2, leídos de `zona/calibracion.json` y `zona/calibracion_v241.json`. SHALL ofrecer modelo, calibración (V0 o V2+V4+V1), ventana, serie y semilla; combo y corte SHALL ofrecerse solo si hay más de un valor. SHALL marcar las líneas `b = 1` y `b = 2`.

#### Scenario: Grupo 1 por ventana
- **GIVEN** `cal-dmdc` con `calibracion.json` de modo `final`
- **WHEN** se elige una serie
- **THEN** `a` y `b` se grafican por ventana

#### Scenario: Grupo 2 por época
- **GIVEN** `calep-ae-b0` con filas de varias épocas
- **WHEN** se elige una serie y una ventana
- **THEN** `a`, `b` y `c` se grafican por época, con las líneas `b = 1` y `b = 2`

#### Scenario: V2+V4+V1
- **GIVEN** `cal-khp-lc@v241`
- **WHEN** se elige esa calibración
- **THEN** se muestran `a`, `b` y `c` de `calibracion_v241.json`

### Requirement: Bloques apartados

Bloques SHALL mostrar, por ventana, el porcentaje de train perdido (`pares_perdidos_pct`) y los días con episodio por serie (`dias_episodio`), desde `calibracion.json.bloques`. Una campaña sin `bloques` (DMDc) SHALL mostrar que calibra con todo el train.

#### Scenario: AE
- **GIVEN** `cal-ae-b0`
- **WHEN** se abre Bloques
- **THEN** se ve el porcentaje por ventana y los días por serie

#### Scenario: DMDc
- **GIVEN** `cal-dmdc`
- **WHEN** se abre Bloques
- **THEN** se informa que no tiene bloques apartados

### Requirement: Series observadas y calibradas

Series SHALL graficar, para una ventana valid o el test y una serie, el valor observado, el de la alternativa (`@bc`) y el de la campaña calibrada, con el umbral del contaminante y las franjas GEC marcadas.

#### Scenario: Ventana valid
- **GIVEN** `cal-khp-lc` y su `@bc`
- **WHEN** se elige una ventana y una serie
- **THEN** se ven tres curvas, la línea del umbral y las franjas GEC

#### Scenario: Test
- **GIVEN** el tramo test
- **WHEN** se elige una serie
- **THEN** se grafica el test completo con umbral y GEC

