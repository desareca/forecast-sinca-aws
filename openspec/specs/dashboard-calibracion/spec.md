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

