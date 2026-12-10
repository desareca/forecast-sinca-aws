## MODIFIED Requirements

### Requirement: Pérdida y forma secuencial o conjunta
La pérdida SHALL ser `L = L_rec + β·L_pred`. `L_rec` SHALL ser el MSE de la reconstrucción del bloque MP en `t`. `L_pred` SHALL ser el MSE por paso: la media, sobre los `pasos_entrenamiento` pasos repartidos hasta 24, del error cuadrático entre el MP decodificado del instante `t+k` del rollout latente y el MP real de ese instante (z-score), solo en las filas con esos valores finitos y con `t + 24` dentro del `train`; NO SHALL ser el MSE del promedio de los pasos. Con β = 0 (secuencial) el AE SHALL entrenarse solo con reconstrucción. Con β > 0 (conjunta), `A` y `B` SHALL recalcularse al inicio de cada época con el encoder de ese momento, sin gradiente, y ser constantes dentro de la época; con `busqueda = "gec"` el ridge de esa `A` SHALL ser 1e-4. Cada entrenamiento SHALL devolver el historial de `L_rec` y `L_pred` por época. Adam con batch 256, sin scheduler ni weight decay; el lr SHALL ser 1e-3 y solo cambia por las reglas de la parada o de la bajada única del test. Sin `busqueda`, 20 épocas y sin early stopping. La misma semilla y los mismos datos SHALL dar el mismo resultado en la misma máquina.

#### Scenario: β = 0 reconstruye
- **GIVEN** estados sintéticos de bajo rango
- **WHEN** se entrena con β = 0
- **THEN** `L_rec` de la última época es menor que la de la primera y no se calcula `L_pred`

#### Scenario: β = 1 predice
- **GIVEN** una serie sintética con dinámica lineal
- **WHEN** se entrena con β = 1
- **THEN** `L_pred` de la última época es menor que la de la primera

#### Scenario: β = 0,5 predice
- **GIVEN** una serie sintética con dinámica lineal
- **WHEN** se entrena con β = 0,5
- **THEN** se calcula `L_pred` y la pérdida total usa `L_rec + 0,5·L_pred`

#### Scenario: `L_pred` por paso
- **GIVEN** un lote con errores conocidos distintos en cada paso
- **WHEN** se calcula `L_pred`
- **THEN** es la media de los errores por paso y no el error del promedio de los pasos

#### Scenario: Determinismo
- **WHEN** se entrena dos veces con la misma semilla y los mismos datos
- **THEN** los historiales y las predicciones coinciden (tolerancia 1e-6)

#### Scenario: Largo del historial
- **WHEN** `epocas` = 20 y no hay `busqueda`
- **THEN** el historial trae 20 valores de `L_rec` y 20 de `L_pred`

#### Scenario: Regresión sin `busqueda`
- **WHEN** se entrena sin `busqueda` y sin bajada de lr, con la misma semilla que antes del change
- **THEN** los pesos y el historial coinciden con los de `ae-dmd` (tolerancia 1e-6)
