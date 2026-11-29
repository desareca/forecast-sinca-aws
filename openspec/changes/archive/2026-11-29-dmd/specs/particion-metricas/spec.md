## MODIFIED Requirements

### Requirement: Métricas del `ICAP_zona` de campaña
Con las 6 series, el `ICAP_zona` real y predicho SHALL calcularse con `sinca.ingest.icap` sobre el target y la predicción (promedios de 24 h), solo en horas con las 6 series completas. SHALL registrarse `rmse` del `ICAP_zona` horario (serie `icap_zona`, por ventana de `valid` con `media` y `sd`, `test` y `ref`) y, por día con `ICAP_zona > 100`, la clasificación de episodios sobre los días agrupados de cada tramo (`valid`, `test`, `ref`): la matriz de confusión (`tp`, `fp`, `fn`, `tn`, con `n` igual al total de días), `accuracy` (`n` igual al total de días), `recall` y `precision` (`n` igual a su denominador) y `f1` (`n` igual a `2·tp + fp + fn`). Una métrica sin denominador NO SHALL escribirse. Las métricas de clasificación valen para todas las campañas.

#### Scenario: Día de episodio
- **WHEN** el real del día supera 100 y el predicho también
- **THEN** el día cuenta como acierto para `recall` y para `precision`

#### Scenario: Sin episodios en el tramo
- **WHEN** el denominador de `recall` o `precision` es 0
- **THEN** no se escribe esa fila

#### Scenario: Matriz de confusión
- **WHEN** en 10 días hay 3 con real > 100 y predicho > 100, 1 con real > 100 y predicho ≤ 100, 2 con real ≤ 100 y predicho > 100, y 4 con ambos ≤ 100
- **THEN** `tp` 3, `fn` 1, `fp` 2, `tn` 4, `accuracy` 0.7, `recall` 0.75, `precision` 0.6 y `f1` 2·3/(2·3+2+1) = 0.667

#### Scenario: F1 sin denominador
- **WHEN** ningún día tiene real ni predicho > 100
- **THEN** no se escribe `f1`, y `accuracy` vale 1 con `tn` igual al total de días

#### Scenario: Campañas anteriores
- **WHEN** se reimporta la persistencia, LightGBM A o B sin reentrenar
- **THEN** su `metricas.parquet` trae las métricas nuevas con las mismas `recall` y `precision` de antes
