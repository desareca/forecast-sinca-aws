# features Specification

## Purpose
TBD - created by archiving change dashboard-datos. Update Purpose after archive.
## Requirements
### Requirement: Target por serie
`build_features` SHALL calcular, por serie (estación × contaminante) y sobre una grilla horaria completa, `target = mean(MP(t+1 … t+24))`, y SHALL exigir las 24 horas con dato (sin promedios parciales). Las filas sin target se descartan.

#### Scenario: Promedio completo
- **GIVEN** una serie horaria sin huecos
- **WHEN** se construye el dataset
- **THEN** el `target` en `t` es el promedio de los valores de `t+1` a `t+24`

#### Scenario: Hueco dentro de la ventana
- **GIVEN** una hora sin dato entre `t+1` y `t+24`
- **WHEN** se construye el dataset
- **THEN** no hay fila para `t`

### Requirement: Features de la serie y del contexto
El dataset SHALL traer lags de MP de 1, 24, 48, 72 y 168 h (literales, sobre la grilla horaria), meteo (`temp`, `rhum`, `pres`, `wspd`, `glob`) y altura de capa límite con lag de 24 h (BLH también sin lag), bandera de feriado, bandera de ventana GEC (1-abr a 15-sep), día de semana en seno y coseno, y una armónica de Fourier diaria, semanal y anual. Una variable meteo que la estación no publica SHALL quedar en NaN.

#### Scenario: Lag con huecos en el histórico
- **GIVEN** una serie con un hueco de 3 horas
- **WHEN** se calcula `lag_24h`
- **THEN** vale el dato de exactamente 24 horas antes, o NaN si esa hora no tiene dato

#### Scenario: Bordes de la ventana GEC
- **WHEN** se evalúan el 31-mar, el 1-abr, el 15-sep y el 16-sep
- **THEN** `gec_window` vale 0, 1, 1 y 0

#### Scenario: Variable meteo ausente
- **GIVEN** una estación sin `glob`
- **WHEN** se construye el dataset
- **THEN** `met_glob_lag24` existe y es NaN en esa estación

### Requirement: Paridad con la referencia
Para un mismo fixture, `build_features` SHALL dar los mismos valores de target y features que la referencia `forecast-sinca-aws-ref`.

#### Scenario: Fixture de comparación
- **GIVEN** un fixture sintético chico y valores esperados calculados con la referencia
- **WHEN** se construye el dataset
- **THEN** target y features coinciden con los esperados
