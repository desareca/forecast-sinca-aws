## Why

`relanzamiento` dejó las 5 campañas `rl-*` sin calibrar, con las predicciones de los bloques apartados (D66). Las DMD/DMDc existentes tampoco están calibradas. Antes de `dashboard-relanzamiento` hay que calibrar sin reentrenar y dejar las salidas listas para el selector de calibración. Con la tabla de cifras el operador elige qué modelos llevan calibración.

## What Changes

- **Modelos (17):** las 5 `rl-*` (con `@x5` de las 2 Koopman) y 10 DMD/DMDc existentes. Quedan fuera `dmd-base-sin-pesos`, las 2 repetidas descartadas, `cal-*`, `calep-*`, LightGBM y persistencia.
- **Calibraciones (D65):** V0 (`a + b·ŷ`) y V2+V4+V1, con `calibracion.py` y `max(0, ·)`. Sin G2.
- **Ajuste:** AE y Koopman, filas `bloques` del ensamble en el corte final, sin filas NaN. DMD/DMDc, predicción del train desde `operadores.npz`.
- **Solo el ensamble y solo el corte final** (decidido por el operador).
- **Salidas por campaña:** alternas `@v0`, `@v241` (y `@x5v0`, `@x5v241`) cargables con `compare`; coeficientes por ventana y serie en `zona/`.
- **ρ de linealidad** de las DMD/DMDc que entran.
- **Tabla** `data/comparacion/calibracion-offline.*`: una fila por modelo, `rmse_pond` y F1 de `icap_zona` en valid y test, sin calibrar / V0 / V2+V4+V1. Solo cifras.
- Un script local en Docker, reproducible. Un reimport no pisa lo calibrado.

## Capabilities

### New Capabilities
- `calibracion-offline`: calibración V0 y V2+V4+V1 sin reentrenar, alternas, coeficientes, ρ y tabla.

### Modified Capabilities
- Ninguna.

## Impact

`src/sinca/train/calibracion_offline.py` (nuevo), `scripts/calibracion_offline.py` (nuevo), 3 líneas en `compare.ALTERNAS`, tests. Sin S3, AWS, job ni dashboard.

## Criterio de cierre

1. Regresión: `compare` y `calibracion.py` sin cambios con los defaults; con `a=0, b=1, c=0` la alterna es igual a la base.
2. Las 17 salidas escritas: por serie `predictions_v0` y `predictions_v241` (y `x5`), con las mismas filas que su base; `calibracion_v0.json` y `calibracion_v241.json`.
3. DMD/DMDc: la predicción reconstruida reproduce la guardada (≤ 1e-3 µg/m³) en las 10; `a`, `b` y `n` de V0 de `dmda-meteo-cal-sin-pesos` iguales a los de `cal-dmdc` (1e-6).
4. `rho-dmd-offline.parquet` con las 10; las 2 de `rho-dmdc` coinciden.
5. Tabla con 17 filas, sin texto de recomendación.
6. Reimport sobre una copia: los archivos calibrados quedan intactos.
7. `make test` y los tests `real` nuevos en verde.

## Fuera de alcance

Dashboard, precálculo, elección de modelo, reentrenamientos, G2, calibración por semilla o por corte intermedio, S3 y el job.
