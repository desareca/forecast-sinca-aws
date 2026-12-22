## Why

D66 y D67 dejaron 20 modelos comparables y calibrados offline, pero el dashboard sigue armado para las campañas anteriores y la revisión de `dashboard-koopman-calibracion` dejó fallas. Hay que dejarlo listo para elegir modelo.

## What Changes

- **Visibles:** `config/dashboard-modelos.json` (versionado, editable por el operador) con los 20 modelos; lo demás queda oculto.
- **Selector:** cada modelo aparece una vez, sin calibrar, con selector sin calibrar / V0 / V2+V4+V1 en 14 de ellos. `@x5` es entrada propia. Salen P5, `Calibrados` y `@bc`.
- **Calibración:** se rehace sobre las 3 versiones (más cifras, Δ con IC, controles por modelo); sin G2 ni veredicto D65.
- **Dinámica y AE:** Dinámica suma `rl-ae-*` y ρ de DMD offline; AE lee los `hp_*`.
- **Arreglos:** `connectgaps`, grupos por familia y calibración en la etiqueta del modelo, observado visible, altura de tablas, corte final, `quieto/den_lin`, Reconstrucción con el grupo completo.
- **Precálculo:** se verifica lo de los 20; no se rehace lo existente.

## Capabilities

### New Capabilities
- `dashboard-relanzamiento`: visibles, selector de calibración, Calibración por versión, Dinámica y AE con los modelos nuevos.

### Modified Capabilities
- `dashboard-modelos`: sin P5, `Calibrados`, `@bc` ni notas viejas; etiquetas; `connectgaps`.
- `dashboard-calibracion`: se reemplazan roles, Resumen, Coeficientes, Bloques y Series.
- `dashboard-dmd`: selector y cobertura con AE.
- `dashboard-linealidad`: ρ de DMD offline y `quieto/den_lin`.
- `dashboard-ae`: formatos `hp_*`.

## Criterio de cierre

`make test` en verde y smoke `real` con los 20: Modelos los lista (14 con selector, 6 sin); Calibración muestra las 3 versiones con `rmse_pond` y F1 iguales (±0,01) a `calibracion-offline.parquet`; Dinámica carga 17 y AE 7; los 7 arreglos con test; el operador revisa en pantalla.

## Fuera de alcance

Entrenar, calibrar, elegir modelo, log1p, S3 y salidas de los jobs.

## Impact

`src/sinca/dashboard/`, `config/`, tests, EXPERIMENT-LOG; decisions y README al cierre.
