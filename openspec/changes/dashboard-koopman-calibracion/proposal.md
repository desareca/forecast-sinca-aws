## Why

`calibracion-salida` midió V2+V4+V1 fuera del dashboard (baja `rmse_pond` en los 4 modelos; el Grupo 2 no supera al Grupo 1) y `koopman-hp` dejó `hp_modos`, `hp_linealidad` y `hp_corte` sin vista. Hoy no se puede comparar el mismo modelo con y sin calibrar ni ver la dinámica de Koopman.

## What Changes

- V2+V4+V1 (valid y test) de `cal-dmdc`, `cal-ae-b0`, `cal-khp-lc` y `cal-khp-rid-c` calculadas offline y guardadas como variante `@v241` de cada campaña, con su `calibracion_v241.json`. Sin reentrenar ni AWS.
- Modelos: `@v241` como campaña, etiquetas de calibración, filtro "Calibrados: sí / no / solo" y nota de campañas de búsqueda. Cobertura sin la exclusión de Koopman en fase búsqueda; `*-ctl` y el `@bc` de calibradas quedan fuera.
- Sección **Calibración** (Resumen, Coeficientes, Bloques, Series): mismo modelo con y sin calibrar, regla D65 con diferencia e IC, `a`, `b`, `c`, bloques y series.
- Sección **Dinámica** (antes DMD): Espectro y Estabilidad aceptan `koopman_hp` (`hp_modos`). Página **Linealidad**: ρ(k) y brecha train/test.

## Criterio de cierre

`make test` en verde con datos sintéticos. Smoke `real`: Modelos, Calibración y Dinámica cargan con las campañas reales (`cal-*`, `calep-*`, `@v241`) y Calibración muestra los roles por modelo (DMDc sin G2) con `rmse_pond`, F1, fn, fp en valid y test, su diferencia y el IC de D65. `make test-real` al cerrar. Cierra el operador tras las iteraciones.

## Fuera de alcance

Reentrenar, campañas, AWS o cambios al job; V0–V7; dependencias nuevas; alternativas y controles fuera de Calibración.

## Capabilities

### New Capabilities
- `dashboard-calibracion`: sección Calibración y variante `@v241`.
- `dashboard-linealidad`: ρ por horizonte y brecha train/test.

### Modified Capabilities
- `dashboard-modelos`: filtro, etiquetas, cobertura y `@v241`.
- `dashboard-dmd`: Dinámica y Koopman HP en Espectro y Estabilidad.
- `comparacion`: sufijo alterno `@v241`.

## Impact

`scripts/calibracion_variantes.py`, `src/sinca/train/compare.py`, `src/sinca/dashboard/*` y tests. Solo archivos nuevos en `data/training/`. Gasto 0.
