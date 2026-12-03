## Why

011 dejó 6 campañas DMD con meteo y calendario, pero `listar_dmd` oculta las 3 con meteo (guardia de 011). En las otras, el SHAP no suma: con `h` = 96 se pierden los retardos 72–95 y con calendario se ignora `B̃·c`. Ya se ven las 8 campañas con los mismos gráficos (D43).

## What Changes

- Change **exploratorio** (D13): tramos base + `## Iteraciones`. Decisión D43.
- Sin guardia de meteo: `entradas`, `h` y `dim_estado` se leen de `zona/params.json` (sin `entradas` = 009).
- Resumen: filas `entradas`, `h` y `dim_estado`, y selector de qué campañas comparar.
- SHAP exacto con retardos según `h` (72–95 h si `h` = 96), meteo (5 grupos) y calendario (4 grupos, `B̃·c` en el rollout). Meteo reimputada en local con el código del job.
- Diagnóstico → DMD: heatmap salida × entrada con las columnas nuevas; tablas por retardo y propia vs otras solo sobre MP.
- Páginas de modos cargan con `dim_estado` ≠ 6·h; Forma por serie suma las 5 meteo.
- Iteración I1 (Energía): empuje del calendario ‖B̃c_t‖ / ‖Ãx̃_t‖ por ventana.
- Solo lectura; cálculos en `calc/`.

## Capabilities

### New Capabilities
Ninguna.

### Modified Capabilities
- `dashboard-dmd`: selector sin guardia de meteo, Resumen, Familias (forma), Energía (I1) e Importancia DMD (grupos y suma exacta).

## Impact

- Código: `src/sinca/dashboard/` (`calc/campaigns.py`, `calc/dmd_shap.py`, `calc/familias.py`, `calc/dmd_summary.py`, `models.py`, páginas DMD y Diagnóstico), `tests/dashboard/`.
- Sin dependencias, servicios AWS ni fuentes nuevas; no escribe en `data/`.

## Criterio de cierre

1. Las 8 campañas cargan en todas las páginas DMD y en Diagnóstico → DMD (smoke con `data/training/`; se salta si no están).
2. Σ SHAP + media = `y_pred` del test en las 8, tanto el recalculado en local (atol 1e-6) como el `predictions.parquet` del job (atol 1e-4 µg/m³); se salta si no están.
3. `make test` en verde. Las iteraciones no cambian este criterio.

Cierra el operador tras las iteraciones.

## Fuera de alcance

- Cambios al job, reentrenar, dependencias nuevas.
- Guardar estados o aportes en el job (pendiente de D43).
- SHAP de LightGBM o de AE+DMD.
