## Why

Hay 26 campañas importadas y el dashboard las cubre a medias: grupos sin descriptivo, páginas DMD que recalculan al abrirse, `dmda-meteo-log` y `@bc` ausentes y sin sección de AE. Decisión D53.

## What Changes

- Change **exploratorio** (D13).
- **Selector:** descriptivo automático por campaña y grupo (modelo, entradas, variante).
- **Cobertura:** cada sección lista sus campañas; las excluidas muestran el motivo. `dmda-meteo-log` entra a las páginas DMD y queda fuera solo del SHAP.
- **Precálculo DMD:** `scripts/precalc_dmd.py` guarda en `data/precalc/<campaña>/` SHAP, empuje, formas, familias y resúmenes. El dashboard solo lee y avisa si falta o si las fuentes cambiaron.
- **Modelos:** `@bc` como campañas; página "Época y nivel" (GEC / fuera, sesgo por nivel, combinación por época); Test por mes con F1 y días de episodio.
- **Sección AE:** reconstrucción, curvas de entrenamiento y configs de la búsqueda.

## Capabilities

### New Capabilities
- `dashboard-ae`: sección AE.
- `precalculo-dmd`: script, archivos y lectura con aviso.

### Modified Capabilities
- `dashboard-modelos`: descriptivos, cobertura, `@bc`, Época y nivel, Test por mes.
- `dashboard-dmd`: cobertura con motivo, `dmda-meteo-log`, lectura del precálculo.

## Impact

- `src/sinca/dashboard/`, `scripts/precalc_dmd.py`, `Makefile`, tests.
- Escribe solo en `data/precalc/` (fuera de git y S3). Sin cambios al job, dependencias ni AWS.

## Criterio de cierre

1. Toda campaña no descartada está en su sección o en su lista de excluidas con motivo.
2. Las páginas DMD no calculan al abrirse: leen `data/precalc/`; Σ SHAP + media = `y_pred` del test con el SHAP leído.
3. `make test` en verde y `make test-real` al cerrar. Las iteraciones no lo cambian.

Cierra el operador tras las iteraciones.

## Fuera de alcance

- Cambios al job, campañas nuevas, reentrenar.
- Reconstrucción de valid; SHAP del log o de AE.
- Corrección de residuo (O10), regímenes (O9) y la sección Datos.
