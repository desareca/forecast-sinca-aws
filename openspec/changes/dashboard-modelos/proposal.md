## Why

Las campañas del baseline (persistencia, LightGBM A y B) solo se comparan hoy con `data/comparacion/baseline.md`. Falta verlas en el dashboard para decidir cómo avanzar: qué modelo gana, en qué series, si el error es estable, si sigue los picos y los episodios, y en qué se apoya.

## What Changes

- Change **exploratorio** (D13): tramo base acotado + `## Iteraciones` + cierre. Las iteraciones no pueden pedir páginas, fuentes ni dependencias nuevas.
- Sección "Modelos" con 5 páginas (reemplazan "próximamente"): Resumen, Ventanas, Test, Episodios y Diagnóstico.
- Barra lateral global de Modelos:
  - Campañas: multiselect con las carpetas de `data/training/` que tengan `metricas.parquet` **y** `resumen.json`, sin descartar (campaña o run, D24) y sin estado `FALLIDA`. Por defecto: `persistencia-20261127-2352`, `lightgbm-a-20261128-1127`, `lightgbm-b-20261128-1128`.
  - Horas: comunes (por defecto, D23, al vuelo con `sinca.train.compare` y caché) | todas (`metricas.parquet`).
- Solo lectura de `data/training/`; Streamlit + Plotly como Datos; cálculos en `dashboard/calc/`, las páginas solo grafican.
- Cálculos del dashboard: sd de valid desde las ventanas; promedio de picos como media de las series con valor, mostrado "x (k/6)" (difiere de `metricas.parquet`; se registra en `decisions.md`); KPIs de episodios desde la matriz de confusión diaria.
- El `estado` se lee de `resumen.json` o, si falta (campañas previas a 007), se deriva de `corridas`.

## Capabilities

### New Capabilities
- `dashboard-modelos`: selector de campañas y horas, las 5 páginas y sus cálculos.

### Modified Capabilities
- `dashboard`: Modelos deja de ser "próximamente".

## Impact

- Código: `src/sinca/dashboard/` (`registry.py`, `filters.py`, `calc/`, `pages/modelos/`), `tests/dashboard/`. `compare.py` se usa tal cual; solo un refactor mínimo si hace falta.
- Sin dependencias, servicios AWS ni fuentes nuevas. No escribe en `data/`.

## Criterio de cierre

1. Las 5 páginas cargan con la selección por defecto sin error (smoke por página).
2. Resumen en comunes coincide con `data/comparacion/baseline.md`: `rmse_pond` promedio valid 18.46 / 19.41 / 19.28 y test 25.11 / 23.58 / 23.26 (verificado por test).
3. Una campaña descartada no aparece en el selector (test).
4. Recall y precisión de Episodios coinciden con las filas `icap_zona` de `metricas.parquet` en "todas" (test).
5. `make test` en verde. Las iteraciones no cambian este criterio.

## Fuera de alcance

- Tramo `ref` (D8).
- Análisis DMD/Koopman: irá en la sección Fase 4.
- Cambios en `import_run`, `compare` o métricas nuevas.
- Corregir el doble encode de `resumen.json` (HALLAZGO en notas).
- Dependencias, servicios AWS o fuentes de datos nuevas; escribir en `data/`.
