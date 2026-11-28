## Why

El circuito de 005 ya corre experimentos en AWS con persistencia. Falta el primer modelo de aprendizaje (LightGBM) y una forma justa de compararlo con la persistencia, para decidir H1 (covariables por estación) con datos.

## What Changes

- Métricas de picos `rmse_picos` y `sesgo_picos` (D21), con `n` propio por métrica. Valen para todos los modelos.
- Los modelos pasan a predecir por ventana (LightGBM ajusta un modelo por ventana). La persistencia se adapta y debe reproducir sus cifras de 005.
- LightGBM A (features de la referencia) y B (A sin features con cobertura < 50 % en 2024-2025, D19). Búsqueda aleatoria de ~20 configuraciones con semilla fija, sin early stopping, ajuste con pesos (D22). `diagnostico.json` por serie.
- Script de comparación entre campañas con todas las horas y con horas comunes (D23), y tabla resumen en `EXPERIMENT-LOG`.
- Imagen: extra `lightgbm` y `libgomp1`. No hay cambios de Terraform.
- Tres campañas en AWS: persistencia (de nuevo, con las métricas nuevas), A y B.

## Capabilities

### New Capabilities
- `lightgbm`: features A y B (regla B por código), búsqueda, selección sobre las 36 ventanas, reentrenamiento para el test y diagnóstico.
- `comparacion`: comparación entre campañas por horas comunes y tabla resumen.

### Modified Capabilities
- `particion-metricas`: métricas de picos y `n` por métrica.
- `entrenamiento`: modelo por ventana; imagen con LightGBM.

## Impact

- Código: `src/sinca/train/` (métricas, runner, modelos), `scripts/compare.py`, `campaigns/`, `docker/*.Dockerfile`, `pyproject.toml`.
- Costo: 3 campañas de 6 jobs `ml.m5.large`; la duración se estima con una corrida corta antes de fijar `max_runtime_s`.

## Criterio de cierre

1. Las campañas de persistencia, A y B terminan solas en AWS.
2. `metricas.parquet` de cada campaña tiene todas las métricas, incluidas las de picos.
3. La tabla resumen (todas las horas y comunes) está en `EXPERIMENT-LOG` con la conclusión. No se exige que LightGBM gane a la persistencia.

## Fuera de alcance

Dashboard de modelos (007), imputación, otros modelos, tuning nativo de SageMaker, reentrenamiento mensual en el test, otra fuente para `blh` (D20).
