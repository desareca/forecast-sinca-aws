## Why

El 009 dejó dos campañas DMD con modos, bootstrap y operadores en `data/training/`, pero solo se leen a mano. Falta verlos para entender la dinámica (bandas, estabilidad, energía) y en qué se apoya la predicción. Debe servir igual para AE+DMD.

## What Changes

- Change **exploratorio** (D13): tramos base + `## Iteraciones` + cierre. Decisiones D33–D36.
- Sección "DMD" (reemplaza "próximamente") con 5 páginas: Resumen, Espectro, Estabilidad, Familias, Energía y método.
- Página nueva "Familias" (D37, Tramos 8-9): sigue cada modo entre ventanas por su forma Φ, sin el orden por |λ|; Mapa (familias × ventanas) y Detalle (|λ|, período, peso por serie y forma).
- Resumen compara las campañas con las cifras del test (modelo final) y el rango de \|λ\| en valid.
- Barra lateral: campaña (una a la vez, reglas de D26 más `zona/modos.parquet`), banda (diario, semidiario, lento), modo de la banda (defecto 1), familia y semilla solo si hay más de un valor; ventana en Espectro.
- Bandas por ángulo de λ (D34); \|λ\| > 1 siempre marcado; sin emparejamiento.
- Energía \|b\|² (GEC/resto, reparto por banda) y condición de la matriz de modos (D35).
- Pestaña DMD en Modelos → Diagnóstico (LightGBM sin cambios): SHAP lineal exacto por grupo, desde `operadores.npz` y `validated/`, al vuelo con caché (D36).
- Solo lectura; cálculos en `calc/`, las páginas grafican.

## Capabilities

### New Capabilities
- `dashboard-dmd`: selector y filtros, 4 páginas, bandas y SHAP lineal.

### Modified Capabilities
- `dashboard`: DMD deja de ser "próximamente".
- `dashboard-modelos`: Diagnóstico gana la pestaña DMD.

## Impact

- Código: `src/sinca/dashboard/` (`registry.py`, `filters.py`, `calc/`, `pages/dmd/`, `pages/modelos/diagnostico.py`), `tests/dashboard/`.
- Sin dependencias, servicios AWS ni fuentes nuevas; no escribe en `data/`.

## Criterio de cierre

1. Las 5 páginas y la pestaña DMD cargan las 2 campañas DMD sin error (smoke con `data/` real). (Ajustado al sumar Familias: antes 4 páginas.)
2. Test: Σ SHAP + media de la serie = `y_pred` del test.
3. `make test` en verde. Las iteraciones no cambian este criterio.

Cierra el operador tras las iteraciones.

## Fuera de alcance

- Cambios al job, reentrenar, SHAP de LightGBM, importancia de AE+DMD.
- Bootstrap de energía o de importancia.
- Dependencias, servicios AWS o fuentes nuevas. scipy ya está en la imagen (viene con lightgbm); se declara en el extra `dashboard` de `pyproject.toml` porque el código lo importa, sin instalar nada nuevo.
- Familias: sin pesos de emparejamiento distintos a la similitud, sin regularizar ni forzar la continuidad de los modos en el entrenamiento.
