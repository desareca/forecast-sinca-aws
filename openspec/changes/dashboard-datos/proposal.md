## Why

Antes de modelar hay que ver los datos: huecos, estacionalidad, episodios y relaciones entre series. Un dashboard local sirve para eso y es la base de un único dashboard al que cada etapa posterior le agrega páginas sin romper las anteriores.

## What Changes

- `scripts/pull_data.py`: copia `validated/` y `quarantine/` de S3 a `data/` (solo lectura) y escribe `data/.pull.json`.
- `src/sinca/features/`: `build_features` y el target, portados de la referencia (sin partición).
- Dashboard Streamlit + Plotly en Docker (`make dashboard`), con registro de páginas y smoke test de todas ellas.
- Páginas de la sección Datos: Calidad, Series, Episodios y Relaciones. Modelos y Fase 4 salen como "próximamente".
- `docs/eda.md`: las 4 preguntas con su respuesta, cifra y gráfico.
- Change **exploratorio**: tramo base más `## Iteraciones` abierta (ver `AGENTS.md`).

## Capabilities

### New Capabilities
- `datos-locales`: copia local de `validated/` y `quarantine/` con marca de pull.
- `features`: dataset supervisado por serie (lags, meteo, BLH, calendario, Fourier, target).
- `dashboard`: navegación por registro, páginas de Datos, rango "completo" o "eda" y smoke test.

### Modified Capabilities
Ninguna.

## Impact

- Código nuevo: `scripts/pull_data.py`, `src/sinca/features/`, `src/sinca/dashboard/`. Cambio menor en `ingest/store.py` (`last_validated_dates`).
- Extra `dashboard` en `pyproject.toml` (streamlit, plotly). Servicio `dashboard` en compose.
- `decisions.md` (§3, D12–D13, §8) y `AGENTS.md` (lo aplica el operador).
- Nada en AWS; S3 solo se lee.

## Criterio de cierre

- `make dashboard` muestra las 4 páginas con los datos completos tras `pull_data`.
- `make test` en verde, con el smoke de todas las páginas.
- `docs/eda.md` responde las 4 preguntas, cada una con su cifra y página/gráfico, y el operador lo da por suficiente.
- Los hallazgos que afecten features o partición quedan en `decisions.md`.

## Fuera de alcance

- Cambios en la ingesta (estado validado/preliminar, ICAP persistido).
- Partición, entrenamiento y página Modelos (van en `005-baseline`).
- Pulir diseño, autenticación y deploy.
