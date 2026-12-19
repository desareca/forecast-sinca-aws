## Why

La calibración local `y = a + b·ŷ` (análisis fuera del repo) baja `rmse_pond` pero no mejora claro el F1. Se integra al flujo de entrenamiento (D65) para medirla en SageMaker con las mismas ventanas, y se prueba si, aplicada al final de cada época, cambia lo que aprende la red. Cierra además D64 y el ítem 19f (ya escritos en `decisions.md`).

## What Changes

- Módulo `calibracion`: pesos `w = 1 + α·max(0, y − umbral)`, fórmula cerrada por serie, salida `max(0, a + b·ŷ)`, actualización suave con cotas y bloques de 2 semanas por cada 14 apartados del train (se reporta el % de train perdido y los días con episodio en los bloques).
- **Grupo 1** (calibración una vez, al final): DMDc `dmda-meteo-cal-sin-pesos`, AE MLP β0 GEC (`aedmdg-mlp-b0`), `khp-mlp-lc` y `khp-rid-c`. Cada job entrega también la salida sin calibrar de la misma red. 4 campañas.
- **Grupo 2** (por época, afecta la red): AE GEC `aedmdg-mlp-b05` (misma familia, solo cambia β) y `khp-mlp-lc`, con su control `a=0, b=1`. 4 campañas. Va con orden del operador tras leer el Grupo 1; para seguir no se exige mejora, sino que la calibración del DMDc reproduzca el análisis local (±1 % de `rmse_pond`, comprobación de implementación) y que reentrenar sin bloques no degrade la red (D65).
- Smoke local, cotas y consulta al operador antes de cada lanzamiento; import como siempre.
- Análisis local con la regla de D65 y registro en `EXPERIMENT-LOG.md`.

## Capabilities

### New Capabilities
- `calibracion-salida`: fórmula, bloques apartados, Grupo 1, Grupo 2, control y salidas.

### Modified Capabilities
- Ninguna. El param `calibracion` de `ae_dmd`, `dmd_entradas` y `koopman_hp` se especifica en `calibracion-salida` (sin efecto por defecto).

## Impact

`config.py`, `calibracion.py` (nuevo), `aedmd.py`, `dmdc.py`, `koopman_hp.py`, `campaigns/cal-*.json`, `scripts/analisis_calibracion.py`, `EXPERIMENT-LOG.md`. Sin infraestructura, servicios ni dashboard nuevos. Costo estimado ~20 h de jobs (~9 USD); sin `terraform apply`.

## Criterio de cierre

1. Con los defaults, regresión: DMDc, AE y `koopman_hp` dan lo mismo que antes.
2. Smoke local sin inf/NaN ni faltantes; cota por campaña antes de lanzar; parada si la suma pasa de 24 h.
3. Grupo 1: las 4 campañas `COMPLETA` dentro de su `max_runtime_s`, importadas con `verificacion.json` sin faltantes y `calibracion.json` con `a`, `b` por serie.
4. Grupo 2: igual, o decisión escrita del operador de no correrlo.
5. Análisis en `data/comparacion/calibracion-salida-*.md` con la regla de D65 y lo informado.
6. `EXPERIMENT-LOG.md` (con tiempos reales contra cota) y `make test` y `make test-real` en verde. El resultado (mejora o no) no condiciona el cierre.

## Fuera de alcance

Otros α, pesos o umbrales; calibración por régimen; DMDc por época; dashboard; búsqueda de hiperparámetros; experimentos nuevos si da buen resultado.
