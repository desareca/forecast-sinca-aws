## Why

Las campañas de AE y Koopman HP se corrieron con configuraciones distintas (ventanas, épocas, búsqueda, salidas). No son comparables ni traen lo que necesitan el dashboard (Dinámica, linealidad, reconstrucción, curvas) y la calibración offline (predicciones sin calibrar de valid, test y bloques). Se relanzan con una configuración fija (D66).

## What Changes

- **Bloques de D65 sin calibrar:** `calibracion = {modo: "apartar"}` aparta los bloques del entrenamiento, no calibra y registra fechas, pares perdidos y días con episodio por ventana (`bloques.json`).
- **Flujo `fija`** (AE `busqueda = "fija"`, Koopman `fase = "fija"`): 36 valid + test, 3 semillas, épocas fijas, sin búsqueda ni elección, con cortes informativos.
- **AE** (β 0): 3 campañas (MLP meteo, MLP meteo + calendario, Conv1D meteo). Salidas nuevas: A y B, redes, linealidad, brecha, reconstrucción, curvas y predicciones por corte.
- **Koopman HP:** 2 campañas (`modal` y `ridge_epoca`), aumentado con `ridge_epoca` (se levanta el rechazo de D64), `w_lin` ×1 y ×5 juntos (×5 como salida alterna `@x5`, cargable con `compare` con métricas al vuelo, D51; el dashboard lo listará en `dashboard-relanzamiento`), `w_lin_base` medido por el job, época 0 (sin dropout, reproduce `w_lin_base`), `hp_corte` siempre, reconstrucción y redes con V_r.
- Smoke local, un lote de 5 campañas (~10 h de jobs, ~4,6 USD), import y registro.
- Las campañas existentes no se tocan (D66).

## Capabilities

### New Capabilities
- `relanzamiento`: bloques sin calibrar, flujo `fija` y salidas de AE y Koopman HP.

### Modified Capabilities
- Ninguna. Sin `calibracion` ni `fija`, AE y Koopman no cambian.

## Impact

`config.py`, `calibracion.py`, `aedmd.py`, `koopman_hp.py`, `zona.py`, una línea en `compare.ALTERNAS` (`x5`), `campaigns/rl-*.json`, tests. Sin infraestructura, dashboard ni `terraform apply`.

## Criterio de cierre

1. Regresión: sin `apartar` ni `fija`, AE y Koopman dan lo mismo que antes.
2. Smoke local de las 5: `verificacion.json` sin faltantes ni vacíos, sin inf/NaN, bloques ≤ 30 % de pares perdidos (esperado ~14–24 %).
3. Lote de las 5 `COMPLETA`, cada una dentro de su `max_runtime_s` (cota × 3).
4. Importadas con `--con-redes`: salidas completas (111 redes por campaña AE, 222 por Koopman), `bloques.json` con las mismas fechas en las 5, `w_lin_base.json` y época 0 en `hp_curvas.json` (su mediana de L_rec/L_lin igual a `w_lin_base.json`), y `<campaña>@x5` de las 2 Koopman cargable con `compare.load_campaign`.
5. `make test` y `make test-real` en verde; `EXPERIMENT-LOG.md` con tiempos reales contra cota.

## Fuera de alcance

Dashboard, elección entre modelos, calibración offline, descartar o reimportar campañas anteriores, regla de lectura, búsqueda de hiperparámetros y GPU.
