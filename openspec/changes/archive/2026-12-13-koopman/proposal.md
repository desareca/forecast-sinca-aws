## Why

Los AE de `ae-dmd` y `ae-dmd-gec` aprenden la red y sacan A por ridge, fuera del gradiente: bajan la reconstrucción pero no el error de pronóstico (O6). Este change entrena A junto con la red (Koopman) y mide si eso mejora el pronóstico de 24 h y el F1 del `ICAP_zona` (D55–D57; diseño en `docs/diseno-koopman.md`, sección 2). Comparativo, no exige ganar.

## What Changes

- Módulo nuevo `src/sinca/train/koopman.py` y modelo `koopman` (run `zona`). Reutiliza `aedmd.py` sin tocar `ae_dmd`.
- Dinámica `z_{t+1} = A z_t + B c_t`: A modal entrenable (|λ| < 1 por construcción), B solo para el calendario, meteo por el encoder.
- Encoders MLP y GRU; decoder común.
- Pérdida `L_rec + L_pred + w_lin·L_lin` con K = {1, 4, 8, 12, 16, 20, 24}.
- Precalentado: AE β0, ridge 1e-4 y P absorbida en encoder y decoder.
- 4 campañas {MLP, GRU} × {sin, con calendario}; búsqueda d {64, 128} en 12 ventanas valid; 3 semillas; selección por F1 dentro del 2 %; `E` fijo, sin early stopping.
- Salidas: principal, variantes `@ridge` y `@pre`, y diagnósticos (ρ(k), error de red y de dinámica, modos al inicio y al final).
- `compare.py` y `split_gec.py` aceptan `@ridge` y `@pre`; `zona.run` escribe variantes y archivos extra; el descriptivo del dashboard conoce `koopman`.
- Prueba corta en AWS (campañas `koop-prueba-mlp` y `koop-prueba-gru`, un lote de 2 en paralelo, descartadas después) con los casos y paradas de D57, precedida por un smoke local mínimo.
- Corrección de D47 y de su spec: `L_pred` es MSE por paso, no del promedio.

## Capabilities

### New Capabilities
- `koopman`: modelo, pérdida, precalentado, búsqueda, salidas, prueba corta y campañas.

### Modified Capabilities
- `ae-dmd`: `L_pred` es el MSE por paso (corrección de redacción; el código no cambia).
- `comparacion`: salidas alternas `@bc`, `@ridge` y `@pre`.

## Impact

`src/sinca/train/` (`koopman.py` nuevo, `config.py`, `zona.py`, `compare.py`, `gec.py`), `src/sinca/dashboard/calc/campaigns.py` (solo el descriptivo), `scripts/` (ayuda de `compare.py` y `split_gec.py`), `campaigns/` (`koop-prueba-mlp`, `koop-prueba-gru` y 4 JSON), `EXPERIMENT-LOG.md`. Sin dependencias ni infraestructura nuevas (`torch` ya está). Gasto: prueba, máximo total ~5,6 USD (2 corridas × 6 h). Las 4 campañas: esperado = Σ cotas × ~0,46 USD/h y máximo total = Σ `max_runtime_s` × ~0,46 USD/h; ambos se informan tras la prueba.

## Criterio de cierre

1. Prueba corta hecha, con `E`, `E0`, `w_lin` y la cota por campaña informados; campañas `koop-prueba-mlp` y `koop-prueba-gru` descartadas.
2. Lote de 4 campañas `COMPLETA` (o, si la cota de la GRU pasa de 10 h y el operador lo decide, el subconjunto acordado), cada job dentro de su `max_runtime_s`.
3. Cada campaña con `configs.json` de 2 entradas y `control_test`, `koopman_linealidad`, `koopman_error`, `koopman_modos` y `koopman_curvas`, `@ridge` y `@pre` por serie, e `icap_zona` con clasificación.
4. Las campañas cargan en Modelos (con `@ridge` y `@pre` en `compare.py`) y quedan fuera de DMD, Diagnóstico y AE; las anteriores no cambian.
5. `EXPERIMENT-LOG` con test y GEC / fuera de GEC en los 3 niveles de D57 y la regla de mejora.
6. `make test` y `make test-real` en verde.

## Fuera de alcance

Log del target, dashboard Koopman (`dashboard-koopman`), combinación por época (`combinacion`), GRU como dinámica, meteo pronosticada, pesos de las pérdidas como hiperparámetro, pérdida con los 24 pasos, Conv1D.
