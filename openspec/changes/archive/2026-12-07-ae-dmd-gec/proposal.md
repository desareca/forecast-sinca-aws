## Why

`ae-dmd` quedó peor que el DMDc (test 26,2–28,1 frente a 24,7) con 20 épocas fijas y una búsqueda repartida en todo el año. Este change prueba, sobre el mismo AE con meteo, tres ajustes: early stopping sobre el mes de valid, búsqueda solo en ventanas GEC y β = 0,5 (D49–D50). Comparativo, no exige ganar.

## What Changes

- 4 campañas con meteo (`h` = 144, `m` = 24): encoder {MLP, Conv1D} × β {0, 0,5}. Redes iguales a `ae-dmd`; β pasa a número en [0, 1].
- Param `busqueda: "gec"`: 9 configs (d {64, 128, 256} × ridge {1e-3, 1e-4, 1e-5}) en las 18 valid de abr–sep 2023–2025; selección por F1 del `ICAP_zona` entre las configs a ≤ 5 % del mejor `rmse_pond`. Sin el param, `ae-dmd` no cambia.
- Early stopping por ventana y semilla sobre el `rmse_pond` del mes de valid (una red por d; A por ridge al final de cada época; mín. 15, máx. 60 épocas; lr a la mitad tras 3 sin mejorar; para tras 5; pesos de la mejor época).
- Test: entrena con todo su train durante la mediana de las mejores épocas (36 ventanas × 3 semillas), sin parada y con una sola bajada de lr.
- Se guardan la mejor época y la curva de valid por ventana y semilla.
- Script local que parte `rmse_pond`, `rmse` y F1 en GEC y fuera de GEC (valid, test, ref) desde `predictions.parquet`.
- Prueba corta con chequeo de red compartida frente a una red por ridge y cota por campaña; lote de las 4 con `sinca-lote`.

## Capabilities

### New Capabilities

### Modified Capabilities
- `ae-dmd`: `beta` en [0, 1]; búsqueda GEC con early stopping, mediana de épocas para el test, selección al 5 % y curvas guardadas.
- `comparacion`: partición GEC / fuera de GEC de las métricas por campaña.

## Impact

`src/sinca/train/` (`aedmd.py`, `config.py`, `zona.py`), `scripts/` (script GEC), `campaigns/` (4 JSON), `EXPERIMENT-LOG.md`. Sin dependencias ni infraestructura nuevas. ~16 h de jobs esperadas (~7 USD); máximo 4 × 10 h (~18 USD).

## Criterio de cierre

1. Lote de 4 campañas `COMPLETA`, cada job dentro de su `max_runtime_s`.
2. Cada campaña con `configs.json` de 9 entradas y `control_test`, la elegida por la regla del 5 %, curvas por ventana y semilla, `params.json` con las épocas del test, `reconstruccion.parquet` e `icap_zona` con clasificación.
3. Las 4 cargan en Modelos y no en DMD; las campañas anteriores no cambian.
4. `EXPERIMENT-LOG` con `rmse_pond`, `rmse` y F1 en GEC y fuera de GEC. Contra campañas anteriores se concluye con test; valid solo entre las 4 nuevas (la parada lo vio).
5. `make test` y `make test-real` en verde.

## Fuera de alcance

Pesos, calendario, GPU, otros anchos, lr o épocas, modos de A latente, dashboard (`dashboard-ae-dmd`), O3–O5.
