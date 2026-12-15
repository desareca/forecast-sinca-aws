## Why

En `koopman-hp`, ρ mediana = 1,30 en valid y 1,16 en test: la dinámica latente predice peor que dejar el latente quieto. Si el DMDc también da ρ ≥ 1, el problema es del estado o del horizonte y no de Koopman. Este change mide ρ en el DMDc ya ajustado y decide con una regla fijada antes de correr (D62). Es local: sin AWS, sin campañas, gasto 0.

## What Changes

- `src/sinca/train/rho_dmdc.py`: funciones puras (rollout reducido con control, estados en `t` y `t+k`, `num`/`quieto`/ρ², agregación por ventana, tramo, k y zona GEC/fuera).
- `scripts/rho_dmdc.py` (delgado): lee `zona/operadores.npz` de `dmda-meteo-cal-sin-pesos-20261205-1959` (decide) y `dmda-meteo-sin-pesos-20261205-1958` (informa), arma las ventanas con el mismo código del job (`zona_frame`, `dmdc.states_in`) y escribe `data/comparacion/rho-dmdc.md`.
- Dos versiones de ρ: estado completo y solo el bloque MP actual (6 series en el instante más reciente). k ∈ {1, 4, 8, 12, 16, 20, 24}.
- La tabla trae, como referencia, ρ de `khp-mlp-sp` (semilla 0, `hp_linealidad`, espacio latente).
- Cierre: entrada en `EXPERIMENT-LOG.md`; el arquitecto agrega el resultado a D62 (escrita al proponer, con la regla).

## Capabilities

### New Capabilities
- `rho-dmdc`: medición de ρ del DMDc, tabla comparativa y regla de lectura D62.

### Modified Capabilities
- Ninguna.

## Impact

`src/sinca/train/rho_dmdc.py`, `scripts/rho_dmdc.py`, `data/comparacion/rho-dmdc.md`, `EXPERIMENT-LOG.md`. No cambia `dmdc`, `zona_frame`, `koopman*`, campañas, dashboard ni infraestructura. Sin dependencias nuevas.

## Criterio de cierre

1. Los tests sintéticos de ρ pasan (0 con dinámica exacta, 1 con K = I sin control, valores a mano, bloque MP = instante más reciente).
2. `data/comparacion/rho-dmdc.md` trae las 2 campañas, las 2 versiones, valid y test, GEC y fuera, y la columna `khp-mlp-sp`, sin NaN fuera de celdas sin filas.
3. La entrada de `EXPERIMENT-LOG` aplica la regla D62 y dice si la línea Koopman sigue o se cierra (o que hubo parada por valid y test en lados distintos).
