## Why

El DMD de 009 es autónomo: solo ve las 6 series de MP. Este change prueba si entradas externas lo mejoran: la meteo dentro del estado y el calendario como control (DMDc). Comparativo, no exige ganar. Se suma una campaña de control para atribuir el efecto a las entradas y no al espacio de búsqueda nuevo.

## What Changes

- Modelo `dmd_entradas` (multiserie, run `zona`) con `params.entradas ⊂ {meteo, calendario}`. El `dmd` de 009 no se toca.
- Meteo en el estado: variables de la regla B por estación (D19), sin `blh`, 24 h de retardos, huecos ≤ 4 h interpolados. La predicción usa solo las filas de MP.
- Calendario como control: `z_{t+1} = A z_t + B c_t`, con `c` = hora (sen/cos), día de la semana (sen/cos), feriado y GEC, conocido a futuro. Ridge sobre `[A B]`.
- Búsqueda de 27 por campaña: `h` {48, 72, 96} × `r` {64, 128, 256} × ridge {1e-2, 1e-3, 1e-4}; selección común (D29).
- 6 campañas: meteo, calendario, ambos (sin pesos) y control sin entradas (`dmd-base-sin-pesos`); además meteo y calendario con pesos.
- `operadores.npz` guarda `B`; `zona/params.json` anota la dimensión del estado.
- Guardia en `listar_dmd`: oculta del dashboard DMD y de Diagnóstico → DMD las campañas con meteo.
- Comparación por horas comunes (D23) contra `dmd-sin-pesos-20261129-0125`, persistencia y LightGBM B.

## Capabilities

### New Capabilities
- `dmd-entradas`: meteo en el estado, calendario como control, ajuste, rollout y búsqueda.

### Modified Capabilities
- `entrenamiento`: validación de `entradas` y salida de `zona/params.json`.
- `modos`: `operadores.npz` con `B` y dimensión del estado.
- `dashboard-dmd`: el selector omite campañas con meteo.

## Impact

`src/sinca/train/`, `src/sinca/features/build.py` (calendario factorizado, sin cambiar LightGBM), `dashboard/calc/campaigns.py`, `campaigns/`, `EXPERIMENT-LOG.md`. Sin Terraform ni dependencias nuevas. Costo: 6 jobs `ml.m5.2xlarge`.

## Criterio de cierre

1. Las 6 campañas terminan solas en AWS (`COMPLETA`).
2. Métricas completas (6 series × 36 valid, test y ref), `icap_zona` con clasificación (D32), modos en 37 ventanas con bootstrap en 2023-01, 2025-01 y test, `operadores.npz` con `B` y `dim_estado` anotada.
3. Tabla en `EXPERIMENT-LOG` por horas comunes (`rmse_pond` y clasificación del `ICAP_zona`) con conclusión, indicando las horas comunes que quedan.
4. `make test` en verde y 009 sin cambios.

## Fuera de alcance

Pronóstico meteorológico externo, adaptar el dashboard a estados con meteo, `blh`, variables nuevas de meteo, término constante, entradas con retardo.
