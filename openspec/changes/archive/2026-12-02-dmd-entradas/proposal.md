## Why

El DMD de 009 es autónomo: solo ve las 6 series de MP. Este change prueba si entradas externas lo mejoran: meteo en el estado y calendario como control (DMDc). Comparativo, no exige ganar. Una campaña de control separa el efecto de las entradas del efecto del espacio de búsqueda nuevo.

## What Changes

- Modelo `dmd_entradas` (run `zona`) con `params.entradas ⊂ {meteo, calendario}`; el `dmd` de 009 no se toca.
- Meteo: 5 series fijas (D42: Ñielol `pres` y `temp`, Las Encinas `temp` y `wspd`, Padre Las Casas II `wspd`), sin `blh`, 24 h de retardos en el estado (`6h + 120`); la predicción usa solo las filas de MP.
- Imputación de la meteo solo con la vecina y la misma hora, en modo causal (cualquier hora faltante con vecina, también en huecos abiertos, tope de 720 h desde el inicio del hueco; lo que la vecina no cubre, ffill del último valor disponible (observado o imputado) hasta 4 h, sin interpolar; D41/D42), con `fit` = `train` de cada ventana. Suma el modo `causal` (apagado por defecto) al módulo de `explora-meteo`.
- Calendario como control: `z_{t+1} = A z_t + B c_t`, con hora, día de la semana, feriado y GEC; ridge sobre `[A B]`.
- Búsqueda de 27 por campaña (`h` {48, 72, 96} × `r` {64, 128, 256} × ridge {1e-2, 1e-3, 1e-4}).
- 6 campañas: control sin entradas, meteo, calendario (sin y con pesos) y meteo + calendario.
- `operadores.npz` guarda `B`; `zona/params.json` anota la dimensión del estado.
- `listar_dmd` oculta las campañas con meteo del dashboard DMD y de Diagnóstico → DMD.
- Comparación por horas comunes (D23) frente a `dmd-sin-pesos-20261129-0125`, persistencia y LightGBM B.

## Capabilities

### New Capabilities
- `dmd-entradas`: meteo en el estado, calendario como control, ajuste, rollout y búsqueda.

### Modified Capabilities
- `imputacion-meteo`: modo `causal` opcional.
- `entrenamiento`: validación de `entradas` y `zona/params.json`.
- `modos`: `operadores.npz` con `B` y dimensión del estado.
- `dashboard-dmd`: el selector omite campañas con meteo.

## Impact

`src/sinca/train/`, `features/build.py` (calendario factorizado), `dashboard/calc/campaigns.py`, `campaigns/`, `EXPERIMENT-LOG.md`. `features/imputacion.py` (modo `causal` opcional). Sin Terraform ni dependencias nuevas. 6 jobs `ml.m5.2xlarge`.

## Criterio de cierre

1. Las 6 campañas terminan solas en AWS (`COMPLETA`).
2. Métricas completas, `icap_zona` con clasificación (D32), modos con bootstrap, `operadores.npz` con `B` y `dim_estado`.
3. Tabla por horas comunes (`rmse_pond` y clasificación) con conclusión en `EXPERIMENT-LOG`, con las horas comunes que quedan.
4. `make test` en verde y 009 sin cambios.

## Fuera de alcance

Pronóstico meteorológico externo, adaptar el dashboard a estados con meteo, `blh`, variables nuevas de meteo, la regla que reevalúa las series de meteo al reentrenar (producción, D42) y perfil o punto de rocío en la imputación.
