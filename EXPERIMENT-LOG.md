# EXPERIMENT-LOG

Una entrada por experimento o change de modelado. Breve: lo que no cabe aquí va en MLflow.

## Plantilla

## <fecha> — <change>: <qué se probó>

- **Hipótesis:**
- **Qué se probó:** datos (rango y partición), modelo y parámetros clave.
- **Resultado:** RMSE ponderado medio y por serie frente a la referencia, con el `run_id` de MLflow.
- **Decisión / siguiente paso:**

---

## Cifras de referencia (proyecto `forecast-sinca-aws-ref`, no reproducidas aún)

- **Test:** 2026-07-01 → 2026-10-04.
- **RMSE ponderado medio de las 6 series:** LightGBM 28.36 (28.17 si se restringe a las filas comunes con DMD); persistencia 27.14 (30.13 es el agregado de MLflow, no la media simple). **31.09 no es persistencia**: es el DMD GRU L=24 semilla 0, en test con train hasta junio y sobre filas comunes con LightGBM (ver la entrada del 2026-11-27).
- **Lo aprendido en AE, DMD y Koopman:** ver `EXPERIMENT-LOG.md` en `forecast-sinca-aws-ref`.

---

## Resumen — calibracion-salida: calibración de salida D65 (Grupos 1 y 2)

- **Grupo 1 (calibración al final, 4 campañas `cal-*`, lote `cal-g1-20261217-2219`):** en valid (filas comunes, `rmse_pond` / F1) `cal-dmdc` 17,31 / 0,7596 (alternativa 18,07 / 0,7837); `cal-ae-b0` 19,09 / 0,7234 (alternativa 17,52 / 0,7581); `cal-khp-lc` 19,13 / 0,7308 (alternativa 18,63 / 0,7912); `cal-khp-rid-c` 18,82 / 0,7451 (alternativa 19,06 / 0,8140). Criterios para seguir: (a1) sí (17,31 vs 17,3 local), (a2) AE y `khp-lc` no bajan y `khp-rid-c` baja, (b) no (falla `cal-khp-rid-c`: alternativa 1,057× la original). El operador decidió correr el Grupo 2.
- **Grupo 2 (calibración por época, 6 campañas `calep-*` contra su control, lote `cal-g2-20261218-1458`):** en valid (filas comunes, `rmse_pond` / F1) `calep-ae-b0` 16,00 / 0,7454 vs control 16,19 / 0,7407 (no cumple (i) ni (ii)); `calep-khp-lc` 22,12 / 0,6383 vs control 22,58 / 0,5517 (mejora (i y ii)); `calep-khp-rid-c` 20,47 / 0,6939 vs control 21,41 / 0,6800 (mejora (i)).
- `HALLAZGO:` calibración al final en DMDc: `rmse_pond` 18,07 → 17,31 y F1 0,7837 → 0,7596 en valid; test 24,88 / 0,6761 → 22,02 / 0,7073.
- `HALLAZGO:` entrenar sin bloques (20,24 % de pares en AE, 21,21 % en Koopman) y calibrar al final no baja `rmse_pond` en AE (+1,57 [0,75; 1,93]) ni en Koopman `khp-lc` (+0,50 [0,07; 0,97]); `khp-rid-c` −0,24 [−0,67; 0,60].
- `HALLAZGO:` calibración por época contra su control: AE 16,00 vs 16,19 (F1 0,7454 vs 0,7407), `khp-lc` 22,12 vs 22,58 (0,6383 vs 0,5517), `khp-rid-c` 20,47 vs 21,41 (0,6939 vs 0,6800); los intervalos de `rmse_pond` incluyen 0 en las 3.
- `HALLAZGO:` tiempos reales dentro de `max_runtime_s` en las 10 campañas; sobre cota `cal-dmdc` 1,126×, `cal-khp-rid-c` 1,042×, `calep-khp-rid-c` 1,066×, `calep-khp-lc-ctl` 1,012× y `calep-khp-rid-c-ctl` 1,156×.

---

## 2026-11-27 — entrenamiento-aws: 26.62 frente a 31.09 en el tramo `ref`

- **Hipótesis:** la diferencia entre el `rmse_pond` de persistencia de la campaña (26.62, media de las 6 series en `ref`) y la referencia 31.09 se explica por la ventana, la regla de filas evaluadas o la forma de promediar.
- **Qué se probó (solo lectura de `forecast-sinca-aws-ref`):** `pipeline/baseline/persistence.py` e `pipeline/icap/icap.py`; el sqlite de MLflow (`sinca-persistence-baseline` en test y `sinca-zona-persistence-aedmd-v1` en `sel`); `pipeline/analysis/sel_summary.py`.
- **Resultado:**
  - Ventana: igual. `ŷ(t) = mean(y(t−23 … t))` sobre la grilla horaria completa y `rolling(24, min_periods=24)`; el `18 h` de `MIN_HOURS_24H` es la regla SINCA del promedio móvil del ICAP, no del predictor de persistencia. El target también exige las 24 h.
  - Filas: la cifra documentada del ref (30.94 en `sel`) es sobre **filas comunes** con LightGBM y DMD (n = 1 407 por serie), no sobre todas las filas de persistencia. Nuestro `ref` evalúa todas las filas con las 24 h completas (n = 11 289 en 6 series).
  - Promediado: el resumen del ref usa la media simple de las 6 series, igual que `_campana`. El `test_weighted_rmse = 30.13` del run de MLflow es otro agregado (la media simple de sus series da 27.14).
  - **31.09 no es persistencia:** es DMD GRU L=24 semilla 0, RMSE ponderado medio en test con train hasta junio y filas comunes con LightGBM. La persistencia en ese repo da 30.94 (`sel`, filas comunes), 30.13 (agregado test) y 27.14 (media simple test; por serie 24.03 / 30.53 / 20.31 / 29.44 / 26.06 / 32.50).
  - Con la misma ventana y regla, la persistencia del ref da 27.14 y la nuestra 26.62 (por serie 23.51 / 30.40 / 19.24 / 29.05 / 25.23 / 32.31). La diferencia restante (~0.5) es del conjunto de filas y del corte de datos validados: el run del ref registra n = 10 319 y el nuestro 11 289.
- **Decisión / siguiente paso:** 31.09 queda corregido a 27.14 (media simple test) como referencia de persistencia; para LightGBM, 006 debe usar 28.36 (todas las filas válidas), no 28.17 (filas comunes con DMD). El criterio de cierre no exige igualar ninguna cifra. Campaña `persistencia-20261127-2232`, run `_campana` `de596f76d7bd42ed9cc46ce73dab46e7`.

---

## 2026-11-28 - baseline: LightGBM A y B frente a la persistencia

- **Hipótesis:** las covariables meteorológicas por estación (H1) aportan sobre la persistencia, y quedarse solo con las que cubren ≥ 50 % de 2024-2025 (B) no empeora frente a A.
- **Qué se probó:** 6 series y las 36 ventanas mensuales (`valid` de 2023-01 a 2025-12, `test` 2026-01-01 a 2026-11-22; `ref` es el subconjunto 2026-07-01 a 2026-10-04). LightGBM por ventana con 20 configuraciones muestreadas de 6561 con `seed` 0 (las mismas para A y B), selección por `rmse_pond` medio en `valid`, sin early stopping, pesos de los picos (D22). A = 22 features; B = A sin las de cobertura < 50 %: PLC II temp, rhum y glob; Las Encinas rhum y glob; Ñielol glob. Campañas `lightgbm-a-20261128-1127` y `lightgbm-b-20261128-1128` (`ml.m5.2xlarge`, 23–25 min por job), runs `_campana` `02910c6105c8416fbb572db708f249f8` y `fa3a3efef9ad4daf9a7145893360efe7`. Detalle completo en `data/comparacion/baseline.md`.
- **Resultado (`rmse_pond` promedio de las 6 series):**

| base | valid todas | test todas | ref todas | valid comunes | test comunes | ref comunes |
|---|---|---|---|---|---|---|
| persistencia | 18.46 | 25.11 | 26.62 | 18.46 | 25.11 | 26.62 |
| LightGBM A | 19.28 | 23.82 | 23.80 | 19.41 | 23.58 | 23.85 |
| LightGBM B | 19.16 | 23.41 | 23.53 | 19.28 | 23.26 | 23.57 |

  - `ref` 23.53 (B) y 23.80 (A) frente a 26.62 de la persistencia; 28.36 es el LightGBM de la referencia (informativo, otro conjunto de filas).
  - Por serie en `ref` (comunes): MP2.5 PLC II 25.33 (A) / 24.58 (B) frente a 32.31; MP2.5 Las Encinas 28.93 / 28.72 frente a 30.40; MP10 Las Encinas 17.70 / 17.34 frente a 23.51; MP10 Ñielol 15.94 / 15.94 frente a 19.24; MP10 PLC II 21.21 / 21.42 frente a 25.23; **MP2.5 Ñielol 34.14 / 34.14 frente a 29.05**, la única serie donde la persistencia gana.
  - Picos de MP2.5 en `ref` (comunes): PLC II 25.33 / 24.58 frente a 31.94; Ñielol 32.55 / 32.55 frente a 34.45; Las Encinas 29.41 / 29.52 frente a 30.79. `sesgo_picos` queda cerca de 0 en PLC II y Las Encinas (+4.84 / +4.15 y +6.45 / +5.34 frente a −16.33 y −16.02); Ñielol sigue en −1.51. En MP10 los picos empeoran: PLC II `test` 73.70 / 76.20 frente a 51.35 (n = 19) y Las Encinas `test` 72.13 / 69.77 frente a 62.58 (n = 14), con `sesgo_picos` de −70 a −98.
  - `ICAP_zona` (comunes), `rmse` horario: `valid` 64.57 (A) / 62.69 (B) frente a 48.32; `test` 57.77 / 58.29 frente a 53.60; `ref` 59.62 / 58.69 frente a 62.77. Episodios por día en `ref`: recall 1.00 / 1.00 frente a 0.69; precision 0.54 / 0.54 frente a 0.69.
  - `test` frente a `valid`: LightGBM 23.26 (B) en test contra 19.28 en valid; la persistencia 25.11 contra 18.46. La brecha de test es menor en LightGBM (3,9 puntos) que en la persistencia (6,7).
- **Decisión / siguiente paso:** A y B quedan prácticamente empatadas (B entre 0,05 y 0,3 mejor). Las dos superan a la persistencia en `test` y `ref`, y en picos y sesgo de picos de MP2.5, y pierden en `valid` y en el `rmse` del ICAP de `valid`/`test` (recall alto, precision baja). El criterio de cierre no exige ganar. Sigue 007 (dashboard de modelos).
- **Corrida fallida:** el primer intento (`lightgbm-a-20261128-0016`, `ml.m5.large`, `max_runtime_s` 1860) cortó los 12 jobs por tiempo (`MaxRuntimeExceeded`); con 8 vCPU el mismo job tarda 23–25 min.

---

## 2026-11-29 - dmd: DMD multiserie frente a la persistencia y LightGBM

- **Hipótesis:** un solo sistema lineal dinámico (D28) sobre las 6 series, con un operador de retardo ajustado por DMD y rollout de 24 h del promedio, alcanza a la persistencia y a LightGBM en `rmse_pond` e `ICAP_zona`, y los pesos por pico (D22) mejoran los picos.
- **Qué se probó:** 6 series, 36 ventanas `valid` de 2023-01 a 2025-12, `test` 2026-01-01 a 2026-11-22 y `ref` (2026-07-01 a 2026-10-04, subconjunto de `test`). Espacio de 48 configuraciones (`h` 24/48/72 × `r` 16/32/64/128 × `exacto`/`recorte`/`ridge-1e-4`/`ridge-1e-2`), selección única por `rmse_pond` medio de las 36 `valid` puntuadas en las filas comunes de las 48 de cada ventana, bootstrap de bloques de 168 h con 100 réplicas en `2023-01`, `2025-01` y `test`. Imagen `ccca8f5e6331`: corrige el `ridge` a `lambda = epsilon * sigma_1^2` (D29) y la puntuación en filas comunes. Campañas `dmd-sin-pesos-20261129-0125` (379 s de job, run `_campana` `e30b470f729d4877ac11c192df1889da`) y `dmd-con-pesos-20261129-0127` (380 s, run `_campana` `2e004ed82d794a19b04b6d8992d9b011`), ambas `COMPLETA`. Detalle en `data/comparacion/dmd.md`.
- **Resultado (`rmse_pond` promedio de las 6 series, horas comunes de las 5 campañas):**

| base | valid | test | ref |
|---|---|---|---|
| persistencia | 18.47 | 25.29 | 26.61 |
| LightGBM A | 19.52 | 23.75 | 23.96 |
| LightGBM B | 19.39 | 23.42 | 23.69 |
| DMD sin pesos | 18.67 | 25.84 | 25.69 |
| DMD con pesos | 21.57 | 25.89 | 27.73 |

  - El DMD sin pesos queda entre la persistencia y LightGBM en `test` y `ref` (25.84 / 25.69 frente a 25.29 / 26.61 de la persistencia y 23.42 / 23.69 de B) y por delante de LightGBM en `valid` (18.67 frente a 19.39). Sobre sus filas propias: 18.60 / 25.63 / 25.57.
  - `ICAP_zona` (comunes), `rmse` horario: el DMD sin pesos es el mejor en `valid` y `test` (44.79 y 46.76 frente a 48.74 / 54.14 de la persistencia y 62.86 / 57.46 de B); en `ref` 57.32 frente a 62.60 y 58.30.
  - Clasificación por día del `ICAP_zona` (comunes; fuente `metricas.parquet`: el MLflow del baseline no tiene estas métricas):

| base | test tp/fn/fp/tn | acc | recall | precision | f1 | ref tp/fn/fp/tn | acc | recall | precision | f1 |
|---|---|---|---|---|---|---|---|---|---|---|
| persistencia | 20/11/13/147 | 0.87 | 0.65 | 0.61 | 0.62 | 7/4/4/38 | 0.85 | 0.64 | 0.64 | 0.64 |
| LightGBM A | 28/3/25/135 | 0.85 | 0.90 | 0.53 | 0.67 | 11/0/11/31 | 0.79 | 1.00 | 0.50 | 0.67 |
| LightGBM B | 29/2/25/135 | 0.86 | 0.94 | 0.54 | 0.68 | 11/0/11/31 | 0.79 | 1.00 | 0.50 | 0.67 |
| DMD sin pesos | 20/11/12/148 | 0.88 | 0.65 | 0.62 | 0.63 | 8/3/6/36 | 0.83 | 0.73 | 0.57 | 0.64 |
| DMD con pesos | 20/11/17/143 | 0.85 | 0.65 | 0.54 | 0.59 | 7/4/6/36 | 0.81 | 0.64 | 0.54 | 0.58 |

  - En `valid` (comunes) el DMD sin pesos saca 79/31/35/442 (acc 0.89, f1 0.71), el con pesos 73/37/33/444 (0.88, 0.68); la persistencia 79/31/40/437 (0.88, 0.69) y LightGBM B 103/7/137/340 (0.75, 0.59). El DMD y la persistencia aciertan los días sin episodio y dejan escapar los días con episodio; LightGBM hace lo contrario.
  - Horas comunes: 145 016 filas (24 169 horas por serie, 78.4 % de las filas de LightGBM). Las dos campañas DMD entran con 154 080 filas frente a 184 913 de cada LightGBM (pierden 16.7 %), porque las dos eligieron `h=72`.
  - Configuración elegida: sin pesos `h=72`, `r=128`, `ridge-1e-4`; con pesos `h=72`, `r=128`, `ridge-1e-2`. Las dos en el borde del espacio en `h` y `r`. Con el `ridge` corregido el control sí mueve el puntaje; las campañas previas (`-0044` y `-0055`, `ridge` sin escalar) quedan descartadas.
  - Efecto de los pesos: sobre las filas propias de cada campaña empeora `rmse_pond` en `valid` (18.60 a 21.53) y `ref` (25.57 a 27.63) y deja `test` casi igual (25.63 a 25.58); empeora el `rmse` horario del `ICAP_zona` (46.2 a 64.2 en `test`) y el `f1` por día (0.63 a 0.59 en `test`). Lo único que mejora es MP2.5 Ñielol de `ref`, de 31.49 a 23.40, el mejor de las cinco bases en esa serie. Los modos de las dos campañas no se comparan como el mismo sistema: los modos con pesos son los del sistema ponderado.
- **Decisión / siguiente paso:** el DMD sin pesos es un tercer comparable: no gana en `rmse_pond` (queda 0.55 por detrás de la persistencia en `test` y 0.92 en `ref`), pero es el mejor en el `rmse` horario del `ICAP_zona` de `valid` y `test` y empata con la persistencia en la clasificación por día. Los pesos por pico no compensan: solo rescatan una serie. El criterio de cierre no pide ganar.

---

## 2026-12-02 - dmd-entradas: meteo (5 series D42), calendario y pesos en el DMDc

- **Hipótesis:** agregar al DMD (009) un bloque de meteo causal y/o el calendario como control mejora `rmse_pond` e `ICAP_zona` frente al control sin entradas, y los pesos por pico siguen sin compensar.
- **Qué se probó:** 6 series, 36 ventanas `valid` de 2023-01 a 2025-12, `test` 2026-01-01 a 2026-11-22 y `ref` (2026-07-01 a 2026-10-04, subconjunto de `test`). DMDc con estado `[MP 6×h ; meteo 5×24]` y, si se pide, calendario `6×24`; 27 configuraciones `h` 48/72/96 × `r` 64/128/256 × ridge 1e-2/1e-3/1e-4, selección única por `rmse_pond` medio de las 6 series en las filas comunes de las 27 por ventana (como en 009), bootstrap de bloques de 168 h con 100 réplicas en `2023-01`, `2025-01` y `test`. Imagen `dbb070c46833`, `ml.m5.2xlarge`, jobs de 496 a 665 s (`max_runtime_s` 9000, cota del 3c.2); las 6 campañas `COMPLETA`. Detalle en `data/comparacion/dmd-entradas.md` y `dmd-entradas-*.md`.
  - La meteo son las 5 series de D42 (Ñielol pres, Ñielol temp, Las Encinas temp, Las Encinas wspd, PLC II wspd) imputadas con la vecina causal (fit = `train` de cada ventana) y ffill de hasta 4 h; ningún valor de meteo en `t` usa datos posteriores a `t`. Horas imputadas por serie (vecina 2024-2025/test; ffill extra; NaN restante): Ñielol pres 204/41 (10/1; 9/0), Ñielol temp 167/38 (16/1; 8/0), Las Encinas temp 354/75 (16/1; 8/0), Las Encinas wspd 412/68 (14/1; 4/0), PLC II wspd 495/299 (14/1; 4/0).
- **Resultado (`rmse_pond` promedio de las 6 series, horas comunes de las 9 campañas):**

| base | valid | test | ref |
|---|---|---|---|
| persistencia | 18.80 | 25.06 | 26.32 |
| LightGBM B | 19.96 | 23.41 | 23.73 |
| 009 DMD sin pesos | 19.03 | 25.69 | 25.64 |
| control (sin entradas) | 18.78 | 25.96 | 25.94 |
| meteo sin pesos | 18.48 | 24.85 | 24.47 |
| meteo con pesos | 24.54 | 24.97 | 27.31 |
| calendario sin pesos | 18.64 | 25.59 | 25.75 |
| calendario con pesos | 24.19 | 25.43 | 27.04 |
| meteo + calendario sin pesos | 18.30 | 24.12 | 24.08 |

  - Horas comunes: 138 405 filas (frente a 145 016 en la comparación de 009 con 5 campañas); las 5 campañas sin meteo-cal eligen `h=96`, que recorta más filas.
  - `ICAP_zona` (comunes), `rmse` horario: control 45.52 / 46.42 / 56.16; meteo sin pesos 43.69 / 44.20 / 53.19; meteo con pesos 63.63 / 64.96 / 76.62; calendario sin pesos 45.06 / 45.47 / 55.30; calendario con pesos 62.81 / 70.59 / 78.73; meteo + calendario sin pesos 42.84 / 43.20 / 52.70 (mejor que persistencia 50.02 / 53.75 / 61.05 y que LightGBM B 64.10 / 57.64 / 58.42).
  - Clasificación por día del `ICAP_zona` (comunes; `tp/fn/fp/tn · accuracy/recall/precision/f1`; fuente `metricas.parquet`: el MLflow del baseline no tiene estas métricas):

| base | valid | test | ref |
|---|---|---|---|
| persistencia | 74/30/38/415 · .88/.71/.66/.69 | 20/11/12/146 · .88/.65/.62/.63 | 7/4/3/38 · .87/.64/.70/.67 |
| LightGBM B | 97/7/133/320 · .75/.93/.42/.58 | 29/2/24/134 · .86/.94/.55/.69 | 11/0/10/31 · .81/1.00/.52/.69 |
| 009 DMD sin pesos | 75/29/33/420 · .89/.72/.69/.71 | 20/11/11/147 · .88/.65/.65/.65 | 8/3/5/36 · .85/.73/.62/.67 |
| control (sin entradas) | 77/27/29/424 · .90/.74/.73/.73 | 20/11/12/146 · .88/.65/.62/.63 | 8/3/5/36 · .85/.73/.62/.67 |
| meteo sin pesos | 82/22/31/422 · .90/.79/.73/.76 | 22/9/10/148 · .90/.71/.69/.70 | 8/3/4/37 · .87/.73/.67/.70 |
| meteo con pesos | 89/15/62/391 · .86/.86/.59/.70 | 25/6/27/131 · .83/.81/.48/.60 | 8/3/11/30 · .73/.73/.42/.53 |
| calendario sin pesos | 80/24/39/414 · .89/.77/.67/.72 | 22/9/12/146 · .89/.71/.65/.68 | 8/3/5/36 · .85/.73/.62/.67 |
| calendario con pesos | 78/26/54/399 · .86/.75/.59/.66 | 24/7/18/140 · .87/.77/.57/.66 | 9/2/7/34 · .83/.82/.56/.67 |
| meteo + calendario sin pesos | 87/17/38/415 · .90/.84/.70/.76 | 20/11/14/144 · .87/.65/.59/.62 | 7/4/6/35 · .81/.64/.54/.58 |

  - Configuración elegida (todas con `r` en el tope 256; `dim_estado` y `|λ|` máximo de `Ã` sobre las 37 ventanas):

| campaña | `h` | ridge | `dim_estado` | max `\|λ\|` |
|---|---|---|---|---|
| control (sin entradas) | 96 | 1e-4 | 576 | 0.9985 |
| meteo sin pesos | 96 | 1e-3 | 696 | 0.9972 |
| meteo con pesos | 96 | 1e-2 | 696 | 0.9954 |
| calendario sin pesos | 96 | 1e-4 | 576 | 0.9968 |
| calendario con pesos | 96 | 1e-2 | 576 | 0.9948 |
| meteo + calendario sin pesos | 48 | 1e-4 | 408 | 0.9919 |

  - Efecto frente al control (horas comunes de cada comparación de a pares, `rmse_pond` valid/test/ref y `ICAP_zona` horario): meteo −0.26 / −1.07 / −1.47 y −1.83 / −2.22 / −2.97; calendario −0.13 / −0.36 / −0.16 y −0.46 / −0.95 / −0.86; los dos −0.41 / −1.76 / −1.90 y −2.68 / −3.22 / −3.46.
  - Efecto de los pesos (misma meteo o calendario, horas comunes del par): meteo 18.45/24.66/24.37 a 24.55/24.76/27.36; calendario 18.58/25.37/25.68 a 24.04/25.16/27.07. Empeora `valid` entre 5.3 y 5.8, deja `test` casi igual (entre 0.2 y 0.6 mejor) y empeora `ref` entre 1.2 y 1.5; el `ICAP_zona` horario sube entre 17 y 24.
  - Frente a LightGBM B, la mejor nueva (meteo + calendario sin pesos) queda 0.71 por detrás en `test` (24.12 frente a 23.41) y 0.35 en `ref` (24.08 frente a 23.73), y gana en `valid` (18.30 frente a 19.96).
  - Los modos con pesos y con entradas no se comparan como el mismo sistema: los modos de cada campaña son los del sistema ajustado con sus pesos y su estado aumentado.
  - `HALLAZGO:` las 6 elegidas caen en el borde del espacio (`r=256` en las 6; `h=96` en 5 y `h=48` en meteo + calendario).
  - `HALLAZGO:` `|λ| ≤ 1` en las 37 ventanas de las 6 campañas; el máximo es 0.9985 (control, 2024-07).
  - `HALLAZGO:` con pesos, `rmse_pond` de `valid` sube 5.3–5.8 y el `ICAP_zona` horario 17–24 en las cuatro campañas ponderadas.
  - `HALLAZGO:` meteo + calendario sin pesos mejora `rmse_pond` de `test` y `ref` frente al control pero baja el `f1` por día de `test` (0.63 a 0.62) y de `ref` (0.67 a 0.58), por más falsos negativos (11/14 y 4/6).
- **Decisión / siguiente paso:** la meteo es lo que aporta (mejor `rmse_pond`, `ICAP_zona` y `f1`); el calendario casi no mueve el puntaje y los dos juntos dan el mejor `rmse_pond` del DMDc, a 0.35–0.71 de LightGBM B. Los pesos vuelven a empeorar `valid`, `ref` y el `ICAP_zona`. Las 6 campañas quedan `COMPLETA` e importadas (runs `_campana` `cb56b4d1ae50`, `2cb5c5a98c3a`, `5d55cb166d05`, `7ab267c7896e`, `fcfb47f360d9`, `0ea580c45c62`). Cierre del change.

---

## 2026-12-05 - dmd-ampliado: espacio de 72 configs, selección por F1 y meteo de test guardada

- **Hipótesis:** ampliar el espacio del `DMDc` (`h` {24, 48, 96, 144} × meteo {24, 48} × `r` {256, 384, completo} × ridge 1e-3/1e-4/1e-5) y elegir por F1 entre las configs con `rmse_pond` ≤ 1.02 × el mejor mejora la clasificación del `ICAP_zona` sin perder `rmse_pond` frente a las homólogas de 011; comparativo, no exige ganar.
- **Qué se probó:** 6 series, 36 ventanas `valid` de 2023-01 a 2025-12, `test` 2026-01-01 a 2026-11-22 y `ref` (2026-07-01 a 2026-10-04). `dmd_entradas` con `espacio = "ampliado"`: 72 configs (66 calculadas y 6 `duplicada_de`), meteo de 5 series (D42) y, en una campaña, calendario; meteo de test guardada (`meteo_test.parquet`) para el dashboard. Bootstrap de 168 h con 100 réplicas en `2023-01`, `2025-01` y `test`. Campañas `dmda-meteo-sin-pesos-20261205-1958` (job 2191 s) y `dmda-meteo-cal-sin-pesos-20261205-1959` (2819 s), `ml.m5.2xlarge`, `max_runtime_s` 7800; ambas `COMPLETA`. Runs `_campana` `d86cf3d862264275bb80316dd1603467` y `feb4fa31b41b4e12a09528f4840f2ed5`. Detalle en `data/comparacion/dmd-ampliado{,-meteo,-meteo-cal}.md`.
- **Resultado (`rmse_pond` promedio de las 6 series, horas comunes de las 6 campañas, 126 252 filas):**

| base | valid | test | ref |
|---|---|---|---|
| persistencia | 18.80 | 24.90 | 26.35 |
| LightGBM B | 19.54 | 23.58 | 23.82 |
| 011 meteo sin pesos | 18.34 | 24.97 | 24.69 |
| 011 meteo + calendario sin pesos | 18.02 | 24.24 | 24.30 |
| nueva meteo sin pesos | 18.41 | 24.72 | 24.20 |
| nueva meteo + calendario sin pesos | 18.30 | 24.68 | 24.14 |

  - Horas comunes: 126 252 filas (frente a 138 405 en la comparación de 011), porque las 2 nuevas eligen `h` = 144 y recortan más filas. Por pares, nueva frente a su homóloga: 134 070 filas (meteo) y 133 926 (meteo + calendario).
  - `ICAP_zona` (comunes), `rmse` horario: nueva meteo 43.83 / 44.06 / 52.52; nueva meteo + calendario 43.25 / 43.79 / 52.28; frente a 011 meteo 44.11 / 44.39 / 53.14, 011 meteo + calendario 42.94 / 43.36 / 52.65, persistencia 50.43 / 53.48 / 60.94 y LightGBM B 62.68 / 57.47 / 58.43.
  - Clasificación por día del `ICAP_zona` (comunes; `tp/fn/fp/tn · accuracy/recall/precision/f1`; fuente `metricas.parquet`: el MLflow del baseline no trae la clasificación):

| base | tramo | tp | fn | fp | tn | accuracy | recall | precision | f1 |
|---|---|---|---|---|---|---|---|---|---|
| persistencia | valid | 68 | 28 | 32 | 374 | 0.88 | 0.71 | 0.68 | 0.69 |
| persistencia | test | 18 | 11 | 12 | 143 | 0.88 | 0.62 | 0.60 | 0.61 |
| LightGBM B | valid | 89 | 7 | 120 | 286 | 0.75 | 0.93 | 0.43 | 0.58 |
| LightGBM B | test | 27 | 2 | 24 | 131 | 0.86 | 0.93 | 0.53 | 0.68 |
| 011 meteo sin pesos | valid | 74 | 22 | 25 | 381 | 0.91 | 0.77 | 0.75 | 0.76 |
| 011 meteo sin pesos | test | 20 | 9 | 10 | 145 | 0.90 | 0.69 | 0.67 | 0.68 |
| 011 meteo + cal sin pesos | valid | 79 | 17 | 32 | 374 | 0.90 | 0.82 | 0.71 | 0.76 |
| 011 meteo + cal sin pesos | test | 18 | 11 | 14 | 141 | 0.86 | 0.62 | 0.56 | 0.59 |
| nueva meteo sin pesos | valid | 79 | 17 | 24 | 382 | 0.92 | 0.82 | 0.77 | 0.79 |
| nueva meteo sin pesos | test | 20 | 9 | 12 | 143 | 0.89 | 0.69 | 0.62 | 0.66 |
| nueva meteo + cal sin pesos | valid | 80 | 16 | 26 | 380 | 0.92 | 0.83 | 0.75 | 0.79 |
| nueva meteo + cal sin pesos | test | 20 | 9 | 13 | 142 | 0.88 | 0.69 | 0.61 | 0.65 |

  - Configuración elegida (las 2 en el borde superior del espacio: `h` = 144 es el máximo y `r` = completo el máximo; `m` en el borde: 24 es el mínimo en meteo y 48 el máximo en meteo + calendario):

| campaña | h | m | r | ridge | `dim_estado` | max abs λ | `n_en_tolerancia` | días |
|---|---|---|---|---|---|---|---|---|
| nueva meteo sin pesos | 144 | 24 | completo | 1e-3 | 984 | 0.9993 (2025-01) | 57 | 593 |
| nueva meteo + cal sin pesos | 144 | 48 | completo | 1e-3 | 1104 | 0.9981 (2025-01) | 51 | 593 |

  - `|λ| ≤ 1` en las 37 ventanas de las 2 campañas.
  - `control_test` (la elegida contra la mejor por `rmse_pond`; ajuste extra de `test`; `rmse_pond`/F1 y días):

| campaña | mejor por `rmse_pond` (test) | rmse/F1 | elegida (test) | rmse/F1 |
|---|---|---|---|---|
| nueva meteo sin pesos | `h` 48, `m` 48, completo, 1e-4 | 24.08 / 0.617 (233 d) | `h` 144, `m` 24, completo, 1e-3 | 24.54 / 0.686 (217 d) |
| nueva meteo + cal sin pesos | `h` 48, `m` 48, completo, 1e-4 | 24.16 / 0.625 (233 d) | `h` 144, `m` 48, completo, 1e-3 | 24.50 / 0.676 (217 d) |

  - El `rmse_pond` de la elegida en `test` coincide con `metricas.parquet` (24.54 y 24.50). La selección por F1 cuesta +0.46 / +0.34 de `rmse_pond` en `test` frente a la mejor por `rmse_pond` y gana +0.069 / +0.051 de F1.
  - Efecto frente a la homóloga de 011 (6 comunes): meteo valida 18.41 contra 18.34 (+0.07), `test` 24.72 contra 24.97 (−0.25) y `ref` 24.20 contra 24.69 (−0.49); meteo + calendario 18.30 contra 18.02 (+0.28), 24.68 contra 24.24 (+0.44) y 24.14 contra 24.30 (−0.16). El calendario entre las 2 nuevas casi no mueve el puntaje (valid −0.11, `test` −0.04, `ref` −0.06).
  - Frente a LightGBM B, la nueva meteo queda −1.13 en `valid`, +1.14 en `test` y +0.38 en `ref`; la nueva meteo + calendario −1.24, +1.10 y +0.32. Frente a la persistencia: −0.39 / −0.18 / −2.15 y −0.50 / −0.22 / −2.21.
  - Los modos con meteo, calendario o `h` distinto no se comparan como el mismo sistema: los modos de cada campaña son los del sistema ajustado con su estado aumentado y su `h`.
- **Tabla completa de las 72 configs** (`h`, `m`, `r`, ridge, `r_efectivo`, `puntaje`, F1, `en_tolerancia`):

  Nueva meteo sin pesos:

| h | m | r | ridge | r_ef | puntaje | F1 | en_tol |
|---|---|---|---|---|---|---|---|
| 24 | 24 | 256 | 1e-3 | 256 | 18.438 | 0.753 | sí |
| 24 | 24 | 256 | 1e-4 | 256 | 18.369 | 0.772 | sí |
| 24 | 24 | 256 | 1e-5 | 256 | 18.465 | 0.759 | sí |
| 24 | 24 | 384 | 1e-3 | 264 | 18.438 | 0.753 | sí |
| 24 | 24 | 384 | 1e-4 | 264 | 18.368 | 0.772 | sí |
| 24 | 24 | 384 | 1e-5 | 264 | 18.464 | 0.759 | sí |
| 24 | 24 | completo | 1e-3 | 264 | 18.438 | 0.753 | sí |
| 24 | 24 | completo | 1e-4 | 264 | 18.368 | 0.772 | sí |
| 24 | 24 | completo | 1e-5 | 264 | 18.464 | 0.759 | sí |
| 24 | 48 | 256 | 1e-3 | 256 | 18.435 | 0.756 | sí |
| 24 | 48 | 256 | 1e-4 | 256 | 18.317 | 0.767 | sí |
| 24 | 48 | 256 | 1e-5 | 256 | 18.699 | 0.728 | no |
| 24 | 48 | 384 | 1e-3 | 384 | 18.434 | 0.751 | sí |
| 24 | 48 | 384 | 1e-4 | 384 | 18.289 | 0.765 | sí |
| 24 | 48 | 384 | 1e-5 | 384 | 18.390 | 0.779 | sí |
| 24 | 48 | completo | 1e-3 | 384 | 18.434 | 0.751 | sí |
| 24 | 48 | completo | 1e-4 | 384 | 18.289 | 0.765 | sí |
| 24 | 48 | completo | 1e-5 | 384 | 18.390 | 0.779 | sí |
| 48 | 24 | 256 | 1e-3 | 256 | 18.437 | 0.749 | sí |
| 48 | 24 | 256 | 1e-4 | 256 | 18.346 | 0.759 | sí |
| 48 | 24 | 256 | 1e-5 | 256 | 18.695 | 0.776 | no |
| 48 | 24 | 384 | 1e-3 | 384 | 18.432 | 0.754 | sí |
| 48 | 24 | 384 | 1e-4 | 384 | 18.287 | 0.749 | sí |
| 48 | 24 | 384 | 1e-5 | 384 | 18.416 | 0.770 | sí |
| 48 | 24 | completo | 1e-3 | 408 | 18.432 | 0.754 | sí |
| 48 | 24 | completo | 1e-4 | 408 | 18.285 | 0.749 | sí |
| 48 | 24 | completo | 1e-5 | 408 | 18.380 | 0.764 | sí |
| 48 | 48 | 256 | 1e-3 | 256 | 18.392 | 0.746 | sí |
| 48 | 48 | 256 | 1e-4 | 256 | 18.385 | 0.755 | sí |
| 48 | 48 | 256 | 1e-5 | 256 | 18.742 | 0.744 | no |
| 48 | 48 | 384 | 1e-3 | 384 | 18.377 | 0.746 | sí |
| 48 | 48 | 384 | 1e-4 | 384 | 18.229 | 0.755 | sí |
| 48 | 48 | 384 | 1e-5 | 384 | 18.484 | 0.763 | sí |
| 48 | 48 | completo | 1e-3 | 528 | 18.375 | 0.746 | sí |
| 48 | 48 | completo | 1e-4 | 528 | 18.209 | 0.763 | sí |
| 48 | 48 | completo | 1e-5 | 528 | 18.284 | 0.758 | sí |
| 96 | 24 | 256 | 1e-3 | 256 | 18.335 | 0.759 | sí |
| 96 | 24 | 256 | 1e-4 | 256 | 18.422 | 0.753 | sí |
| 96 | 24 | 256 | 1e-5 | 256 | 18.641 | 0.742 | no |
| 96 | 24 | 384 | 1e-3 | 384 | 18.331 | 0.754 | sí |
| 96 | 24 | 384 | 1e-4 | 384 | 18.402 | 0.760 | sí |
| 96 | 24 | 384 | 1e-5 | 384 | 18.907 | 0.748 | no |
| 96 | 24 | completo | 1e-3 | 696 | 18.322 | 0.754 | sí |
| 96 | 24 | completo | 1e-4 | 696 | 18.281 | 0.747 | sí |
| 96 | 24 | completo | 1e-5 | 696 | 18.520 | 0.744 | sí |
| 96 | 48 | 256 | 1e-3 | 256 | 18.333 | 0.766 | sí |
| 96 | 48 | 256 | 1e-4 | 256 | 18.452 | 0.752 | sí |
| 96 | 48 | 256 | 1e-5 | 256 | 18.701 | 0.742 | no |
| 96 | 48 | 384 | 1e-3 | 384 | 18.323 | 0.759 | sí |
| 96 | 48 | 384 | 1e-4 | 384 | 18.385 | 0.739 | sí |
| 96 | 48 | 384 | 1e-5 | 384 | 18.721 | 0.730 | no |
| 96 | 48 | completo | 1e-3 | 816 | 18.311 | 0.759 | sí |
| 96 | 48 | completo | 1e-4 | 816 | 18.278 | 0.755 | sí |
| 96 | 48 | completo | 1e-5 | 816 | 18.505 | 0.753 | sí |
| 144 | 24 | 256 | 1e-3 | 256 | 18.436 | 0.787 | sí |
| 144 | 24 | 256 | 1e-4 | 256 | 18.597 | 0.755 | no |
| 144 | 24 | 256 | 1e-5 | 256 | 18.859 | 0.733 | no |
| 144 | 24 | 384 | 1e-3 | 384 | 18.421 | 0.787 | sí |
| 144 | 24 | 384 | 1e-4 | 384 | 18.560 | 0.770 | sí |
| 144 | 24 | 384 | 1e-5 | 384 | 18.955 | 0.763 | no |
| 144 | 24 | completo | 1e-3 | 984 | 18.407 | 0.792 | sí |
| 144 | 24 | completo | 1e-4 | 984 | 18.405 | 0.759 | sí |
| 144 | 24 | completo | 1e-5 | 984 | 18.831 | 0.739 | no |
| 144 | 48 | 256 | 1e-3 | 256 | 18.412 | 0.792 | sí |
| 144 | 48 | 256 | 1e-4 | 256 | 18.587 | 0.760 | no |
| 144 | 48 | 256 | 1e-5 | 256 | 18.895 | 0.754 | no |
| 144 | 48 | 384 | 1e-3 | 384 | 18.401 | 0.778 | sí |
| 144 | 48 | 384 | 1e-4 | 384 | 18.516 | 0.776 | sí |
| 144 | 48 | 384 | 1e-5 | 384 | 18.870 | 0.754 | no |
| 144 | 48 | completo | 1e-3 | 1104 | 18.385 | 0.788 | sí |
| 144 | 48 | completo | 1e-4 | 1104 | 18.412 | 0.749 | sí |
| 144 | 48 | completo | 1e-5 | 1104 | 18.827 | 0.744 | no |

  Nueva meteo + calendario sin pesos:

| h | m | r | ridge | r_ef | puntaje | F1 | en_tol |
|---|---|---|---|---|---|---|---|
| 24 | 24 | 256 | 1e-3 | 256 | 18.132 | 0.758 | sí |
| 24 | 24 | 256 | 1e-4 | 256 | 18.045 | 0.750 | sí |
| 24 | 24 | 256 | 1e-5 | 256 | 18.130 | 0.763 | sí |
| 24 | 24 | 384 | 1e-3 | 264 | 18.132 | 0.758 | sí |
| 24 | 24 | 384 | 1e-4 | 264 | 18.045 | 0.750 | sí |
| 24 | 24 | 384 | 1e-5 | 264 | 18.128 | 0.763 | sí |
| 24 | 24 | completo | 1e-3 | 264 | 18.132 | 0.758 | sí |
| 24 | 24 | completo | 1e-4 | 264 | 18.045 | 0.750 | sí |
| 24 | 24 | completo | 1e-5 | 264 | 18.128 | 0.763 | sí |
| 24 | 48 | 256 | 1e-3 | 256 | 18.194 | 0.749 | sí |
| 24 | 48 | 256 | 1e-4 | 256 | 18.099 | 0.744 | sí |
| 24 | 48 | 256 | 1e-5 | 256 | 18.511 | 0.749 | no |
| 24 | 48 | 384 | 1e-3 | 384 | 18.192 | 0.749 | sí |
| 24 | 48 | 384 | 1e-4 | 384 | 18.070 | 0.740 | sí |
| 24 | 48 | 384 | 1e-5 | 384 | 18.207 | 0.746 | sí |
| 24 | 48 | completo | 1e-3 | 384 | 18.192 | 0.749 | sí |
| 24 | 48 | completo | 1e-4 | 384 | 18.070 | 0.740 | sí |
| 24 | 48 | completo | 1e-5 | 384 | 18.207 | 0.746 | sí |
| 48 | 24 | 256 | 1e-3 | 256 | 18.186 | 0.763 | sí |
| 48 | 24 | 256 | 1e-4 | 256 | 18.048 | 0.760 | sí |
| 48 | 24 | 256 | 1e-5 | 256 | 18.352 | 0.763 | no |
| 48 | 24 | 384 | 1e-3 | 384 | 18.181 | 0.763 | sí |
| 48 | 24 | 384 | 1e-4 | 384 | 17.996 | 0.766 | sí |
| 48 | 24 | 384 | 1e-5 | 384 | 18.104 | 0.762 | sí |
| 48 | 24 | completo | 1e-3 | 408 | 18.181 | 0.763 | sí |
| 48 | 24 | completo | 1e-4 | 408 | 17.994 | 0.766 | sí |
| 48 | 24 | completo | 1e-5 | 408 | 18.076 | 0.760 | sí |
| 48 | 48 | 256 | 1e-3 | 256 | 18.182 | 0.766 | sí |
| 48 | 48 | 256 | 1e-4 | 256 | 18.153 | 0.760 | sí |
| 48 | 48 | 256 | 1e-5 | 256 | 18.490 | 0.759 | no |
| 48 | 48 | 384 | 1e-3 | 384 | 18.166 | 0.766 | sí |
| 48 | 48 | 384 | 1e-4 | 384 | 18.004 | 0.761 | sí |
| 48 | 48 | 384 | 1e-5 | 384 | 18.275 | 0.756 | sí |
| 48 | 48 | completo | 1e-3 | 528 | 18.164 | 0.766 | sí |
| 48 | 48 | completo | 1e-4 | 528 | 17.985 | 0.764 | sí |
| 48 | 48 | completo | 1e-5 | 528 | 18.086 | 0.755 | sí |
| 96 | 24 | 256 | 1e-3 | 256 | 18.212 | 0.756 | sí |
| 96 | 24 | 256 | 1e-4 | 256 | 18.280 | 0.748 | sí |
| 96 | 24 | 256 | 1e-5 | 256 | 18.490 | 0.756 | no |
| 96 | 24 | 384 | 1e-3 | 384 | 18.202 | 0.751 | sí |
| 96 | 24 | 384 | 1e-4 | 384 | 18.261 | 0.742 | sí |
| 96 | 24 | 384 | 1e-5 | 384 | 18.790 | 0.745 | no |
| 96 | 24 | completo | 1e-3 | 696 | 18.191 | 0.751 | sí |
| 96 | 24 | completo | 1e-4 | 696 | 18.126 | 0.742 | sí |
| 96 | 24 | completo | 1e-5 | 696 | 18.355 | 0.752 | no |
| 96 | 48 | 256 | 1e-3 | 256 | 18.229 | 0.763 | sí |
| 96 | 48 | 256 | 1e-4 | 256 | 18.344 | 0.761 | sí |
| 96 | 48 | 256 | 1e-5 | 256 | 18.587 | 0.750 | no |
| 96 | 48 | 384 | 1e-3 | 384 | 18.215 | 0.765 | sí |
| 96 | 48 | 384 | 1e-4 | 384 | 18.278 | 0.739 | sí |
| 96 | 48 | 384 | 1e-5 | 384 | 18.620 | 0.735 | no |
| 96 | 48 | completo | 1e-3 | 816 | 18.201 | 0.765 | sí |
| 96 | 48 | completo | 1e-4 | 816 | 18.163 | 0.750 | sí |
| 96 | 48 | completo | 1e-5 | 816 | 18.412 | 0.766 | no |
| 144 | 24 | 256 | 1e-3 | 256 | 18.361 | 0.770 | no |
| 144 | 24 | 256 | 1e-4 | 256 | 18.532 | 0.754 | no |
| 144 | 24 | 256 | 1e-5 | 256 | 18.799 | 0.758 | no |
| 144 | 24 | 384 | 1e-3 | 384 | 18.340 | 0.757 | sí |
| 144 | 24 | 384 | 1e-4 | 384 | 18.473 | 0.763 | no |
| 144 | 24 | 384 | 1e-5 | 384 | 18.853 | 0.765 | no |
| 144 | 24 | completo | 1e-3 | 984 | 18.320 | 0.762 | sí |
| 144 | 24 | completo | 1e-4 | 984 | 18.306 | 0.751 | sí |
| 144 | 24 | completo | 1e-5 | 984 | 18.719 | 0.756 | no |
| 144 | 48 | 256 | 1e-3 | 256 | 18.347 | 0.780 | no |
| 144 | 48 | 256 | 1e-4 | 256 | 18.544 | 0.765 | no |
| 144 | 48 | 256 | 1e-5 | 256 | 18.875 | 0.758 | no |
| 144 | 48 | 384 | 1e-3 | 384 | 18.335 | 0.784 | sí |
| 144 | 48 | 384 | 1e-4 | 384 | 18.461 | 0.784 | no |
| 144 | 48 | 384 | 1e-5 | 384 | 18.817 | 0.768 | no |
| 144 | 48 | completo | 1e-3 | 1104 | 18.313 | 0.784 | sí |
| 144 | 48 | completo | 1e-4 | 1104 | 18.342 | 0.762 | sí |
| 144 | 48 | completo | 1e-5 | 1104 | 18.773 | 0.753 | no |

  - `HALLAZGO:` las 2 elegidas caen en el borde superior del espacio (`h` = 144 y `r` = completo en ambas; `m` en el borde: 24 en meteo y 48 en meteo + calendario).
  - `HALLAZGO:` `|λ| ≤ 1` en las 37 ventanas de las 2 campañas; máximo 0.9993 (meteo, 2025-01) y 0.9981 (meteo + calendario, 2025-01).
  - `HALLAZGO:` con `h` = 144 las horas comunes de la comparación de 6 bajan de 138 405 a 126 252 filas (−8.8 %); por pares quedan 134 070 y 133 926.
  - `HALLAZGO:` la selección por F1 dentro del 2 % elige una config con `rmse_pond` de `test` +0.46 / +0.34 peor que la mejor por `rmse_pond`, a cambio de F1 de `test` +0.069 / +0.051 (0.686 contra 0.617; 0.676 contra 0.625).
  - `HALLAZGO:` frente a la homóloga de 011 (6 comunes), meteo mueve `test` −0.25 y `ref` −0.49 (`valid` +0.07); meteo + calendario mueve `valid` +0.28 y `test` +0.44, y `ref` −0.16.
- **Decisión / siguiente paso:** el cambio cierra: IAM aplicado, push con `sinca-local`, lote y campañas `COMPLETA` dentro de `max_runtime_s` (2191 y 2819 s), `configs.json` con 72 entradas y elegida por la regla, `ICAP_zona` con clasificación, meteo de test guardada y SHAP sin reimputar. Comparativo: la ampliación con `h` = 144 y `r` = completo queda en el borde y `|λ|` < 1; frente a 011 meteo mejora `test`/`ref`, y meteo + calendario mejora solo `ref`. No se exige ganar. Cierre del change.
---

## 2026-12-06 - ae-dmd: autoencoder con dinámica latente por ridge frente al DMDc

- **Hipótesis:** un autoencoder sobre el mismo estado aumentado de 011, con la dinámica lineal `A` en el espacio latente, puede competir con el `DMDc`; la forma conjunta (β = 1, `L_rec + L_pred`) mejora sobre la secuencial (β = 0) y el encoder Conv1D sobre el MLP. Comparativo, no exige ganar (D47).
- **Qué se probó:** 6 series, 36 ventanas `valid` de 2023-01 a 2025-12, `test` 2026-01-01 a 2026-11-22 y `ref` (2026-07-01 a 2026-10-04). `h` = 144, `m` = 24 (meteo) o 48 (meteo + calendario), 20 épocas, 3 semillas (ensamble), ridge de `A` en 12 configs `d` {16, 32, 64, 128} × {1e-2, 1e-3, 1e-4}, búsqueda en 12 de las 36 `valid` (2023-02 y cada 3 meses hasta 2025-10; 2023-01 se reemplazó por 2023-02 por falta de filas `valid`), elección por F1 dentro del 2 % de `rmse_pond` (D46) y reajuste de la elegida en las 37 ventanas. 6 campañas `ml.m5.2xlarge` on-demand (`max_runtime_s` 36 000): `aedmd-meteo-mlp-b1-20261206-0207` (15 773 s), `aedmd-meteo-conv-b1-20261206-0209` (26 271 s), `aedmd-cal-mlp-b1-20261206-0210` (17 671 s), `aedmd-cal-conv-b1-20261206-0212` (29 509 s), `aedmd-meteo-mlp-b0-20261206-0213` (4 762 s) y `aedmd-meteo-conv-b0-20261206-0215` (9 292 s); todas `COMPLETA`. Detalle en `data/comparacion/ae-dmd{,-forma,-meteo-mlp-b1,-meteo-conv-b1,-cal-mlp-b1,-cal-conv-b1,-meteo-mlp-b0,-meteo-conv-b0}.md`.
- **Resultado (`rmse_pond` promedio de las 6 series, horas comunes de las 10 campañas, 126 252 filas):**

| base | valid | test | ref |
|---|---|---|---|
| persistencia | 18.80 | 24.90 | 26.35 |
| LightGBM B | 19.54 | 23.58 | 23.82 |
| DMDc meteo sin pesos | 18.41 | 24.72 | 24.20 |
| DMDc meteo + calendario sin pesos | 18.30 | 24.68 | 24.14 |
| AE meteo MLP β1 | 18.95 | 27.73 | 26.34 |
| AE meteo Conv1D β1 | 19.35 | 27.68 | 23.60 |
| AE meteo + cal MLP β1 | 19.35 | 27.22 | 24.97 |
| AE meteo + cal Conv1D β1 | 20.07 | 28.12 | 23.64 |
| AE meteo MLP β0 | 19.62 | 26.19 | 25.81 |
| AE meteo Conv1D β0 | 19.04 | 26.41 | 26.28 |

  - Horas comunes: 126 252 filas (las mismas que la comparación de 6 de `dmd-ampliado`, por `h` = 144). Por pares AE contra su DMDc homólogo: 134 070 (meteo) y 133 926 (meteo + calendario); las 4 de meteo entre sí: 134 070.
  - Clasificación por día del `ICAP_zona` (comunes, 10 campañas; `tp/fn/fp/tn`, `accuracy/recall/precision/f1`; fuente `metricas.parquet`: el MLflow del baseline no trae la clasificación):

| base | tramo | tp | fn | fp | tn | accuracy | recall | precision | f1 |
|---|---|---|---|---|---|---|---|---|---|
| persistencia | valid | 68 | 28 | 32 | 374 | 0.88 | 0.71 | 0.68 | 0.69 |
| persistencia | test | 18 | 11 | 12 | 143 | 0.88 | 0.62 | 0.60 | 0.61 |
| LightGBM B | valid | 89 | 7 | 120 | 286 | 0.75 | 0.93 | 0.43 | 0.58 |
| LightGBM B | test | 27 | 2 | 24 | 131 | 0.86 | 0.93 | 0.53 | 0.68 |
| DMDc meteo sin pesos | valid | 79 | 17 | 24 | 382 | 0.92 | 0.82 | 0.77 | 0.79 |
| DMDc meteo sin pesos | test | 20 | 9 | 12 | 143 | 0.89 | 0.69 | 0.62 | 0.66 |
| DMDc meteo + cal sin pesos | valid | 80 | 16 | 26 | 380 | 0.92 | 0.83 | 0.75 | 0.79 |
| DMDc meteo + cal sin pesos | test | 20 | 9 | 13 | 142 | 0.88 | 0.69 | 0.61 | 0.65 |
| AE meteo MLP β1 | valid | 68 | 28 | 31 | 375 | 0.88 | 0.71 | 0.69 | 0.70 |
| AE meteo MLP β1 | test | 15 | 14 | 8 | 147 | 0.88 | 0.52 | 0.65 | 0.58 |
| AE meteo Conv1D β1 | valid | 69 | 27 | 31 | 375 | 0.88 | 0.72 | 0.69 | 0.70 |
| AE meteo Conv1D β1 | test | 15 | 14 | 10 | 145 | 0.87 | 0.52 | 0.60 | 0.56 |
| AE meteo + cal MLP β1 | valid | 67 | 29 | 23 | 383 | 0.90 | 0.70 | 0.74 | 0.72 |
| AE meteo + cal MLP β1 | test | 15 | 14 | 7 | 148 | 0.89 | 0.52 | 0.68 | 0.59 |
| AE meteo + cal Conv1D β1 | valid | 65 | 31 | 25 | 381 | 0.89 | 0.68 | 0.72 | 0.70 |
| AE meteo + cal Conv1D β1 | test | 14 | 15 | 6 | 149 | 0.89 | 0.48 | 0.70 | 0.57 |
| AE meteo MLP β0 | valid | 72 | 24 | 22 | 384 | 0.91 | 0.75 | 0.77 | 0.76 |
| AE meteo MLP β0 | test | 21 | 8 | 10 | 145 | 0.90 | 0.72 | 0.68 | 0.70 |
| AE meteo Conv1D β0 | valid | 69 | 27 | 27 | 379 | 0.89 | 0.72 | 0.72 | 0.72 |
| AE meteo Conv1D β0 | test | 19 | 10 | 11 | 144 | 0.89 | 0.66 | 0.63 | 0.64 |

  - El `puntaje` de la búsqueda se midió en 12 de las 36 `valid` (12 ventanas y 219–220 días de F1); el espacio latente no se compara con los modos del DMDc.
  - Configuración elegida y reconstrucción (`rmse_rec` z-score del bloque MP sobre `valid`, media de ventanas y semillas; `|λ|` máximo de la elegida):

| campaña | encoder | β | entradas | d | ridge | `rmse_rec` | max λ | `n_en_tolerancia` | días |
|---|---|---|---|---|---|---|---|---|---|
| meteo MLP β1 | MLP | 1 | meteo | 16 | 1e-3 | 0.608 | 0.992 | 2 | 220 |
| meteo Conv1D β1 | Conv1D | 1 | meteo | 16 | 1e-2 | 0.665 | 0.978 | 4 | 220 |
| cal MLP β1 | MLP | 1 | meteo + cal | 64 | 1e-3 | 0.589 | 0.989 | 1 | 219 |
| cal Conv1D β1 | Conv1D | 1 | meteo + cal | 128 | 1e-2 | 0.672 | 0.981 | 7 | 219 |
| meteo MLP β0 | MLP | 0 | meteo | 64 | 1e-3 | 0.457 | 0.998 | 4 | 220 |
| meteo Conv1D β0 | Conv1D | 0 | meteo | 128 | 1e-3 | 0.436 | 0.998 | 3 | 220 |

  - Ninguna `|λ|` > 1: el máximo de las 72 configs es 0.9995 (β = 0, Conv1D, `d` 128, ridge 1e-4).
  - Curva de pérdida del ajuste de `test` (media de 3 semillas, épocas 1 / 10 / 20):

| campaña | `rec` 1/10/20 | `pred` 1/10/20 |
|---|---|---|
| meteo MLP β1 | 0.806 / 0.356 / 0.291 | 0.843 / 0.247 / 0.159 |
| meteo Conv1D β1 | 0.799 / 0.337 / 0.279 | 0.853 / 0.284 / 0.183 |
| cal MLP β1 | 0.788 / 0.333 / 0.260 | 0.832 / 0.242 / 0.145 |
| cal Conv1D β1 | 0.834 / 0.347 / 0.261 | 0.878 / 0.288 / 0.184 |
| meteo MLP β0 | 0.719 / 0.233 / 0.181 | — (sin `L_pred`) |
| meteo Conv1D β0 | 0.794 / 0.223 / 0.166 | — (sin `L_pred`) |

  - Forma secuencial frente a conjunta por encoder (4 campañas de meteo, comunes 134 070; β1 frente a β0):

| encoder | β | valid | test | ref | F1 valid | F1 test |
|---|---|---|---|---|---|---|
| MLP | 1 | 18.91 | 27.77 | 26.11 | 0.72 | 0.58 |
| MLP | 0 | 19.55 | 25.97 | 25.65 | 0.77 | 0.72 |
| Conv1D | 1 | 19.33 | 27.66 | 23.42 | 0.74 | 0.58 |
| Conv1D | 0 | 18.95 | 26.19 | 26.12 | 0.72 | 0.68 |

  - MLP frente a Conv1D: con β = 1 el Conv1D baja `ref` (23.42 contra 26.11 en meteo; 23.44 contra 24.97 en cal) y queda casi igual en `valid`/`test`; el `rmse_rec` de la elegida es mejor en MLP (0.608 contra 0.665 y 0.589 contra 0.672). Con β = 0 el Conv1D gana `valid` (18.95 contra 19.55) y el MLP gana `test` (25.97 contra 26.19).
  - Cada AE frente a su DMDc homólogo (pares por horas comunes, 134 070 meteo y 133 926 cal — por eso difieren en centésimas del cuadro de 10; `rmse_pond` valid/test/ref y F1 de test):

| AE | valid | test | ref | F1 test | homólogo DMDc | valid | test | ref | F1 test |
|---|---|---|---|---|---|---|---|---|---|
| meteo MLP β1 | 18.91 | 27.77 | 26.11 | 0.58 | meteo | 18.39 | 24.54 | 24.06 | 0.69 |
| meteo Conv1D β1 | 19.33 | 27.66 | 23.42 | 0.58 | meteo | 18.39 | 24.54 | 24.06 | 0.69 |
| cal MLP β1 | 19.36 | 27.29 | 24.77 | 0.59 | meteo + cal | 18.31 | 24.50 | 24.00 | 0.68 |
| cal Conv1D β1 | 20.04 | 28.10 | 23.44 | 0.57 | meteo + cal | 18.31 | 24.50 | 24.00 | 0.68 |
| meteo MLP β0 | 19.55 | 25.97 | 25.65 | 0.72 | meteo | 18.39 | 24.54 | 24.06 | 0.69 |
| meteo Conv1D β0 | 18.95 | 26.19 | 26.12 | 0.68 | meteo | 18.39 | 24.54 | 24.06 | 0.69 |

  - `control_test` de la elegida frente a la mejor por `rmse_pond` de `test` (ajuste extra de `test` solo si difieren; `rmse_pond`/F1, 217 días):

| campaña | mejor por `rmse_pond` | rmse/F1 | elegida | rmse/F1 |
|---|---|---|---|---|
| meteo MLP β1 | 16 / 1e-3 | 27.77 / 0.576 | 16 / 1e-3 | 27.77 / 0.576 |
| meteo Conv1D β1 | 16 / 1e-2 | 27.66 / 0.581 | 16 / 1e-2 | 27.66 / 0.581 |
| cal MLP β1 | 64 / 1e-3 | 27.29 / 0.586 | 64 / 1e-3 | 27.29 / 0.586 |
| cal Conv1D β1 | 128 / 1e-3 | 26.61 / 0.645 | 128 / 1e-2 | 28.10 / 0.571 |
| meteo MLP β0 | 64 / 1e-4 | 25.61 / 0.712 | 64 / 1e-3 | 25.97 / 0.725 |
| meteo Conv1D β0 | 128 / 1e-3 | 26.19 / 0.676 | 128 / 1e-3 | 26.19 / 0.676 |

  - Las 12 configs de cada campaña (`puntaje` y F1 de las 12 `valid`, `rmse_rec` z-score, `lambda_max` de `A`, `en_tolerancia` dentro del 2 %):

| d | ridge | puntaje | F1 | `rmse_rec` | `lambda_max` | tolerancia |
|---|---|---|---|---|---|---|
| **meteo MLP β1** | | | | | | |
| 16 | 1e-2 | 20.50 | 0.716 | 0.633 | 0.961 | no |
| 16 | 1e-3 | 19.38 | 0.747 | 0.608 | 0.992 | sí (elegida) |
| 16 | 1e-4 | 19.47 | 0.723 | 0.597 | 0.997 | sí |
| 32 | 1e-2 | 20.18 | 0.729 | 0.635 | 0.956 | no |
| 32 | 1e-3 | 19.97 | 0.707 | 0.605 | 0.991 | no |
| 32 | 1e-4 | 20.07 | 0.805 | 0.583 | 0.996 | no |
| 64 | 1e-2 | 21.90 | 0.750 | 0.617 | 0.950 | no |
| 64 | 1e-3 | 20.13 | 0.738 | 0.580 | 0.992 | no |
| 64 | 1e-4 | 19.90 | 0.759 | 0.568 | 0.997 | no |
| 128 | 1e-2 | 21.75 | 0.657 | 0.626 | 0.929 | no |
| 128 | 1e-3 | 19.83 | 0.780 | 0.582 | 0.993 | no |
| 128 | 1e-4 | 19.98 | 0.779 | 0.559 | 0.998 | no |
| **meteo Conv1D β1** | | | | | | |
| 16 | 1e-2 | 19.50 | 0.819 | 0.665 | 0.978 | sí (elegida) |
| 16 | 1e-3 | 20.33 | 0.750 | 0.645 | 0.995 | no |
| 16 | 1e-4 | 20.12 | 0.786 | 0.639 | 0.998 | no |
| 32 | 1e-2 | 20.18 | 0.759 | 0.647 | 0.978 | no |
| 32 | 1e-3 | 20.26 | 0.741 | 0.629 | 0.995 | no |
| 32 | 1e-4 | 19.89 | 0.699 | 0.612 | 0.998 | no |
| 64 | 1e-2 | 19.85 | 0.800 | 0.654 | 0.973 | sí |
| 64 | 1e-3 | 19.85 | 0.727 | 0.634 | 0.995 | sí |
| 64 | 1e-4 | 19.55 | 0.785 | 0.601 | 0.998 | sí |
| 128 | 1e-2 | 20.54 | 0.730 | 0.653 | 0.974 | no |
| 128 | 1e-3 | 20.12 | 0.703 | 0.620 | 0.996 | no |
| 128 | 1e-4 | 20.09 | 0.805 | 0.603 | 0.998 | no |
| **cal MLP β1** | | | | | | |
| 16 | 1e-2 | 19.95 | 0.759 | 0.630 | 0.970 | no |
| 16 | 1e-3 | 19.85 | 0.747 | 0.606 | 0.989 | no |
| 16 | 1e-4 | 19.95 | 0.775 | 0.591 | 0.994 | no |
| 32 | 1e-2 | 20.79 | 0.753 | 0.614 | 0.967 | no |
| 32 | 1e-3 | 20.18 | 0.800 | 0.599 | 0.989 | no |
| 32 | 1e-4 | 20.01 | 0.720 | 0.586 | 0.995 | no |
| 64 | 1e-2 | 20.23 | 0.769 | 0.624 | 0.954 | no |
| 64 | 1e-3 | 19.44 | 0.763 | 0.589 | 0.989 | sí (elegida) |
| 64 | 1e-4 | 20.10 | 0.730 | 0.571 | 0.997 | no |
| 128 | 1e-2 | 22.39 | 0.712 | 0.629 | 0.946 | no |
| 128 | 1e-3 | 20.45 | 0.765 | 0.579 | 0.990 | no |
| 128 | 1e-4 | 20.45 | 0.779 | 0.567 | 0.998 | no |
| **cal Conv1D β1** | | | | | | |
| 16 | 1e-2 | 21.27 | 0.785 | 0.672 | 0.975 | no |
| 16 | 1e-3 | 20.87 | 0.757 | 0.642 | 0.992 | no |
| 16 | 1e-4 | 20.10 | 0.769 | 0.628 | 0.996 | sí |
| 32 | 1e-2 | 20.25 | 0.763 | 0.661 | 0.978 | no |
| 32 | 1e-3 | 20.29 | 0.737 | 0.623 | 0.994 | no |
| 32 | 1e-4 | 19.87 | 0.759 | 0.620 | 0.997 | sí |
| 64 | 1e-2 | 20.65 | 0.711 | 0.657 | 0.972 | no |
| 64 | 1e-3 | 19.94 | 0.759 | 0.625 | 0.992 | sí |
| 64 | 1e-4 | 20.09 | 0.744 | 0.607 | 0.997 | sí |
| 128 | 1e-2 | 20.08 | 0.800 | 0.672 | 0.981 | sí (elegida) |
| 128 | 1e-3 | 19.76 | 0.720 | 0.632 | 0.996 | sí |
| 128 | 1e-4 | 19.84 | 0.727 | 0.614 | 0.999 | sí |
| **meteo MLP β0** | | | | | | |
| 16 | 1e-2 | 23.06 | 0.676 | 0.554 | 0.986 | no |
| 16 | 1e-3 | 22.28 | 0.632 | 0.554 | 0.996 | no |
| 16 | 1e-4 | 22.22 | 0.632 | 0.554 | 0.997 | no |
| 32 | 1e-2 | 21.44 | 0.757 | 0.486 | 0.986 | no |
| 32 | 1e-3 | 20.50 | 0.769 | 0.486 | 0.996 | no |
| 32 | 1e-4 | 20.51 | 0.750 | 0.486 | 0.997 | no |
| 64 | 1e-2 | 20.76 | 0.815 | 0.457 | 0.988 | no |
| 64 | 1e-3 | 18.72 | 0.828 | 0.457 | 0.998 | sí (elegida) |
| 64 | 1e-4 | 18.70 | 0.814 | 0.457 | 0.999 | sí |
| 128 | 1e-2 | 21.32 | 0.831 | 0.439 | 0.989 | no |
| 128 | 1e-3 | 18.78 | 0.825 | 0.439 | 0.998 | sí |
| 128 | 1e-4 | 18.71 | 0.795 | 0.439 | 0.999 | sí |
| **meteo Conv1D β0** | | | | | | |
| 16 | 1e-2 | 21.54 | 0.778 | 0.559 | 0.986 | no |
| 16 | 1e-3 | 20.40 | 0.810 | 0.559 | 0.997 | no |
| 16 | 1e-4 | 20.31 | 0.810 | 0.559 | 0.998 | no |
| 32 | 1e-2 | 21.68 | 0.750 | 0.494 | 0.987 | no |
| 32 | 1e-3 | 20.22 | 0.791 | 0.494 | 0.997 | no |
| 32 | 1e-4 | 20.14 | 0.764 | 0.494 | 0.998 | no |
| 64 | 1e-2 | 21.83 | 0.732 | 0.451 | 0.989 | no |
| 64 | 1e-3 | 18.60 | 0.759 | 0.451 | 0.998 | no |
| 64 | 1e-4 | 18.48 | 0.773 | 0.451 | 0.999 | sí |
| 128 | 1e-2 | 21.36 | 0.825 | 0.436 | 0.989 | no |
| 128 | 1e-3 | 18.19 | 0.791 | 0.436 | 0.998 | sí (elegida) |
| 128 | 1e-4 | 18.23 | 0.773 | 0.436 | 1.000 | sí |

  - Tiempos reales frente a la cota de la prueba corta y `max_runtime_s`:

| campaña | `tiempo_s` | `facturable_s` | cota 20 ép. | `max_runtime_s` |
|---|---|---|---|---|
| meteo MLP β1 | 15 773 | 15 773 | 5.9 h | 36 000 |
| meteo Conv1D β1 | 26 271 | 26 271 | 7.7 h | 36 000 |
| cal MLP β1 | 17 671 | 17 671 | 5.9 h | 36 000 |
| cal Conv1D β1 | 29 509 | 29 509 | 7.7 h | 36 000 |
| meteo MLP β0 | 4 762 | 4 762 | 1.7 h | 36 000 |
| meteo Conv1D β0 | 9 292 | 9 292 | 2.6 h | 36 000 |
| suma | 103 278 (28.7 h) | 103 278 | 31.4 h | — |

  - `HALLAZGO:` β = 1 mejora `valid` frente a β = 0 en MLP (18.91 contra 19.55) y empeora en Conv1D (19.33 contra 18.95), pero en `test` sube en los dos (27.77 contra 25.97; 27.66 contra 26.19).
  - `HALLAZGO:` `rmse_rec` de la elegida: β = 0 0.436–0.457 y β = 1 0.589–0.672 (z-score del bloque MP en `valid`).
  - `HALLAZGO:` ninguna config supera `|λ|` = 1; máximo 0.9995 (β = 0, Conv1D, `d` 128, ridge 1e-4) y las 6 elegidas van de 0.978 a 0.998.
  - `HALLAZGO:` las 6 quedan peor que su DMDc homólogo en `valid` (+0.52 a +1.73) y `test` (+1.43 a +3.60); en `ref` dos quedan mejor: meteo Conv1D β1 (23.42 contra 24.06) y cal Conv1D β1 (23.44 contra 24.00).
  - `HALLAZGO:` la regla de F1 elige `d` = 16 (borde inferior del espacio) en las 2 campañas β1 de meteo; con β = 0 elige 64 y 128. En `cal Conv1D β1` la elegida queda 1.49 peor en `test` y 0.074 peor en F1 que la mejor por `rmse_pond` (28.10/0.571 contra 26.61/0.645).
  - `HALLAZGO:` cada métrica premia a otro modelo en `test`: `rmse_pond` LightGBM 23.58, `rmse` DMDc 14.94 y F1 MLP β0 0.72 (DMDc 0.69). Los β1 son los peores en las tres (27.7 / 17.3–17.9 / 0.58).
  - `HALLAZGO:` GEC (abr–sep) frente a fuera de GEC, `rmse_pond`: en GEC gana el DMDc en `valid` (29.10) y LightGBM en `test` (27.22); AE 1–3.5 peor. Fuera de GEC el DMDc es el peor (`valid` 7.06, `test` 6.57); los AE 5.49–6.14 y la persistencia 5.57–5.77. El `rmse_pond` total lo decide GEC.
  - `HALLAZGO:` F1 en GEC: `valid` DMDc 0.80, MLP β0 0.77; `test` MLP β0 0.72 (25 tp / 10 fp), DMDc 0.69 (24/12). Los β1 no detectan 16–17 de 34 episodios de `test`.
  - `HALLAZGO:` picos: todos subestiman (sesgo en picos `valid`: persistencia −30, DMDc −47, AE −49 a −51, LightGBM −55). En `test` los β1 subestiman menos (−35/−38 frente a −44/−46 de β0).
  - `HALLAZGO:` por serie, la pérdida del AE se concentra en `pm25-plc2` y `pm25-enc` (`test` 33–40 frente a 30–31 del DMDc y 25–26 de LightGBM); en `pm25-nie` los β1 ganan (27–29 frente a 29.6; `ref` 20.5 frente a 32.2).
  - `HALLAZGO:` reconstrucción (`test`, R² medio de 6 series): Conv β0 0.79 en GEC y 0.56 fuera; los β1 0.53–0.60 y 0.31–0.39. Predecir mejor fuera de GEC no viene de reconstruir mejor.
  - `HALLAZGO:` los errores de β0 correlacionan 0.93 con los del DMDc; β1 0.79–0.82. El ensamble DMDc + MLP β1 mejora `valid` (17.92) pero no `test` (25.04 frente a 24.72).
  - `HALLAZGO:` límites: curva sin converger a 20 épocas; elegidas en el borde de `d` (16 y 128); en las 12 ventanas de búsqueda el DMDc también gana (17.89 frente a 18.26–19.59).
- **Decisión / siguiente paso:** el cambio cierra como comparativo: ninguna forma ni encoder alcanza al DMDc en `valid`/`test`; el AE queda como línea probada y el DMDc sigue siendo la referencia. La forma conjunta no mejora en `test` y la secuencial (β = 0) da el mejor `test` de los 6. Todo lo del criterio de cierre verificado (IAM aplicado, push con `sinca-local`, lote de 6 `COMPLETA` dentro de `max_runtime_s`, `configs.json` de 12 con `control_test`, `reconstruccion.parquet`, `entrenamiento.json`, `icap_zona` con clasificación, las 6 en Modelos y fuera de DMD, 011 y `dmd-ampliado` iguales, `make test` y `make test-real` en verde).

---

## 2026-12-07 - ae-dmd-gec: early stopping, búsqueda GEC y β = 0,5 en el AE

- **Hipótesis:** las 20 épocas fijas y la búsqueda repartida en todo el año limitaban al AE de `ae-dmd`; entrenar con early stopping sobre el mes de `valid`, buscar 9 configs solo en las ventanas GEC (abr–sep) y usar β = 0,5 mejora al AE y lo acerca al DMDc. Comparativo, no exige ganar (D49–D50).
- **Qué se probó:** 6 series, 36 ventanas `valid` de 2023-01 a 2025-12, `test` 2026-01-01 a 2026-11-22 y `ref` (2026-07-01 a 2026-10-04). `h` = 144, `m` = 24, `entradas` `["meteo"]`, 3 semillas (ensamble); early stopping por ventana y semilla sobre el `rmse_pond` de `valid` (época 1 mejora, 0,5 %, lr a la mitad a las 3 sin mejorar, parada a las 5, mínimo 15 y máximo 60); espacio de 9 configs `d` {64, 128, 256} × ridge {1e-3, 1e-4, 1e-5} en 18 ventanas GEC (abr–sep de 2023–2025); selección por F1 del `ICAP_zona` entre las configs a ≤ 5 % del mejor `rmse_pond`; reajuste en las 35 `valid` con filas; `test` y 2023-01 en modo fijo con `E` = mediana de las 105 mejores épocas y una sola bajada de lr desde `E_lr + 1`. 4 campañas `ml.m5.2xlarge` on-demand: `aedmdg-conv-b05-20261207-0237` (13 459 s, `max_runtime_s` 45 600), `aedmdg-mlp-b05-20261207-0239` (8 795 s, 39 600), `aedmdg-conv-b0-20261207-0240` (7 259 s, 26 400) y `aedmdg-mlp-b0-20261207-0242` (3 649 s, 15 000); todas `COMPLETA`. Detalle en `data/comparacion/ae-dmd-gec{,-gec,-solas,-solas-gec}.md`.
- **Regla de lectura:** contra campañas anteriores se concluye con `test` (`ref` como apoyo); el `rmse_pond` de `valid` solo se compara entre las 4 nuevas, porque la parada vio ese mes (el de las anteriores no). El `puntaje` de la búsqueda es optimista por la misma razón; el espacio latente no se compara con los modos del DMDc y el MLflow del baseline no trae la clasificación (fuente: `metricas.parquet`).
- **Resultado (`rmse_pond` de las 6 series en horas comunes):** 126 396 filas para las 11 campañas y 134 070 para las 4 nuevas.

| base | valid | test | ref |
|---|---|---|---|
| AE GEC Conv1D β0,5 | 15.64 | 26.93 | 23.47 |
| AE GEC MLP β0,5 | 15.81 | 26.42 | 25.64 |
| AE GEC Conv1D β0 | 17.40 | 26.45 | 25.64 |
| AE GEC MLP β0 | 17.92 | 27.94 | 28.49 |
| persistencia | — | 24.90 | 26.35 |
| LightGBM B | — | 23.58 | 23.82 |
| DMDc meteo sin pesos | — | 24.72 | 24.20 |
| AE meteo MLP β1 (`ae-dmd`) | — | 27.73 | 26.34 |
| AE meteo Conv1D β1 (`ae-dmd`) | — | 27.68 | 23.60 |
| AE meteo MLP β0 (`ae-dmd`) | — | 26.19 | 25.81 |
| AE meteo Conv1D β0 (`ae-dmd`) | — | 26.41 | 26.28 |

  - `valid` de las 4 nuevas: 15.64–17.92; β = 0,5 queda mejor que β = 0 en los dos encoders (15.64 contra 17.40 en Conv1D; 15.81 contra 17.92 en MLP). En `test` se invierte en Conv1D (26.45 de β0 contra 26.93 de β0,5) y se mantiene en MLP (26.42 contra 27.94).
  - Clasificación por día del `ICAP_zona` en `test` (comunes, `tp/fn/fp/tn`):

| base | tp | fn | fp | tn | accuracy | recall | precision | f1 |
|---|---|---|---|---|---|---|---|---|
| AE GEC Conv1D β0,5 | 15 | 14 | 9 | 146 | 0.88 | 0.52 | 0.62 | 0.57 |
| AE GEC MLP β0,5 | 16 | 13 | 9 | 146 | 0.88 | 0.55 | 0.64 | 0.59 |
| AE GEC Conv1D β0 | 19 | 10 | 13 | 142 | 0.88 | 0.66 | 0.59 | 0.62 |
| AE GEC MLP β0 | 17 | 12 | 7 | 148 | 0.90 | 0.59 | 0.71 | 0.64 |
| persistencia | 18 | 11 | 12 | 143 | 0.88 | 0.62 | 0.60 | 0.61 |
| LightGBM B | 27 | 2 | 24 | 131 | 0.86 | 0.93 | 0.53 | 0.68 |
| DMDc meteo sin pesos | 20 | 9 | 12 | 143 | 0.89 | 0.69 | 0.62 | 0.66 |
| AE meteo MLP β0 (`ae-dmd`) | 21 | 8 | 10 | 145 | 0.90 | 0.72 | 0.68 | 0.70 |
| AE meteo Conv1D β0 (`ae-dmd`) | 19 | 10 | 11 | 144 | 0.89 | 0.66 | 0.63 | 0.64 |
| AE meteo MLP β1 (`ae-dmd`) | 15 | 14 | 8 | 147 | 0.88 | 0.52 | 0.65 | 0.58 |
| AE meteo Conv1D β1 (`ae-dmd`) | 18 | 16 | 10 | 173 | 0.88 | 0.53 | 0.64 | 0.58 |

  - GEC (1 abr–15 sep por hora local del `timestamp`), comunes:

| base | rmse_pond valid | rmse_pond test | rmse_pond ref | rmse valid | rmse test | rmse ref | F1 valid | F1 test | F1 ref |
|---|---|---|---|---|---|---|---|---|---|
| AE GEC Conv1D β0,5 | 36.36 | 31.42 | 24.86 | 24.99 | 23.15 | 19.18 | 0.76 | 0.57 | 0.63 |
| AE GEC MLP β0,5 | 37.43 | 30.80 | 27.16 | 24.79 | 22.92 | 20.34 | 0.76 | 0.59 | 0.60 |
| AE GEC Conv1D β0 | 42.19 | 30.91 | 27.16 | 25.02 | 21.27 | 20.79 | 0.76 | 0.62 | 0.58 |
| AE GEC MLP β0 | 44.25 | 32.58 | 30.11 | 25.04 | 21.33 | 21.41 | 0.79 | 0.64 | 0.73 |
| persistencia | 42.65 | 29.38 | 28.06 | 29.52 | 24.57 | 23.94 | 0.70 | 0.61 | 0.67 |
| LightGBM B | 49.82 | 27.84 | 25.22 | 32.52 | 24.03 | 21.67 | 0.60 | 0.68 | 0.69 |
| DMDc meteo sin pesos | 44.79 | 28.81 | 25.56 | 23.93 | 19.90 | 19.42 | 0.80 | 0.66 | 0.70 |
| AE meteo MLP β0 (`ae-dmd`) | 49.07 | 30.55 | 27.31 | 25.75 | 21.03 | 20.56 | 0.77 | 0.70 | 0.70 |
| AE meteo Conv1D β0 (`ae-dmd`) | 47.15 | 30.81 | 27.77 | 25.59 | 20.64 | 20.40 | 0.72 | 0.64 | 0.70 |
| AE meteo MLP β1 (`ae-dmd`) | 48.36 | 32.29 | 27.86 | 26.42 | 23.60 | 20.47 | 0.70 | 0.58 | 0.63 |
| AE meteo Conv1D β1 (`ae-dmd`) | 48.02 | 32.44 | 24.94 | 27.37 | 24.49 | 19.05 | 0.71 | 0.56 | 0.60 |

  - Fuera de GEC, comunes; `F1` de `test` y `ref` queda nulo en todas (0 episodios reales y predichos):

| base | rmse_pond valid | rmse_pond test | rmse_pond ref | rmse valid | rmse test | rmse ref | F1 valid |
|---|---|---|---|---|---|---|---|
| AE GEC Conv1D β0,5 | 7.60 | 5.54 | 6.66 | 6.23 | 5.54 | 6.66 | 0.80 |
| AE GEC MLP β0,5 | 7.66 | 5.51 | 6.67 | 6.13 | 5.51 | 6.67 | 0.80 |
| AE GEC Conv1D β0 | 11.17 | 5.93 | 6.96 | 7.06 | 5.93 | 6.96 | 0.57 |
| AE GEC MLP β0 | 11.33 | 5.94 | 6.75 | 7.14 | 5.94 | 6.75 | 0.67 |
| persistencia | 11.20 | 6.07 | 7.46 | 7.56 | 6.07 | 7.46 | 0.67 |
| LightGBM B | 10.34 | 6.00 | 6.90 | 7.62 | 6.00 | 6.90 | 0.00 |
| DMDc meteo sin pesos | 10.83 | 6.68 | 7.81 | 8.12 | 6.68 | 7.81 | 0.75 |
| AE meteo MLP β0 (`ae-dmd`) | 11.81 | 6.06 | 6.99 | 7.58 | 6.06 | 6.99 | 0.57 |
| AE meteo Conv1D β0 (`ae-dmd`) | 11.48 | 5.90 | 7.05 | 7.36 | 5.90 | 7.05 | 0.75 |
| AE meteo MLP β1 (`ae-dmd`) | 7.52 | 5.73 | 7.03 | 6.61 | 5.73 | 7.03 | 0.80 |
| AE meteo Conv1D β1 (`ae-dmd`) | 9.31 | 5.84 | 7.38 | 7.01 | 5.84 | 7.38 | 0.67 |

  - Elegida, reconstrucción y épocas:

| campaña | elegida (d / ridge) | `rmse_rec` | `lambda_max` | E | E_lr | mejores épocas mín / mediana / máx |
|---|---|---|---|---|---|---|
| Conv1D β0,5 | 128 / 1e-4 | 0.865 | 0.9993 | 7 | 6 | 1 / 7 / 25 |
| MLP β0,5 | 256 / 1e-4 | 0.833 | 0.9992 | 9 | 6 | 1 / 9 / 24 |
| Conv1D β0 | 128 / 1e-4 | 0.758 | 0.9996 | 8 | 6 | 1 / 8 / 22 |
| MLP β0 | 64 / 1e-3 | 0.784 | 0.9977 | 5 | 5 | 1 / 5 / 22 |

  - En MLP β0 `E_lr` = `E` = 5: el test no baja el lr. En las otras 3 baja una vez desde la época 7 (`E_lr` = 6).
  - `control_test` de la elegida frente a la mejor por `rmse_pond` (`todas`, 217 días):

| campaña | mejor por `rmse_pond` (d / ridge) | rmse / F1 | elegida (d / ridge) | rmse / F1 |
|---|---|---|---|---|
| Conv1D β0,5 | 64 / 1e-5 | 21.79 / 0.68 | 128 / 1e-4 | 26.87 / 0.57 |
| MLP β0,5 | 256 / 1e-5 | 26.39 / 0.62 | 256 / 1e-4 | 26.43 / 0.61 |
| Conv1D β0 | 256 / 1e-5 | 26.90 / 0.62 | 128 / 1e-4 | 26.24 / 0.64 |
| MLP β0 | 256 / 1e-5 | 26.50 / 0.62 | 64 / 1e-3 | 27.65 / 0.68 |

  - Las 9 configs de cada campaña (`puntaje` y F1 de las 18 `valid` GEC, `rmse_rec` z-score, `lambda_max`, `en_tolerancia` y mediana de las mejores épocas):

| d | ridge | puntaje | F1 | `rmse_rec` | `lambda_max` | tol. | ep. med. |
|---|---|---|---|---|---|---|---|
| **Conv1D β0,5** | | | | | | | |
| 64 | 1e-3 | 25.73 | 0.75 | 0.859 | 0.9969 | sí | 3 |
| 64 | 1e-4 | 25.39 | 0.75 | 0.859 | 0.9989 | sí | 3 |
| 64 | 1e-5 | 25.34 | 0.76 | 0.859 | 0.9994 | sí | 3 |
| 128 | 1e-3 | 25.78 | 0.76 | 0.865 | 0.9973 | sí | 3 |
| 128 | 1e-4 | 25.44 | 0.77 | 0.865 | 0.9993 | sí (elegida) | 3 |
| 128 | 1e-5 | 25.35 | 0.77 | 0.865 | 0.9997 | sí | 3 |
| 256 | 1e-3 | 26.39 | 0.77 | 0.863 | 0.9978 | sí | 3 |
| 256 | 1e-4 | 26.03 | 0.77 | 0.863 | 0.9995 | sí | 3 |
| 256 | 1e-5 | 25.92 | 0.76 | 0.863 | 0.9998 | sí | 3 |
| **MLP β0,5** | | | | | | | |
| 64 | 1e-3 | 25.94 | 0.79 | 0.843 | 0.9965 | sí | 3 |
| 64 | 1e-4 | 25.75 | 0.78 | 0.843 | 0.9987 | sí | 3 |
| 64 | 1e-5 | 25.79 | 0.78 | 0.843 | 0.9992 | sí | 3 |
| 128 | 1e-3 | 26.13 | 0.75 | 0.847 | 0.9970 | sí | 3 |
| 128 | 1e-4 | 25.90 | 0.75 | 0.847 | 0.9991 | sí | 3 |
| 128 | 1e-5 | 25.89 | 0.74 | 0.847 | 0.9995 | sí | 3 |
| 256 | 1e-3 | 26.13 | 0.79 | 0.833 | 0.9973 | sí | 4 |
| 256 | 1e-4 | 25.73 | 0.79 | 0.833 | 0.9992 | sí (elegida) | 4 |
| 256 | 1e-5 | 25.66 | 0.78 | 0.833 | 0.9996 | sí | 4 |
| **Conv1D β0** | | | | | | | |
| 64 | 1e-3 | 29.42 | 0.75 | 0.783 | 0.9976 | sí | 4 |
| 64 | 1e-4 | 28.95 | 0.74 | 0.783 | 0.9993 | sí | 4 |
| 64 | 1e-5 | 28.82 | 0.74 | 0.783 | 0.9997 | sí | 4 |
| 128 | 1e-3 | 29.17 | 0.76 | 0.758 | 0.9981 | sí | 6 |
| 128 | 1e-4 | 28.62 | 0.77 | 0.758 | 0.9996 | sí (elegida) | 6 |
| 128 | 1e-5 | 28.37 | 0.76 | 0.758 | 0.9998 | sí | 6 |
| 256 | 1e-3 | 29.34 | 0.75 | 0.764 | 0.9981 | sí | 5 |
| 256 | 1e-4 | 28.61 | 0.75 | 0.764 | 0.9996 | sí | 5 |
| 256 | 1e-5 | 28.27 | 0.75 | 0.764 | 0.9998 | sí | 5 |
| **MLP β0** | | | | | | | |
| 64 | 1e-3 | 29.42 | 0.79 | 0.784 | 0.9977 | sí (elegida) | 5 |
| 64 | 1e-4 | 28.95 | 0.78 | 0.784 | 0.9992 | sí | 5 |
| 64 | 1e-5 | 28.84 | 0.78 | 0.784 | 0.9995 | sí | 5 |
| 128 | 1e-3 | 29.31 | 0.78 | 0.757 | 0.9980 | sí | 6 |
| 128 | 1e-4 | 28.64 | 0.78 | 0.757 | 0.9994 | sí | 6 |
| 128 | 1e-5 | 28.34 | 0.77 | 0.757 | 0.9996 | sí | 6 |
| 256 | 1e-3 | 29.03 | 0.78 | 0.773 | 0.9981 | sí | 6 |
| 256 | 1e-4 | 28.42 | 0.77 | 0.773 | 0.9994 | sí | 6 |
| 256 | 1e-5 | 28.09 | 0.76 | 0.773 | 0.9997 | sí | 6 |

  - Chequeo de la red compartida (β = 0,5, d = 128, 1 semilla; diferencia relativa del `rmse_pond` de `valid` frente a una red por ridge):

| encoder | ventana | 1e-3 | 1e-4 | 1e-5 |
|---|---|---|---|---|
| MLP | 2023-04 | 1.38 % | 0.00 % | 0.49 % |
| MLP | 2025-07 | 6.27 % | 0.00 % | 23.80 % |
| Conv1D | 2023-04 | 1.35 % | 0.00 % | 3.24 % |
| Conv1D | 2025-07 | 25.19 % | 0.00 % | 7.58 % |

    5 de 12 ridges pasan de 2 % (máximo 25.19 %); el ridge 1e-4 que usa la pérdida coincide siempre (0.00 %). Lo aceptó el operador: la compartida sale igual o mejor en 4 de los 5 casos y solo Conv1D 2023-04 1e-5 queda 3.24 % peor.
  - Tiempos reales frente a la cota de la prueba corta y `max_runtime_s`:

| campaña | `tiempo_s` / `facturable_s` | cota medida | `max_runtime_s` |
|---|---|---|---|
| Conv1D β0,5 | 13 459 (3.74 h) | 4.17 h | 45 600 |
| MLP β0,5 | 8 795 (2.44 h) | 3.66 h | 39 600 |
| Conv1D β0 | 7 259 (2.02 h) | 2.39 h | 26 400 |
| MLP β0 | 3 649 (1.01 h) | 1.37 h | 15 000 |
| suma | 33 162 (9.21 h) | 11.6 h | — |

  - Cifras de `curvas.json` por campaña: 162 entradas de búsqueda (3 `d` × 18 ventanas × 3 semillas), 111 de reajuste (37 ventanas × 3; 54 marcadas `busqueda`, 51 `reajuste`, 6 `fijo` para 2023-01 y `test`) y las 2 de `test`.
  - `HALLAZGO:` el `test` total lo decide GEC: fuera de GEC las 4 nuevas quedan en 5.51–5.94 en `test` y las referencias en 6.00–6.68 (LightGBM 6.00, DMDc 6.68, persistencia 6.07); en GEC las nuevas quedan en 30.80–32.58 frente a 27.84 de LightGBM, 28.81 del DMDc y 29.38 de la persistencia.
  - `HALLAZGO:` la parada corta muy temprano: `E` 5–9, medianas de las mejores épocas 5–9 y máximos 22–25, con `E_lr` 5–6; el mínimo de 15 épocas se alcanzó siempre y la mediana del mejor peso quedó muy por debajo.
  - `HALLAZGO:` en las 4 campañas las 9 configs entraron en la tolerancia del 5 %; la mejor por `puntaje` es `d` 64 / ridge 1e-5 en Conv1D β0,5 y `d` 256 / ridge 1e-5 en las otras 3; la regla de F1 eligió 128/1e-4 (Conv1D β0,5), 256/1e-4 (MLP β0,5), 128/1e-4 (Conv1D β0) y 64/1e-3 (MLP β0).
  - `HALLAZGO:` `rmse_rec` es menor con β = 0 (0.758 Conv1D, 0.784 MLP) que con β = 0,5 (0.865 Conv1D, 0.833 MLP); `lambda_max` va de 0.9977 a 0.9996, ninguna config supera 1.
  - `HALLAZGO:` fuera de GEC `test` y `ref` no tienen episodios reales ni predichos, así que el F1 queda nulo en las 11 campañas; solo el `valid` fuera de GEC tiene F1 (0.00–0.80).
  - `HALLAZGO:` en `test` de las 4 nuevas, MLP β0 da el mejor F1 (0.64) y Conv1D β0,5 el peor (0.57); las referencias quedan en 0.68 (LightGBM), 0.66 (DMDc) y 0.70 (AE meteo MLP β0 de `ae-dmd`).
  - `HALLAZGO:` las 4 nuevas siguen por encima del DMDc y LightGBM en `test` (26.42–27.94 contra 24.72 y 23.58); en `valid` entre ellas, β = 0,5 es 1.76–2.11 mejor que β = 0.

**HALLAZGO**

  - En las curvas de la elegida (18 ventanas GEC × 3 semillas), el `rmse_pond` de `valid` varía 4.8–6.3 % entre épocas consecutivas (mediana), sin tendencia. La mejor época queda 4.7–12.1 % bajo la mediana de su curva. De la época 1 a la última, `valid` mejora 4.6–5.4 % con β0 y empeora 2.1–4.8 % con β0,5. La reconstrucción del `train` baja de 0.65–0.69 a 0.16–0.23. La mejora en `valid` frente a `ae-dmd` (19.0–19.6 → 15.6–17.9) no se ve en `test` (26.4–27.9 frente a 26.2–26.4).
  - Con β0 la red se entrena solo para reconstruir y A sale después por ridge; con β0,5, A entra a la pérdida fija por época y sin gradiente. Entrenar baja la reconstrucción pero no el error de pronóstico.
  - Fuera de GEC en `test`, las β0,5 son las mejores de las 11 campañas (5.51–5.54 frente a 6.00 de LightGBM y 6.68 del DMDc). En peaks de `test`, sesgo de −31.5/−35.5 frente a −41.6 del DMDc; peor mes: junio, 36.7–39.8 frente a 30.5 del DMDc.
  - Con la tolerancia del 5 % entraron las 9 configs en las 4 campañas (los `puntaje` difieren < 4 %): la selección quedó solo por F1 (0.74–0.79).
  - `control_test` de Conv1D β0,5: la mejor por `puntaje` (d 64, ridge 1e-5) da 21.79 en `test`, frente a 26.87 de la elegida (un solo ajuste, visto solo en `test`).
  - Errores frente al DMDc: correlación 0.80–0.85 con β0,5 y 0.92 con β0. Ensamble DMDc + MLP β0,5 en `test`: 24.36 (DMDc 24.72, LightGBM 23.58).
- **Decisión / siguiente paso:** el change cierra como comparativo: early stopping y búsqueda GEC no alcanzan al DMDc en `test` (mejor nueva MLP β0,5, 26.42 contra 24.72 del DMDc y 23.58 de LightGBM); en `ref` la mejor nueva (Conv1D β0,5, 23.47) queda entre LightGBM (23.82) y DMDc (24.20), y fuera de GEC las 4 superan a las referencias en `test`. Criterio de cierre verificado: lote de 4 `COMPLETA` dentro de `max_runtime_s`; `configs.json` de 9 con `control_test` y elegida por la regla del 5 %; `curvas.json` con 18 ventanas GEC y 35 de reajuste; `params.json` con `E`, `E_lr` y 105 mejores épocas; `reconstruccion.parquet` e `icap_zona` con clasificación; las 4 en Modelos y fuera de DMD, las anteriores iguales; `make test` y `make test-real` en verde.

---

## 2026-12-07 — log-target: `log1p` y corrección de sesgo en el DMDc y el AE

- **Hipótesis:** modelar `log1p` de las 6 series de MP y volver con `expm1` y promedio por paso, con corrección `σ²/2` opcional (`σ²` de los residuos del `train`), reduce el sesgo y los picos del DMDc de `dmd-ampliado` y del AE β0 de `ae-dmd`. Comparativo: no exige ganar (D51–D52).
- **Qué se probó:** las 3 campañas con `transformacion = "log1p"` (`dmda-meteo-log-20261207-1643`, `aedmd-meteo-mlp-b0-log-20261207-1641`, `aedmd-meteo-conv-b0-log-20261207-1639`; imagen `24cdc679134e`, lote `lote-20261207-1639`, `ml.m5.2xlarge` on-demand, concurrencia 2) frente a sus homólogas sin transformación (`dmda-meteo-sin-pesos-20261205-1958`, `aedmd-meteo-mlp-b0-20261206-0213`, `aedmd-meteo-conv-b0-20261206-0215`). En cada campaña la salida principal es la **sin corrección**; `<campaña>@bc` es la **con corrección**. 6 series, 36 ventanas `valid` de 2023-01 a 2025-12, `test` 2026-01-01 a 2026-11-22 y `ref` 2026-07-01 a 2026-10-04. Horas comunes: 134 070 por pareja y 126 396 en la global. Detalle en `data/comparacion/log-target{,-dmdc,-mlp,-conv}{,-gec}.md`.
- **Regla de lectura:** comparativo; se concluye con `test` (`ref` de apoyo) y `valid` se reporta. `σ²` es dentro de muestra (subestima el error fuera de muestra); la selección de configs usa la salida sin corrección; `rmse_rec` está en z-log y los modos en espacio log (no comparables con los del homólogo). El MLflow del baseline no trae la clasificación: fuente `metricas.parquet`.

### Por pareja (horas comunes; `v`/`t`/`r` = valid/test/ref; picos con n = series con valor)

**DMDc `dmda-meteo`**

| base | rmse_pond v | rmse_pond t | rmse_pond r | rmse v | rmse t | rmse r | sesgo v | sesgo t | sesgo r | rmse_picos v (6) | rmse_picos t (5) | rmse_picos r (3) | sesgo_picos v | sesgo_picos t | sesgo_picos r |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| homóloga | 18.39 | 24.54 | 24.06 | 14.48 | 14.84 | 17.18 | 0.93 | 0.21 | 0.76 | 51.42 | 46.57 | 28.01 | -46.22 | -41.57 | -21.25 |
| log | 19.62 | 31.95 | 31.09 | 14.07 | 16.46 | 19.18 | -5.35 | -5.95 | -7.68 | 63.65 | 64.52 | 39.36 | -60.11 | -60.83 | -34.42 |
| `@bc` | 17.79 | 26.43 | 25.15 | 13.52 | 14.70 | 17.11 | -0.51 | -1.22 | -1.98 | 53.65 | 55.31 | 31.10 | -48.11 | -49.50 | -22.73 |

**AE MLP β0 `aedmd-meteo-mlp`**

| base | rmse_pond v | rmse_pond t | rmse_pond r | rmse v | rmse t | rmse r | sesgo v | sesgo t | sesgo r | rmse_picos v (6) | rmse_picos t (5) | rmse_picos r (3) | sesgo_picos v | sesgo_picos t | sesgo_picos r |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| homóloga | 19.55 | 25.97 | 25.65 | 14.86 | 15.45 | 18.01 | -0.40 | 0.09 | 0.07 | 55.89 | 49.93 | 30.89 | -50.96 | -43.75 | -23.93 |
| log | 21.44 | 33.37 | 34.81 | 15.35 | 17.17 | 20.79 | -6.66 | -6.12 | -7.85 | 66.20 | 64.06 | 43.91 | -62.45 | -60.36 | -39.16 |
| `@bc` | 19.30 | 27.40 | 28.62 | 14.49 | 15.51 | 18.88 | -1.50 | -0.84 | -1.48 | 55.33 | 53.44 | 34.86 | -49.41 | -47.41 | -27.34 |

**AE Conv1D β0 `aedmd-meteo-conv`**

| base | rmse_pond v | rmse_pond t | rmse_pond r | rmse v | rmse t | rmse r | sesgo v | sesgo t | sesgo r | rmse_picos v (6) | rmse_picos t (5) | rmse_picos r (3) | sesgo_picos v | sesgo_picos t | sesgo_picos r |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| homóloga | 18.95 | 26.19 | 26.12 | 14.69 | 15.17 | 17.89 | 0.19 | -0.22 | -0.30 | 53.80 | 51.36 | 31.01 | -48.55 | -46.34 | -25.11 |
| log | 21.62 | 36.19 | 37.99 | 15.46 | 18.19 | 22.04 | -6.96 | -7.15 | -9.31 | 68.14 | 68.81 | 48.10 | -64.67 | -65.40 | -44.02 |
| `@bc` | 19.41 | 30.31 | 31.75 | 14.52 | 16.03 | 19.55 | -1.78 | -2.09 | -3.26 | 57.37 | 58.71 | 39.12 | -51.88 | -53.61 | -33.49 |

### GEC y fuera de GEC (comunes; GEC = 1 abr–15 sep por hora local)

**DMDc**

| base | zona | rmse_pond v | rmse_pond t | rmse_pond r | rmse v | rmse t | rmse r | sesgo v | sesgo t | sesgo r | rmse_picos v | rmse_picos t | rmse_picos r | sesgo_picos v | sesgo_picos t | sesgo_picos r | F1 v | F1 t | F1 r |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| homóloga | GEC | 44.33 | 28.63 | 25.45 | 23.74 | 19.78 | 19.27 | -0.18 | -1.14 | -0.32 | 54.78 | 46.57 | 28.01 | -46.87 | -41.57 | -21.25 | 0.80 | 0.69 | 0.70 |
| log | GEC | 51.54 | 37.38 | 33.00 | 25.24 | 22.56 | 21.92 | -9.88 | -10.68 | -10.11 | 66.78 | 64.52 | 39.36 | -61.13 | -60.83 | -34.42 | 0.71 | 0.46 | 0.59 |
| `@bc` | GEC | 43.93 | 31.02 | 26.68 | 23.13 | 19.92 | 19.35 | -2.95 | -3.78 | -3.62 | 56.76 | 55.31 | 31.10 | -48.29 | -49.50 | -22.73 | 0.74 | 0.70 | 0.67 |
| homóloga | fuera | 10.79 | 6.76 | 8.26 | 8.14 | 6.76 | 8.26 | 2.42 | 1.58 | 3.99 | 31.28 | — | — | -17.52 | — | — | 0.60 | — | — |
| log | fuera | 10.41 | 5.29 | 5.73 | 6.47 | 5.29 | 5.73 | -0.87 | -1.14 | -0.47 | 41.64 | — | — | -33.67 | — | — | 0.67 | — | — |
| `@bc` | fuera | 10.28 | 5.66 | 7.04 | 7.05 | 5.66 | 7.04 | 2.06 | 1.38 | 2.92 | 34.63 | — | — | -23.75 | — | — | 0.86 | — | — |

**AE MLP β0**

| base | zona | rmse_pond v | rmse_pond t | rmse_pond r | rmse v | rmse t | rmse r | sesgo v | sesgo t | sesgo r | rmse_picos v | rmse_picos t | rmse_picos r | sesgo_picos v | sesgo_picos t | sesgo_picos r | F1 v | F1 t | F1 r |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| homóloga | GEC | 48.57 | 30.33 | 27.20 | 25.51 | 20.88 | 20.39 | -2.29 | -1.88 | -0.95 | 58.90 | 49.93 | 30.89 | -51.13 | -43.75 | -23.93 | 0.77 | 0.72 | 0.70 |
| log | GEC | 56.04 | 38.87 | 36.87 | 27.84 | 23.54 | 23.80 | -11.52 | -10.65 | -10.29 | 69.39 | 64.06 | 43.91 | -63.31 | -60.36 | -39.16 | 0.66 | 0.60 | 0.56 |
| `@bc` | GEC | 48.27 | 32.05 | 30.32 | 25.50 | 21.09 | 21.45 | -4.06 | -2.86 | -3.03 | 58.56 | 53.44 | 34.86 | -49.25 | -47.41 | -27.34 | 0.75 | 0.69 | 0.73 |
| homóloga | fuera | 11.73 | 6.09 | 7.18 | 7.58 | 6.09 | 7.18 | 1.78 | 2.09 | 3.14 | 43.48 | — | — | -31.78 | — | — | 0.50 | — | — |
| log | fuera | 11.58 | 5.46 | 5.71 | 6.94 | 5.46 | 5.71 | -1.81 | -1.53 | -0.62 | 49.83 | — | — | -43.06 | — | — | 0.00 | — | — |
| `@bc` | fuera | 11.04 | 5.65 | 6.92 | 7.02 | 5.65 | 6.92 | 1.29 | 1.19 | 3.13 | 42.91 | — | — | -34.50 | — | — | 0.50 | — | — |

**AE Conv1D β0**

| base | zona | rmse_pond v | rmse_pond t | rmse_pond r | rmse v | rmse t | rmse r | sesgo v | sesgo t | sesgo r | rmse_picos v | rmse_picos t | rmse_picos r | sesgo_picos v | sesgo_picos t | sesgo_picos r | F1 v | F1 t | F1 r |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| homóloga | GEC | 46.64 | 30.60 | 27.68 | 25.37 | 20.53 | 20.25 | -1.01 | -2.29 | -1.33 | 56.96 | 51.36 | 31.01 | -48.36 | -46.34 | -25.11 | 0.73 | 0.68 | 0.70 |
| log | GEC | 56.68 | 42.12 | 40.21 | 28.00 | 24.97 | 25.23 | -11.92 | -12.57 | -12.12 | 71.72 | 68.81 | 48.10 | -66.04 | -65.40 | -44.02 | 0.63 | 0.43 | 0.40 |
| `@bc` | GEC | 48.76 | 35.36 | 33.59 | 25.54 | 21.82 | 22.23 | -4.43 | -5.21 | -5.28 | 61.00 | 58.71 | 39.12 | -52.32 | -53.61 | -33.49 | 0.74 | 0.66 | 0.67 |
| homóloga | fuera | 11.40 | 5.91 | 7.18 | 7.36 | 5.91 | 7.18 | 1.63 | 1.89 | 2.75 | 42.35 | — | — | -29.37 | — | — | 0.67 | — | — |
| log | fuera | 11.76 | 5.65 | 5.94 | 7.04 | 5.65 | 5.94 | -1.91 | -1.65 | -0.95 | 50.29 | — | — | -43.04 | — | — | 0.40 | — | — |
| `@bc` | fuera | 11.15 | 5.74 | 6.89 | 7.04 | 5.74 | 6.89 | 1.21 | 1.07 | 2.74 | 43.43 | — | — | -34.24 | — | — | 0.57 | — | — |

  - Fuera de GEC no hay picos en `test`/`ref` (0 episodios); el F1 de `test`/`ref` también queda nulo.

### Global (126 396 horas comunes)

| base | rmse_pond v | rmse_pond t | rmse_pond r | rmse v | rmse t | rmse r |
|---|---|---|---|---|---|---|
| persistencia | 18.79 | 24.90 | 26.35 | 16.37 | 18.03 | 21.15 |
| LightGBM B | 19.52 | 23.58 | 23.82 | 17.75 | 17.67 | 19.17 |
| DMDc meteo sin pesos | 18.39 | 24.72 | 24.20 | 14.48 | 14.94 | 17.33 |
| DMDc log | 19.61 | 31.87 | 31.40 | 14.08 | 16.51 | 19.58 |
| DMDc log `@bc` | 17.80 | 26.32 | 25.36 | 13.54 | 14.75 | 17.35 |
| AE MLP β0 | 19.60 | 26.19 | 25.81 | 14.92 | 15.60 | 18.22 |
| AE MLP β0 log | 21.43 | 33.39 | 35.13 | 15.37 | 17.24 | 21.23 |
| AE MLP β0 log `@bc` | 19.32 | 27.41 | 28.82 | 14.53 | 15.59 | 19.15 |
| AE Conv1D β0 | 19.02 | 26.41 | 26.28 | 14.74 | 15.29 | 18.09 |
| AE Conv1D β0 log | 21.60 | 36.17 | 38.35 | 15.47 | 18.25 | 22.53 |
| AE Conv1D β0 log `@bc` | 19.41 | 30.26 | 31.99 | 14.55 | 16.07 | 19.87 |

### Clasificación del `ICAP_zona` (por día, comunes; `test`)

| base | tp | fn | fp | tn | accuracy | recall | precision | f1 |
|---|---|---|---|---|---|---|---|---|
| persistencia | 22 | 11 | 13 | 152 | 0.88 | 0.67 | 0.63 | 0.65 |
| LightGBM B | 37 | 4 | 30 | 175 | 0.86 | 0.90 | 0.55 | 0.69 |
| DMDc meteo sin pesos | 24 | 10 | 12 | 171 | 0.90 | 0.71 | 0.67 | 0.69 |
| DMDc log | 11 | 23 | 3 | 180 | 0.88 | 0.32 | 0.79 | 0.46 |
| DMDc log `@bc` | 23 | 11 | 9 | 174 | 0.91 | 0.68 | 0.72 | 0.70 |
| AE MLP β0 | 25 | 9 | 10 | 173 | 0.91 | 0.74 | 0.71 | 0.72 |
| AE MLP β0 log | 16 | 18 | 3 | 180 | 0.90 | 0.47 | 0.84 | 0.60 |
| AE MLP β0 log `@bc` | 23 | 11 | 10 | 173 | 0.90 | 0.68 | 0.70 | 0.69 |
| AE Conv1D β0 | 23 | 11 | 11 | 172 | 0.90 | 0.68 | 0.68 | 0.68 |
| AE Conv1D β0 log | 10 | 24 | 2 | 181 | 0.88 | 0.29 | 0.83 | 0.43 |
| AE Conv1D β0 log `@bc` | 20 | 14 | 7 | 176 | 0.90 | 0.59 | 0.74 | 0.66 |

### Configs elegidas, `control_test` y reconstrucción

| campaña | elegida | `puntaje` | F1 búsqueda | `rmse_rec` (z-log) | `lambda_max` | `control_test` (mejor por `rmse_pond` → elegida) |
|---|---|---|---|---|---|---|
| DMDc log | `h` 144 / `m` 24 / `r` completo / ridge-1e-5 | 19.63 | 0.704 | — | — | h48/m24/r384/ridge-1e-5 30.84 (F1 0.49) → elegida 31.95 (F1 0.46), 233 vs 217 días |
| MLP β0 log | `d` 64 / ridge 1e-4 | 20.23 | 0.765 | 0.462 | 0.99973 | la elegida: 33.37 (F1 0.60), 217 días |
| Conv1D β0 log | `d` 64 / ridge 1e-4 | 20.50 | 0.789 | 0.469 | 0.99976 | la elegida: 36.19 (F1 0.43), 217 días |

  - `configs.json`: 72 configs en el DMDc y 12 en cada AE, todas con `control_test`. `rmse_rec` del AE queda en z-log (0.462 / 0.469); no se compara con el del homólogo.

### `σ²` medio por serie y paso, recortes

| serie | DMDc k1 | DMDc k12 | DMDc k24 | MLP k1 | MLP k12 | MLP k24 | Conv k1 | Conv k12 | Conv k24 |
|---|---|---|---|---|---|---|---|---|---|
| pm25-plc2 | 0.140 | 0.461 | 0.499 | 0.239 | 0.509 | 0.532 | 0.251 | 0.515 | 0.537 |
| pm10-plc2 | 0.108 | 0.366 | 0.398 | 0.179 | 0.405 | 0.425 | 0.189 | 0.409 | 0.428 |
| pm25-nie | 0.168 | 0.507 | 0.561 | 0.254 | 0.557 | 0.592 | 0.265 | 0.561 | 0.596 |
| pm10-nie | 0.123 | 0.367 | 0.407 | 0.179 | 0.408 | 0.434 | 0.188 | 0.409 | 0.436 |
| pm25-enc | 0.127 | 0.425 | 0.465 | 0.207 | 0.469 | 0.492 | 0.216 | 0.476 | 0.499 |
| pm10-enc | 0.111 | 0.392 | 0.433 | 0.181 | 0.441 | 0.466 | 0.191 | 0.445 | 0.470 |

  - 37 ventanas × 6 series × 24 pasos por campaña; `n` mínimo 11 314; 0 celdas en `sin_corregir` y 0 pasos recortados de 72 224 496. Tope por serie en 7.11–7.43 (log).

### Tiempos reales frente a la cota (Tramo 5)

| campaña | real | cota | `max_runtime_s` |
|---|---|---|---|
| Conv1D β0 log | 9 159 s | 9 077 s | 27 600 |
| MLP β0 log | 5 102 s | 5 958 s | 18 000 |
| DMDc log | 1 475 s | 3 622 s | 11 400 |

  - Suma de cotas 18 658 s. El Conv1D se pasó de su cota por 82 s (2 %) y quedó dentro de `max_runtime_s`; no se relanza.

- **Resultado:** el log **sin corrección** empeora `test` frente a su homóloga en las 3 parejas (`rmse_pond` +7.41 DMDc, +7.40 MLP, +10.00 Conv1D) y subestima (−5.95 / −6.12 / −7.15 de sesgo). La corrección recupera casi todo (`@bc` +1.89 / +1.43 / +4.12) y devuelve el sesgo a −1.22 / −0.84 / −2.09, todavía por debajo de la homóloga (≈0). En `ref` el orden es el mismo (`@bc` 25.15 / 28.62 / 31.75 contra 24.06 / 25.65 / 26.12 y 31.09 / 34.81 / 37.99 del log). En `valid` el `@bc` del DMDc es el mejor de su pareja (17.79). La pérdida del log se concentra en MP2.5 y en GEC; fuera de GEC el log gana a su homóloga en `test` (DMDc 5.29 contra 6.76; MLP 5.46 contra 6.09; Conv1D 5.65 contra 5.91).
  - `HALLAZGO:` en `test` el log sin corrección sube `rmse_pond` de las 6 series en +30 % (DMDc 24.54→31.95), +29 % (MLP 25.97→33.37) y +38 % (Conv1D 26.19→36.19); `@bc` queda en +8 %, +6 % y +16 %.
  - `HALLAZGO:` la pérdida del log está en MP2.5: `test` `rmse_pond` por serie (homóloga → log → `@bc`) en pm25-plc2 31.43→40.79→31.88 (DMDc), 33.84→45.39→35.56 (MLP), 33.67→48.23→38.85 (Conv1D); en pm25-nie el Conv1D 29.61→48.99→40.12. En las 3 series MP10 el log queda a ≤3.5 de su homóloga y `@bc` a ≤2.7.
  - `HALLAZGO:` el sesgo del log en `test` es −5.95 / −6.12 / −7.15 y el de `@bc` −1.22 / −0.84 / −2.09 (homólogas 0.21 / 0.09 / −0.22). En GEC el sesgo del log llega a −10.68 / −10.65 / −12.57 y el `@bc` a −3.78 / −2.86 / −5.21.
  - `HALLAZGO:` los picos empeoran con el log: `sesgo_picos` en `test` −60.83 / −60.36 / −65.40 frente a −41.57 / −43.75 / −46.34 de las homólogas; `@bc` queda en −49.50 / −47.41 / −53.61, aún peor que la homóloga. Fuera de GEC los picos solo existen en `valid` y el `@bc` se acerca a la homóloga (−23.75 contra −17.52 en el DMDc).
  - `HALLAZGO:` clasificación del `ICAP_zona` en `test`: el log baja el recall (0.32 / 0.47 / 0.29) y sube la precision (0.79 / 0.84 / 0.83); el F1 cae a 0.46 / 0.60 / 0.43. El `@bc` recupera recall (0.68 / 0.68 / 0.59) y F1 (0.70 / 0.69 / 0.66) frente a 0.69 / 0.72 / 0.68 de las homólogas.
  - `HALLAZGO:` GEC concentra la pérdida: en `test` el log sube `rmse_pond` en GEC a 37.38 / 38.87 / 42.12 (homólogas 28.63 / 30.33 / 30.60) y el `@bc` queda en 31.02 / 32.05 / 35.36; fuera de GEC el log (5.29 / 5.46 / 5.65) supera a su homóloga (6.76 / 6.09 / 5.91) y el `@bc` queda entre ambas.
  - `HALLAZGO:` en la global con persistencia y LightGBM B, `test` `rmse_pond`: LightGBM B 23.58, DMDc sin pesos 24.72, DMDc `@bc` 26.32, MLP `@bc` 27.41, Conv1D `@bc` 30.26; los log sin corrección 31.87 / 33.39 / 36.17.
  - `HALLAZGO:` `σ²` dentro de muestra es mayor en MP2.5 que en MP10 (paso 24: 0.465–0.596 contra 0.407–0.470) y crece del paso 1 al 24; `n` mínimo 11 314 y 0 recortes.

### Sesgo por concentración y combinaciones (horas comunes, `test`)

Sesgo (%) por nivel de concentración de MP, relativo al umbral de episodio:

| nivel | DMDc | log | `@bc` | LightGBM B |
|---|---|---|---|---|
| < 25 % | +3.9 | 0.0 | +3.1 | +5.0 |
| 50-100 % | -9.3 | -20.6 | -12.2 | -2.2 |
| 100-150 % | -13.1 | -24.1 | -14.3 | +4.1 |
| > 150 % | -30.2 | -44.4 | -31.7 | -6.8 |

  - `HALLAZGO:` las 4 subestiman más cuanto mayor es la concentración (de +3.9 a -30.2 en el DMDc; de 0.0 a -44.4 en el log). La corrección `σ²/2` sube todos los niveles en una cantidad parecida (+3.1 / +8.4 / +9.8 / +12.7 puntos frente al log) y no corrige los picos. LightGBM B es el único que casi no subestima los picos (+5.0 / -2.2 / +4.1 / -6.8).
  - `HALLAZGO:` por mes de `test` (`rmse_pond`), el DMDc `@bc` gana al DMDc en 8 de 11 meses; la pérdida se concentra en mayo (38.2 frente a 33.1).
  - `HALLAZGO:` en `valid` el DMDc `@bc` gana al DMDc en 15 de 17 ventanas fuera de GEC y en 9 de 18 en GEC.
  - `HALLAZGO:` los errores del DMDc `@bc` frente al DMDc tienen correlación 0.92.
  - `HALLAZGO:` combinaciones con regla por época fijada antes (no elegida por `test`): DMDc en GEC + DMDc `@bc` fuera da `valid` 17.78 / `test` 24.65 (`rmse` `test` 14.74); LightGBM en GEC + DMDc `@bc` fuera, `test` 23.54 (`rmse` `test` 17.61); media DMDc + `@bc`, `rmse` `test` 14.51.
- **Decisión / siguiente paso:** el change cierra como comparativo. Con `test`: el log sin corrección no alcanza a su homóloga en ninguna de las 3 parejas; la corrección de sesgo recupera la mayor parte (queda 1.4–4.1 peor en `rmse_pond`, con mejor `rmse` y sesgo casi nulo) y en GEC sigue por detrás, mientras que fuera de GEC el log gana. El DMDc y el AE sin transformación siguen siendo la referencia; las 3 campañas log quedan como línea probada, en Modelos y fuera de DMD. Criterio de cierre verificado: lote `COMPLETA` dentro de `max_runtime_s`; `predictions_bc.parquet`, `metrics_bc.json`, `log.json` (37 × 6 × 24), `configs.json` con `control_test` e `icap_zona` con clasificación; las campañas anteriores iguales; `make test` y `make test-real` en verde.

---

## 2026-12-09 — dashboard-ae-dmd: descriptivos, cobertura, precálculo y sección AE

- **Hipótesis:** el dashboard puede mostrar todas las campañas (con descriptivo y motivo de exclusión), dejar de calcular DMD al abrirse y sumar una sección AE, sin tocar el job ni los modelos.
- **Qué se probó:** 26 campañas visibles (persistencia, LightGBM A/B, 11 DMD/DMDc con `modos.parquet`, 12 AE de `ae-dmd`, `ae-dmd-gec` y `log-target`, y 3 `@bc`); precálculo de las 11 DMD en `data/precalc/`; páginas de Modelos, DMD, Diagnóstico → DMD y AE. `make test` 1069 passed y `make test-real` 106 passed.
- **Resultado:**
  - `HALLAZGO:` la cobertura real queda completa en las 4 secciones: toda campaña no descartada y no `FALLIDA` está incluida o excluida con motivo (test `real` nuevo sobre `data/training/`).
  - `HALLAZGO:` el precálculo de las 11 campañas DMD ocupa 822,8 MB; 1 a 20 min por campaña (~56 min en total). Lo más lento es `estabilidad.parquet` de las ampliadas (733 s la con calendario y 563 s la sin pesos).
  - `HALLAZGO:` con el precálculo, las páginas DMD no calculan al abrirse. Con una ampliada, Familias abre en 6,2 s, Energía en 4,6 s y Diagnóstico → DMD en 5,0 s; Σ SHAP + media = `y_pred` del job (atol 1e-4).
  - `HALLAZGO (corregido):` `empuje.razones` armaba los estados con `dmdc.states_in` sin `m` y usaba 24 retardos de meteo en vez de 48, así que `dmda-meteo-cal-sin-pesos-20261205-1959` (la única DMD con 48) no escribía `empuje.parquet` y la página Energía ya fallaba con esa campaña antes del precálculo; `familias.forma` tenía el mismo problema. Con `m` pasado, su empuje se escribe (47,3 s) y su cálculo directo iguala al guardado.
  - `HALLAZGO:` `@bc` entra solo en Modelos (su base aporta modos, reconstrucción y curvas), con el motivo `variante @bc: entra solo en Modelos`; lo aprobó el operador para que la partición completa siga valiendo.
- **Decisión / siguiente paso:** el change cierra (tag `dashboard-ae-dmd`). El dashboard queda con Modelos (descriptivos, `@bc`, Época y nivel, Test por mes), DMD leyendo `data/precalc/`, Diagnóstico → DMD y sección AE. Regenerar el precálculo es `scripts/precalc_dmd.py` (`--forzar` si `fuentes.json` avisa); `data/precalc/` no va a git ni a S3.

---

## 2026-12-12 - koopman: Koopman con dinámica modal entrenable

- **Hipótesis:** un autoencoder con estado de 144 h de MP y una dinámica latente modal `z_{t+1} = A z_t + B c_t` (A diagonal por bloques entrenable, B solo para el calendario) mejora a la persistencia y a LightGBM en `rmse_pond`. El encoder puede ser MLP o GRU.
- **Enmienda 2026-12-10 (D57): la GRU lee solo las últimas 24 h de MP.** El estado sigue en `h` = 144 y el encoder MLP no cambia; la meteo entra igual.
  - Porqué: en el análisis lineal por serie, pasar de 24 h a 144 h de estado mejora el RMSE menos de 1 %; en LightGBM B cada rezago de 24-168 h pesa 0,2-4 % del total; con 144 pasos la cota de la GRU daba 28,95 h por campaña, fuera del presupuesto de una campaña corta.
  - La prueba GRU del lote `lote-20261210-1535` (144 pasos) queda obsoleta y se relanza con 24 pasos. La prueba MLP de ese lote se conserva (`E0` 30, `E` 15, `w_lin` 0,839 / 0,846, precalentado).
- **Corrección 2026-12-10 (D55, D57): la GRU recorre las 144 h en 24 bloques de 6 h.** Estado y encoder MLP sin cambios; la meteo entra igual.
  - Porqué: el costo de la GRU lo pone el número de pasos. Bench por época con H 64: 144 pasos de 1 h, 59,2 s; 24 pasos de 1 h, 8,0 s; 24 bloques de 6 h (Linear 36→32 compartida por bloque), 5,3 s. Con 144 pasos la cota de la GRU daba 28,95 h por campaña; leer solo 24 h descartaba 120 h de estado.
  - La prueba GRU del lote `lote-20261210-2128` (24 pasos de 1 h) terminó `COMPLETA` en 3726 s y queda solo como referencia de tiempo. Se relanza con bloques de 6 h (lote `lote-20261210-2315`, tag `739a6d928e26`).
- **Qué se probó:** las 4 campañas `koop-gru-cal-20261212-1155`, `koop-gru-20261212-1156`, `koop-mlp-cal-20261212-1157` y `koop-mlp-20261212-1159` (lote `lote-20261212-1154`, imagen `sinca-train:e896117ace25`, `ml.m5.2xlarge` on-demand, concurrencia 2). 6 series, 36 ventanas `valid` de 2023-01 a 2025-12, `test` 2026-01-01 a 2026-11-22 y `ref` 2026-07-01 a 2026-10-04. Horas comunes: 126 252 con las referencias y 134 070 contra los `@pre`. Detalle en `data/comparacion/koopman{,-pre,-gec,-pre-gec}.md`.
- **Regla de lectura (D57):** se concluye con `test` y horas comunes; `valid` solo se reporta. Mejora = F1 +0,03 o más, o `rmse_pond` > 2 % mejor sin perder más de 0,03 de F1. Niveles: (1) contra el `@pre` del mismo encoder; (2) contra el DMDc meteo y meteo + calendario y el AE MLP β0 de `ae-dmd`; (3) picos contra el DMDc y LightGBM B. Comparativo: no exige ganar.

### Prueba corta (D57)

| encoder | `E0` | `E` | `w_lin` (64 / 128) | `inicio` | cota (sin / con calendario) |
|---|---|---|---|---|---|
| MLP | 30 | 15 | 0,839 / 0,846 | precalentado | 2,40 h / 2,64 h |
| GRU | 35 | 20 | 1,985 / 1,900 | precalentado | 6,65 h / 6,60 h |

`rmse_pond` de valid por caso y ventana (la prueba corre 4 ventanas en el caso modal y 1–2 en el resto):

| encoder | caso | 2023-07 | 2024-01 | 2024-10 | 2025-04 | \|λ\| máx. | `cond(P)` | negativos recortados | `r` |
|---|---|---|---|---|---|---|---|---|---|
| MLP | modal + precalentado | 36,43 | 7,05 | 6,75 | 8,81 | 0,99939 | 397 | 0 | 0,9994 |
| MLP | libre + precalentado | 39,31 | 3,09 | — | — | 1,0038 | — | — | — |
| MLP | modal + neutro | 47,92 | 6,57 | — | — | — | — | — | — |
| MLP | modal + precalentado + calendario | 40,16 | — | — | — | — | — | — | — |
| GRU | modal + precalentado | 40,52 | 4,26 | 8,44 | 8,96 | 0,99964 | 154 | 0 | 0,9996 |
| GRU | libre + precalentado | 44,93 | 3,40 | — | — | 1,0061 | — | — | — |
| GRU | modal + neutro | 49,97 | 4,64 | — | — | — | — | — | — |
| GRU | modal + precalentado + calendario | 47,84 | — | — | — | — | — | — | — |

- Ningún chequeo marcó parada: libre \|λ\| 1,0038 (MLP) y 1,0061 (GRU) bajo 1,05 y finita; «modal peor que libre» 2,5 % (MLP) y −7,3 % (GRU) bajo 5 %; 0 reales negativos; `r` ≥ 0,995; curvas aplanadas antes de la época 60.
- `usar_neutro` falso en ambos (neutro / precalentado 1,25 en MLP y 1,22 en GRU) → `inicio = precalentado` en las 4 campañas. Tiempos s/época (pre / entrenamiento / post / calendario): MLP 0,42 / 2,97 / 0,47 / 3,36; GRU 1,15 / 5,94 / 0,76 / 5,89.

### Global (126 252 horas comunes; `rmse_pond`)

| campaña | test | ref |
|---|---|---|
| koop-gru-cal | 26,36 | 26,09 |
| koop-gru-cal `@pre` | 28,36 | 27,61 |
| koop-gru | 28,98 | 26,35 |
| koop-gru `@pre` | 28,33 | 27,61 |
| koop-mlp-cal | 27,38 | 24,56 |
| koop-mlp-cal `@pre` | 25,13 | 24,49 |
| koop-mlp | 27,97 | 25,16 |
| koop-mlp `@pre` | 25,19 | 24,43 |
| persistencia | 24,90 | 26,35 |
| LightGBM B | 23,58 | 23,82 |
| DMDc meteo sin pesos | 24,72 | 24,20 |
| DMDc meteo + calendario | 24,68 | 24,14 |
| AE MLP β0 | 26,19 | 25,81 |

### GEC y fuera de GEC (126 252 horas comunes; `v`/`t`/`r` = valid/test/ref)

GEC = 1 abr a 15 sep por hora local.

**GEC**

| campaña | rmse_pond v | rmse_pond t | rmse_pond r | rmse v | rmse t | rmse r | F1 v | F1 t | F1 r |
|---|---|---|---|---|---|---|---|---|---|
| koop-gru-cal | 52,61 | 30,79 | 27,64 | 26,60 | 21,90 | 20,56 | 0,71 | 0,57 | 0,60 |
| koop-gru-cal `@pre` | 46,79 | 33,22 | 29,33 | 24,06 | 21,11 | 20,70 | 0,76 | 0,63 | 0,63 |
| koop-gru | 50,05 | 33,93 | 27,85 | 25,66 | 23,53 | 20,96 | 0,74 | 0,52 | 0,60 |
| koop-gru `@pre` | 47,42 | 33,20 | 29,33 | 24,32 | 21,65 | 20,96 | 0,74 | 0,62 | 0,74 |
| koop-mlp-cal | 51,69 | 31,97 | 25,99 | 26,34 | 22,39 | 19,89 | 0,72 | 0,64 | 0,67 |
| koop-mlp-cal `@pre` | 47,56 | 29,31 | 25,96 | 25,01 | 20,32 | 19,60 | 0,77 | 0,68 | 0,64 |
| koop-mlp | 49,49 | 32,65 | 26,59 | 25,84 | 22,42 | 20,15 | 0,72 | 0,56 | 0,57 |
| koop-mlp `@pre` | 47,82 | 29,39 | 25,89 | 25,04 | 20,30 | 19,53 | 0,75 | 0,71 | 0,70 |
| persistencia | 42,71 | 29,38 | 28,06 | 29,51 | 24,57 | 23,94 | 0,69 | 0,61 | 0,67 |
| LightGBM B | 49,91 | 27,84 | 25,22 | 32,55 | 24,03 | 21,67 | 0,59 | 0,68 | 0,69 |
| DMDc meteo sin pesos | 44,85 | 28,81 | 25,56 | 23,94 | 19,90 | 19,42 | 0,80 | 0,66 | 0,70 |
| DMDc meteo + calendario | 44,64 | 28,77 | 25,51 | 23,88 | 19,90 | 19,37 | 0,79 | 0,65 | 0,64 |
| AE MLP β0 | 49,16 | 30,55 | 27,31 | 25,76 | 21,03 | 20,56 | 0,77 | 0,70 | 0,70 |

**Fuera de GEC**

| campaña | rmse_pond v | rmse_pond t | rmse_pond r | rmse v | rmse t | rmse r | F1 v | F1 t | F1 r |
|---|---|---|---|---|---|---|---|---|---|
| koop-gru-cal | 10,98 | 5,52 | 6,01 | 6,78 | 5,52 | 6,01 | 0,40 | — | — |
| koop-gru-cal `@pre` | 10,02 | 5,77 | 5,96 | 6,71 | 5,77 | 5,96 | 0,29 | — | — |
| koop-gru | 7,44 | 6,23 | 7,43 | 6,54 | 6,23 | 7,43 | 0,86 | — | — |
| koop-gru `@pre` | 9,57 | 5,96 | 6,35 | 6,73 | 5,96 | 6,35 | 0,50 | — | — |
| koop-mlp-cal | 10,54 | 6,08 | 6,73 | 6,70 | 6,08 | 6,73 | 0,67 | — | — |
| koop-mlp-cal `@pre` | 11,92 | 5,87 | 6,91 | 7,39 | 5,87 | 6,91 | 0,50 | — | — |
| koop-mlp | 8,95 | 6,01 | 7,51 | 6,58 | 6,01 | 7,51 | 0,57 | — | — |
| koop-mlp `@pre` | 11,54 | 5,97 | 7,19 | 7,41 | 5,97 | 7,19 | 0,50 | — | — |
| persistencia | 11,20 | 6,07 | 7,46 | 7,56 | 6,07 | 7,46 | 0,67 | — | — |
| LightGBM B | 10,34 | 6,00 | 6,90 | 7,62 | 6,00 | 6,90 | 0,00 | — | — |
| DMDc meteo sin pesos | 10,83 | 6,68 | 7,81 | 8,12 | 6,68 | 7,81 | 0,75 | — | — |
| DMDc meteo + calendario | 11,23 | 6,43 | 7,63 | 7,78 | 6,43 | 7,63 | 1,00 | — | — |
| AE MLP β0 | 11,81 | 6,06 | 6,99 | 7,58 | 6,06 | 6,99 | 0,57 | — | — |

  - Fuera de GEC hay 0–4 días con `ICAP_zona > 100` en `valid` y 0 en `test`/`ref`: el F1 de esas columnas queda nulo y el de `valid` es de apoyo.

### Clasificación del `ICAP_zona` (por día, `test`, todas las filas de cada campaña)

| campaña | tp | fn | fp | tn | accuracy | recall | precision | F1 |
|---|---|---|---|---|---|---|---|---|
| koop-gru-cal | 18 | 16 | 10 | 173 | 0,88 | 0,53 | 0,64 | 0,58 |
| koop-gru-cal `@pre` | 18 | 16 | 5 | 178 | 0,90 | 0,53 | 0,78 | 0,63 |
| koop-gru | 16 | 18 | 9 | 174 | 0,88 | 0,47 | 0,64 | 0,54 |
| koop-gru `@pre` | 16 | 18 | 2 | 181 | 0,91 | 0,47 | 0,89 | 0,62 |
| koop-mlp-cal | 22 | 12 | 10 | 173 | 0,90 | 0,65 | 0,69 | 0,67 |
| koop-mlp-cal `@pre` | 24 | 10 | 13 | 170 | 0,89 | 0,71 | 0,65 | 0,68 |
| koop-mlp | 18 | 16 | 11 | 172 | 0,88 | 0,53 | 0,62 | 0,57 |
| koop-mlp `@pre` | 24 | 10 | 10 | 173 | 0,91 | 0,71 | 0,71 | 0,71 |
| persistencia | 22 | 11 | 13 | 152 | 0,88 | 0,67 | 0,63 | 0,65 |
| LightGBM B | 37 | 4 | 30 | 175 | 0,86 | 0,90 | 0,55 | 0,69 |
| DMDc meteo sin pesos | 24 | 10 | 12 | 171 | 0,90 | 0,71 | 0,67 | 0,69 |
| DMDc meteo + calendario | 24 | 10 | 13 | 170 | 0,89 | 0,71 | 0,65 | 0,68 |
| AE MLP β0 | 25 | 9 | 10 | 173 | 0,91 | 0,74 | 0,71 | 0,72 |

  - La clasificación del MLflow del baseline no trae estas filas; la fuente es `metricas.parquet`.

### Picos (`test`; días/series con pico; `rmse_picos` y `sesgo_picos` en µg/m³)

Media de las 3 series PM2.5 con picos en `test` (pm25-plc2, pm25-nie, pm25-enc; n = 888 / 450 / 803):

| campaña | `rmse_picos` | `sesgo_picos` |
|---|---|---|
| koop-gru-cal | 32,5 | −20,9 |
| koop-gru | 34,2 | −21,4 |
| koop-mlp-cal | 33,1 | −20,1 |
| koop-mlp | 34,0 | −23,0 |
| persistencia | 31,8 | −14,7 |
| LightGBM B | 26,8 | −2,5 |
| DMDc meteo sin pesos | 28,1 | −20,1 |
| DMDc meteo + calendario | 27,8 | −19,7 |
| AE MLP β0 | 30,7 | −21,1 |

### Linealidad y modos (`test`, variante aprendida)

ρ(k) = sqrt(Σ num / Σ den), k = 1, 6, 12, 24; GEC y fuera de GEC.

| campaña | ρ(1) | ρ(6) | ρ(12) | ρ(24) | fuera ρ(1) | fuera ρ(6) | fuera ρ(12) | fuera ρ(24) |
|---|---|---|---|---|---|---|---|---|
| koop-gru-cal | 1,11 | 0,90 | 0,86 | 1,11 | 1,02 | 0,78 | 0,77 | 1,40 |
| koop-gru | 1,24 | 1,15 | 1,05 | 1,06 | 1,19 | 1,23 | 1,38 | 1,66 |
| koop-mlp-cal | 1,09 | 0,82 | 0,80 | 0,95 | 1,53 | 1,48 | 1,74 | 2,43 |
| koop-mlp | 1,14 | 0,85 | 0,86 | 0,95 | 1,73 | 1,59 | 1,92 | 2,59 |

Movimiento de los modos entre inicio y final (pares inicio/final por ventana, semilla y modo de `koopman_modos.parquet`; no es el `r` máximo):

| campaña | \|Δr\| mediana | \|Δr\| p90 | \|Δθ\| mediana | \|Δθ\| p90 |
|---|---|---|---|---|
| koop-gru | 0,009 | 0,057 | 0,006 | 0,081 |
| koop-gru-cal | 0,008 | 0,039 | 0,018 | 0,074 |
| koop-mlp | 0,003 | 0,016 | 0,016 | 0,051 |
| koop-mlp-cal | 0,004 | 0,015 | 0,017 | 0,053 |

  - Los modos sí se movieron; solo los de `r` ≈ 0,999 (3–5 % de los modos) quedaron casi fijos, por saturación de la sigmoide.
  - El espacio latente de Koopman no se compara con los modos del DMDc (bases distintas).

### Elegida, `control_test` y tiempos reales

| campaña | d elegida | \|λ\| máx. | `puntaje` | F1 búsqueda | `control_test` (mejor por `rmse_pond` → elegida) | tiempo real | cota | `max_runtime_s` |
|---|---|---|---|---|---|---|---|---|
| koop-gru-cal | 64 | 0,99935 | 19,98 | 0,762 | d 64: 26,41 / F1 0,58 → la misma | 21 952 s (6,10 h) | 6,60 h | 71 400 |
| koop-gru | 128 | 0,99944 | 19,09 | 0,800 | d 64: 27,13 / 0,60 → elegida 28,89 / 0,54 | 24 973 s (6,94 h) | 6,65 h | 72 000 |
| koop-mlp-cal | 128 | 0,99919 | 20,24 | 0,800 | d 128: 27,35 / 0,67 → la misma | 9 856 s (2,74 h) | 2,64 h | 28 800 |
| koop-mlp | 128 | 0,99932 | 19,53 | 0,769 | d 128: 27,96 / 0,57 → la misma | 9 522 s (2,65 h) | 2,40 h | 26 400 |

  - `w_lin`: 0,839 / 0,846 en las MLP y 1,985 / 1,900 en las GRU. Los tiempos reales caben en `max_runtime_s`; en 3 de las 4 quedan 4 %, 4 % y 10 % sobre la cota medida, sin acercarse al tope.

- **Resultado (test, regla de D57 por nivel):**
  - **Nivel 1, contra el `@pre`:** ninguna campaña mejora. `rmse_pond` aprendido / `@pre`: gru-cal 26,36 / 28,36 (7,1 % mejor, pero F1 0,58 contra 0,63, −0,05 > 0,03), gru 28,98 / 28,33 (−2,3 %), mlp-cal 27,38 / 25,13 (−8,9 %), mlp 27,97 / 25,19 (−11,0 %). F1: −0,05 / −0,08 / −0,01 / −0,14. El entrenamiento conjunto no supera al AE β0 con ridge.
  - **Nivel 2, contra DMDc y AE:** ninguna campaña mejora. Mejor `rmse_pond` aprendido 26,36 (gru-cal) contra 24,72 / 24,68 del DMDc y 26,19 del AE MLP β0; mejor F1 0,67 (mlp-cal) contra 0,66 / 0,65 del DMDc y 0,70 del AE: +0,01 / +0,02, menos de +0,03, y con `rmse_pond` 27,38 (+10,7 % / +10,9 % frente al DMDc). Persistencia queda con mejor `rmse_pond` (24,90) y peor F1 (0,65); LightGBM B lidera `rmse_pond` (23,58) y F1 (0,69).
  - **Nivel 3, picos:** ninguna mejora. Las 4 subestiman los picos (media PM2.5 `rmse_picos` 32,5–34,2 y `sesgo_picos` −20,1 a −23,0) frente al DMDc (27,8–28,1, −19,7 a −20,1) y a LightGBM B (26,8, −2,5).
  - `valid` se reporta: el `@pre` gana en GEC (46,79–47,82 contra 49,49–52,61) y la aprendida mejora fuera de GEC en 3 de 4; no cambia la lectura, que se hace con `test`.
  - `HALLAZGO:` en `test` y horas comunes la dinámica aprendida pierde contra su `@pre` en F1 en las 4 campañas (−0,05 gru-cal, −0,08 gru, −0,01 mlp-cal, −0,14 mlp) y en `rmse_pond` en 3 de 4 (solo gru-cal mejora, 26,36 contra 28,36). Entrenar A junto con la red no se traduce en mejor pronóstico que el ridge sobre el AE β0.
  - `HALLAZGO:` el calendario baja `rmse_pond` de `test` en los 2 encoders (GRU 28,98 → 26,36, −9,0 %; MLP 27,97 → 27,38, −2,1 %) y sube F1 (GRU 0,54 → 0,58; MLP 0,57 → 0,67); no alcanza para superar al DMDc ni al AE.
  - `HALLAZGO:` ρ ≈ 1 significa que A no explica más que dejar el latente quieto (0 = dinámica lineal exacta, 1 = latente quieto). En GEC ρ(k) queda en 0,80–1,24 para k ≤ 24 y ρ(1) > 1 en las 4 campañas (1,09–1,24); fuera de GEC ρ(24) sube a 1,40 / 1,66 / 2,43 / 2,59. El latente no quedó lineal, ni en GEC ni fuera.
  - `HALLAZGO:` los picos se subestiman en las 4 campañas (`sesgo_picos` −20,1 a −23,0 en la media PM2.5 de `test`) frente a LightGBM B (−2,5) y el DMDc (−19,7 / −20,1).
- **Decisión / siguiente paso:** el change cierra como comparativo. En `test` (horas comunes) ninguno de los 3 niveles alcanza la regla de mejora de D57: la dinámica entrenable no supera al precalentado, al DMDc ni al AE, y los picos empeoran. El DMDc y el AE MLP β0 siguen siendo la referencia; las 4 campañas Koopman quedan como línea probada, cargan en Modelos y fuera de DMD, Diagnóstico y AE. Criterio de cierre verificado: prueba corta hecha y descartada, lote `lote-20261212-1154` `COMPLETA` dentro de `max_runtime_s`, `configs.json` de 2 con `control_test`, los 4 archivos `koopman_*`, `@ridge` y `@pre` por serie, `icap_zona` con clasificación, `make test` y `make test-real` en verde.

---

## 2026-12-14 — koopman-hp: cuatro hiperparámetros de Koopman (`w_lin`, decoder, aumentado, `param_r`)

- **Hipótesis:** los 4 hiperparámetros de D58 (`w_lin` ×1/×5/×20 del valor medido, decoder MLP o lineal sin bias, estado aumentado con V_r fija, parametrización de r sigmoide o exp) mueven el pronóstico de Koopman; se prueban en 24 combinaciones con una corrida de 60 épocas y cortes 15/30/45/60, con búsqueda y reajuste en campañas separadas (≤ 10 h cada una) y redes guardadas para diagnosticar sin reentrenar. Comparativo, no exige ganar.
- **Qué se probó:** 6 series, 36 ventanas `valid` de 2023-01 a 2025-12, `test` 2026-01-01 a 2026-11-22 y `ref` 2026-07-01 a 2026-10-04. Encoder MLP 984→512→256→d con ReLU; `h` 144, `m` 24; precalentado AE β0 de 30 épocas fijas y ridge 1e-4; Adam 1e-3, lote 256, sin scheduler ni early stopping; `L_rec + L_pred` ponderada + `w_lin`·`L_lin`. Fases: búsqueda (24 candidatos = 6 combos × 4 cortes en 12 ventanas + test, 1 semilla; elección por F1 dentro del 2 % del mejor `rmse_pond`, el test no decide) y reajuste (la elegida en 37 ventanas × 3 semillas, valid hasta `E` y test a 60 épocas con los 4 cortes). 8 campañas `ml.m5.2xlarge` on-demand, importadas; detalle en `data/comparacion/koopman-hp{,-pre,-gec,-pre-gec}.md` y `koopman-hp-analisis-*.md`.
- **Regla de lectura (D60):** se concluye con `test` y horas comunes; GEC y fuera de GEC; F1 principal; mejora = F1 +0,03, o `rmse_pond` > 2 % mejor sin perder más de 0,03 de F1. Niveles: (1) contra su `@pre` y `@ridge`; (2) contra `koop-mlp-cal`, DMDc meteo + calendario y AE MLP β0; (3) picos contra DMDc y LightGBM B. Comparativo: no exige ganar.

### Prueba corta

`khp-prueba` (`ml.m5.2xlarge`, `max_runtime_s` 10800): `COMPLETA` en 6270 s (`tiempo_s` = `facturable_s` = 6270), sin paradas.

| aumentado | decoder | `w_lin_base` (mediana de 4 ventanas [rango]) | s/época entrenamiento | `cond_P` máx. | \|λ\| máx. |
|---|---|---|---|---|---|
| no | MLP | 0,854 [0,789–0,945] | 4,23 | ≤ 564 | 0,9967–0,9990 |
| sí | MLP | 1,185 [1,083–1,285] | 4,30 | ≤ 564 | 0,9967–0,9990 |
| no | lineal | 1,062 [0,848–1,197] | 3,67 | ≤ 564 | 0,9967–0,9990 |
| sí | lineal | 1,697 [1,465–1,927] | 3,33 | ≤ 564 | 0,9967–0,9990 |

  - Pendiente de `L_rec` en las últimas 5 épocas del precalentado entre −0,0009 y −0,0017 (no aplanada en 30 épocas). Semilla 0 búsqueda frente a reajuste (informativo): dif. 0 en la prueba; en local con las redes de reajuste, dif. máx. 0,0063 µg/m³ (lin), 0,0010 (mlp), 0,00047 (lin-aug) y 0,00017 (mlp-aug).

### Elegida de cada campaña y `E` (búsqueda; `test` de búsqueda es 1 semilla y solo describe)

| campaña | elegida | `E` | `rmse_pond` valid | F1 valid | `test_rmse_pond` | `test_f1` | candidatos `rmse_pond` | en tolerancia |
|---|---|---|---|---|---|---|---|---|
| khp-mlp | ×1 exp | 60 | 25,04 | 0,507 | 26,66 | 0,472 | 24,71–35,74 | 2 |
| khp-mlp-aug | ×5 σ | 45 | 24,11 | 0,602 | 24,83 | 0,571 | 24,11–32,39 | 3 |
| khp-lin | ×5 exp | 60 | 27,84 | 0,485 | 39,30 | 0,442 | 27,84–38,47 | 1 |
| khp-lin-aug | ×1 σ | 60 | 27,95 | 0,507 | 29,48 | 0,531 | 27,95–46,49 | 1 |

### Cotas y tiempos reales

| campaña | cota búsqueda (prueba) | tiempo búsqueda | `max_runtime_s` búsqueda | cota reajuste (prueba) | cota reajuste (real) | tiempo reajuste | `max_runtime_s` reajuste |
|---|---|---|---|---|---|---|---|
| khp-mlp | 5,64 h | 15 288 s | 61 200 | 8,41 h | 6,26 h | 23 398 s | 67 800 |
| khp-mlp-aug | 5,73 h | 16 068 s | 62 400 | 8,50 h | 6,62 h | 18 106 s | 72 000 |
| khp-lin | 4,87 h | 11 656 s | 52 800 | 7,13 h | 4,71 h | 17 028 s | 51 000 |
| khp-lin-aug | 4,43 h | 11 476 s | 48 000 | 6,50 h | 4,63 h | 16 749 s | 50 400 |

  - Lotes `lote-20261213-1209` (búsqueda) y `lote-20261213-2325` (reajuste), `COMPLETA`. Todas las campañas dentro de `max_runtime_s`; en reajuste `mlp`, `lin-aug` y `lin` superaron su cota estimada en +3,8 %, +0,5 % y +0,4 % (todas ≤ 10 h). Gasto máximo ≈ 59,5 USD por topes (28,7 búsqueda + 30,8 reajuste); esperado ≈ 14 USD (7,2 + 6,8).

### Global (`test` y `ref`, horas comunes de 126 252 filas)

| base | `rmse_pond` test | `rmse_pond` ref |
|---|---|---|
| khp-mlp | 23,50 | 24,78 |
| khp-mlp-aug | 23,84 | 24,73 |
| khp-lin | 27,90 | 30,37 |
| khp-lin-aug | 26,82 | 28,95 |
| koop-mlp-cal | 27,38 | 24,56 |
| DMDc meteo + calendario | 24,68 | 24,14 |
| DMDc meteo | 24,72 | 24,20 |
| AE MLP β0 | 26,19 | 25,81 |
| persistencia | 24,90 | 26,35 |
| LightGBM B | 23,58 | 23,82 |

Variantes `@pre` y `@ridge` (horas comunes de 134 070 filas):

| base | `rmse_pond` test | `rmse_pond` ref |
|---|---|---|
| khp-mlp | 23,49 | 24,81 |
| khp-mlp @pre | 25,13 | 24,49 |
| khp-mlp @ridge | 37,34 | 37,60 |
| khp-mlp-aug | 23,79 | 24,84 |
| khp-mlp-aug @pre | 25,40 | 24,75 |
| khp-mlp-aug @ridge | 40,83 | 42,65 |
| khp-lin | 27,88 | 30,43 |
| khp-lin @pre | 24,71 | 23,96 |
| khp-lin @ridge | 29,66 | 30,21 |
| khp-lin-aug | 26,77 | 28,96 |
| khp-lin-aug @pre | 24,42 | 23,76 |
| khp-lin-aug @ridge | 29,35 | 28,33 |

### GEC y fuera de GEC por variante (134 070 comunes; v/t/r = valid/test/ref)

**GEC**

| base | `rmse_pond` v | `rmse_pond` t | `rmse_pond` r | `rmse` v | `rmse` t | `rmse` r | F1 v | F1 t | F1 r |
|---|---|---|---|---|---|---|---|---|---|
| khp-mlp | 39,28 | 27,96 | 26,27 | 34,80 | 32,58 | 30,33 | 0,58 | 0,55 | 0,48 |
| khp-mlp @pre | 47,56 | 29,31 | 25,96 | 25,01 | 20,32 | 19,60 | 0,77 | 0,68 | 0,64 |
| khp-mlp @ridge | 66,54 | 43,16 | 39,43 | 30,48 | 25,11 | 24,27 | 0,60 | 0,30 | 0,43 |
| khp-mlp-aug | 37,91 | 27,67 | 25,77 | 35,75 | 31,03 | 29,32 | 0,61 | 0,56 | 0,47 |
| khp-mlp-aug @pre | 44,53 | 29,64 | 26,24 | 24,29 | 20,46 | 19,87 | 0,75 | 0,69 | 0,64 |
| khp-mlp-aug @ridge | 73,74 | 47,25 | 44,76 | 34,14 | 27,16 | 26,81 | 0,08 | 0,06 | 0,17 |
| khp-lin | 39,63 | 31,90 | 32,06 | 37,43 | 34,14 | 33,88 | 0,60 | 0,54 | 0,48 |
| khp-lin @pre | 46,95 | 28,98 | 25,46 | 25,45 | 20,48 | 20,06 | 0,77 | 0,68 | 0,64 |
| khp-lin @ridge | 58,11 | 33,97 | 31,67 | 28,72 | 23,06 | 23,25 | 0,72 | 0,62 | 0,67 |
| khp-lin-aug | 38,03 | 29,49 | 30,59 | 35,00 | 31,32 | 31,23 | 0,62 | 0,56 | 0,49 |
| khp-lin-aug @pre | 43,65 | 28,56 | 25,22 | 24,29 | 20,36 | 19,74 | 0,74 | 0,68 | 0,69 |
| khp-lin-aug @ridge | 56,31 | 32,62 | 29,73 | 26,95 | 20,92 | 20,35 | 0,71 | 0,69 | 0,70 |

**Fuera de GEC**

| base | `rmse_pond` v | `rmse_pond` t | `rmse_pond` r | `rmse` v | `rmse` t | `rmse` r | F1 v | F1 t | F1 r |
|---|---|---|---|---|---|---|---|---|---|
| khp-mlp | 15,98 | 10,37 | 16,53 | 14,61 | 10,37 | 16,53 | 0,24 | 0,00 | 0,00 |
| khp-mlp @pre | 11,92 | 5,87 | 6,91 | 7,39 | 5,87 | 6,91 | 0,50 | - | - |
| khp-mlp @ridge | 13,34 | 8,04 | 10,87 | 9,65 | 8,04 | 10,87 | 0,00 | - | - |
| khp-mlp-aug | 18,94 | 13,14 | 19,96 | 18,65 | 13,14 | 19,96 | 0,29 | 0,00 | - |
| khp-mlp-aug @pre | 10,92 | 6,52 | 7,95 | 7,86 | 6,52 | 7,95 | 0,50 | - | - |
| khp-mlp-aug @ridge | 19,07 | 8,19 | 12,06 | 16,12 | 8,19 | 12,06 | 0,00 | - | - |
| khp-lin | 18,77 | 14,67 | 17,10 | 17,94 | 14,67 | 17,10 | 0,36 | 0,00 | - |
| khp-lin @pre | 11,38 | 5,87 | 7,28 | 7,36 | 5,87 | 7,28 | 0,67 | - | - |
| khp-lin @ridge | 20,75 | 13,87 | 13,20 | 18,44 | 13,87 | 13,20 | 0,33 | - | - |
| khp-lin-aug | 19,05 | 15,35 | 14,62 | 18,68 | 15,35 | 14,62 | 0,26 | 0,00 | - |
| khp-lin-aug @pre | 11,11 | 6,87 | 8,08 | 8,16 | 6,87 | 8,08 | 0,50 | - | - |
| khp-lin-aug @ridge | 16,72 | 11,59 | 8,80 | 13,83 | 11,59 | 8,80 | 0,67 | - | - |

### GEC y fuera de GEC con referencias (126 252 comunes)

**GEC**

| base | `rmse_pond` v | `rmse_pond` t | `rmse_pond` r | `rmse` v | `rmse` t | `rmse` r | F1 v | F1 t | F1 r |
|---|---|---|---|---|---|---|---|---|---|
| khp-mlp | 39,69 | 27,92 | 26,19 | 34,95 | 32,75 | 30,29 | 0,56 | 0,54 | 0,50 |
| khp-mlp-aug | 38,29 | 27,65 | 25,66 | 35,90 | 31,09 | 29,22 | 0,60 | 0,55 | 0,49 |
| khp-lin | 39,92 | 31,83 | 31,98 | 37,50 | 34,11 | 33,87 | 0,58 | 0,52 | 0,50 |
| khp-lin-aug | 38,29 | 29,50 | 30,62 | 35,03 | 31,44 | 31,37 | 0,60 | 0,55 | 0,51 |
| koop-mlp-cal | 51,69 | 31,97 | 25,99 | 26,34 | 22,39 | 19,89 | 0,72 | 0,64 | 0,67 |
| DMDc meteo + calendario | 44,64 | 28,77 | 25,51 | 23,88 | 19,90 | 19,37 | 0,79 | 0,65 | 0,64 |
| DMDc meteo | 44,85 | 28,81 | 25,56 | 23,94 | 19,90 | 19,42 | 0,80 | 0,66 | 0,70 |
| AE MLP β0 | 49,16 | 30,55 | 27,31 | 25,76 | 21,03 | 20,56 | 0,77 | 0,70 | 0,70 |
| persistencia | 42,71 | 29,38 | 28,06 | 29,51 | 24,57 | 23,94 | 0,69 | 0,61 | 0,67 |
| LightGBM B | 49,91 | 27,84 | 25,22 | 32,55 | 24,03 | 21,67 | 0,59 | 0,68 | 0,69 |

**Fuera de GEC**

| base | `rmse_pond` v | `rmse_pond` t | `rmse_pond` r | `rmse` v | `rmse` t | `rmse` r | F1 v | F1 t | F1 r |
|---|---|---|---|---|---|---|---|---|---|
| khp-mlp | 16,05 | 10,35 | 16,19 | 14,65 | 10,35 | 16,19 | 0,22 | 0,00 | - |
| khp-mlp-aug | 18,97 | 13,15 | 19,54 | 18,66 | 13,15 | 19,54 | 0,29 | 0,00 | - |
| khp-lin | 18,72 | 14,69 | 16,60 | 17,86 | 14,69 | 16,60 | 0,40 | 0,00 | - |
| khp-lin-aug | 19,05 | 15,36 | 13,89 | 18,66 | 15,36 | 13,89 | 0,27 | 0,00 | - |
| koop-mlp-cal | 10,54 | 6,08 | 6,73 | 6,70 | 6,08 | 6,73 | 0,80 | - | - |
| DMDc meteo + calendario | 11,23 | 6,43 | 7,63 | 7,78 | 6,43 | 7,63 | 1,00 | - | - |
| DMDc meteo | 10,83 | 6,68 | 7,81 | 8,12 | 6,68 | 7,81 | 0,75 | - | - |
| AE MLP β0 | 11,81 | 6,06 | 6,99 | 7,58 | 6,06 | 6,99 | 0,57 | - | - |
| persistencia | 11,20 | 6,07 | 7,46 | 7,56 | 6,07 | 7,46 | 0,67 | - | - |
| LightGBM B | 10,34 | 6,00 | 6,90 | 7,62 | 6,00 | 6,90 | 0,00 | - | - |

### Clasificación del `ICAP_zona` (por día, `test`, horas comunes 126 252)

| base | tp | fn | fp | tn | accuracy | recall | precision | F1 |
|---|---|---|---|---|---|---|---|---|
| khp-mlp | 29 | 0 | 52 | 103 | 0,72 | 1,00 | 0,36 | 0,53 |
| khp-mlp-aug | 29 | 0 | 48 | 107 | 0,74 | 1,00 | 0,38 | 0,55 |
| khp-lin | 28 | 1 | 53 | 102 | 0,71 | 0,97 | 0,35 | 0,51 |
| khp-lin-aug | 29 | 0 | 49 | 106 | 0,73 | 1,00 | 0,37 | 0,54 |
| koop-mlp-cal | 18 | 11 | 9 | 146 | 0,89 | 0,62 | 0,67 | 0,64 |
| DMDc meteo + calendario | 20 | 9 | 13 | 142 | 0,88 | 0,69 | 0,61 | 0,65 |
| DMDc meteo | 20 | 9 | 12 | 143 | 0,89 | 0,69 | 0,62 | 0,66 |
| AE MLP β0 | 21 | 8 | 10 | 145 | 0,90 | 0,72 | 0,68 | 0,70 |
| persistencia | 18 | 11 | 12 | 143 | 0,88 | 0,62 | 0,60 | 0,61 |
| LightGBM B | 27 | 2 | 24 | 131 | 0,86 | 0,93 | 0,53 | 0,68 |

### Picos (`test`; media de las 3 series PM2.5 con picos; horas comunes 126 252)

| base | `rmse_picos` | `sesgo_picos` |
|---|---|---|
| khp-mlp | 26,79 | 12,24 |
| khp-mlp-aug | 25,63 | 8,22 |
| khp-lin | 29,04 | 6,52 |
| khp-lin-aug | 26,31 | 4,68 |
| koop-mlp-cal | 33,04 | -19,94 |
| DMDc meteo + calendario | 27,84 | -19,71 |
| DMDc meteo | 28,10 | -20,08 |
| AE MLP β0 | 30,74 | -21,03 |
| persistencia | 31,56 | -13,99 |
| LightGBM B | 27,06 | -0,47 |

### Las 5 preguntas (análisis sobre las 8 campañas)

1. **¿ρ alto porque el latente casi no se mueve?** Búsqueda: `quieto`/`den_lin` mediana 0,014 en `valid` y 0,030 en `test` (k = 1: 0,0012; k = 24: 0,017); ρ mediana 1,30 en `valid` (0,74–5,97) y 1,16 en `test` (0,39–4,81). Reajuste: `quieto`/`den_lin` 0,011 `valid` / 0,021 `test`; ρ 1,28 / 1,37.
2. **¿El decoder compensaba?** Mediana `rmse_red` / `rmse_din` (valid): MLP 34,6 / 36,2 (razón 0,99; `din` > `red` en 52 %), lineal 42,4 / 52,7 (razón 0,79; 92 %); en `test` 29,1 / 36,8. El error de dinámica pesa más con decoder lineal y en `test`.
3. **¿Baja `L_lin`?** Búsqueda: `lin` mediana 1,20 → 0,015 (razón 0,0099); `num_lin` 2 036 → 944; `den_lin` 1 575 → 45 730 (razón mediana por corrida 41,8×). Reajuste: `lin` 1,61 → 0,020 (0,0125); `num_lin` 2 158 → 1 459; `den_lin` 1 348 → 35 950 (35,9×).
4. **¿ρ cambia por mes?** Reajuste, `valid`: GEC mediana 1,18 (0,79–1,91) frente a fuera 1,48 (0,76–4,29); por mes de 0,92 (2025-06) a 2,01 (2025-12). `test`: 1,14 GEC y 1,50 fuera.
5. **¿`L_lin` había convergido?** Pendiente de las últimas 15 épocas: mediana −1,71e-4 en búsqueda (rango −5,99e-4 a −4,2e-5) y −3,26e-4 en reajuste. Cambios medianos de `lin` entre cortes en búsqueda: 15→30 −0,0161, 30→45 −0,0058, 45→60 −0,0026; en reajuste −0,0397, −0,0159 y −0,0052. Sigue bajando al corte 60.
6. **Semilla 0 búsqueda frente a reajuste (informativo):** dif. máx. en `test` 0,0063 µg/m³ (lin), 0,0010 (mlp), 0,00047 (lin-aug) y 0,00017 (mlp-aug).

### Efecto de cada hiperparámetro (promedio por nivel sobre 96 candidatos de las 4 búsquedas)

| hiperparámetro | nivel | `n` | `valid_rmse_pond` | `valid_f1` | `test_rmse_pond` | `test_f1` |
|---|---|---|---|---|---|---|
| `w_lin_factor` | 1 | 32 | 29,299 | 0,49355 | 31,879 | 0,49739 |
| `w_lin_factor` | 5 | 32 | 30,385 | 0,49211 | 34,457 | 0,49671 |
| `w_lin_factor` | 20 | 32 | 32,859 | 0,49600 | 38,393 | 0,49220 |
| `param_r` | exp | 48 | 30,891 | 0,49287 | 34,955 | 0,49734 |
| `param_r` | sigmoide | 48 | 30,805 | 0,49491 | 34,864 | 0,49353 |
| decoder | MLP | 48 | 28,129 | 0,50171 | 28,460 | 0,52990 |
| decoder | lineal | 48 | 33,566 | 0,48606 | 41,360 | 0,46097 |
| aumentado | no | 48 | 30,372 | 0,49149 | 37,307 | 0,48503 |
| aumentado | sí | 48 | 31,323 | 0,49628 | 32,513 | 0,50583 |

  - `valid_*` = `puntaje`/F1 de las 12 ventanas; `test_*` = 1 semilla y solo describe.

### Lectura por nivel (D60, `test` y horas comunes)

- **Nivel 1, contra `@pre` y `@ridge` (134 070 comunes):** ninguna mejora contra su `@pre`. Las MLP aprendidas bajan `rmse_pond` frente al `@pre` (mlp 23,49 contra 25,13, −6,5 %; mlp-aug 23,79 contra 25,40, −6,4 %) pero pierden F1 (−0,144 y −0,131 > 0,03); las lineales quedan peor en `rmse_pond` (+12,8 % y +9,6 %) y en F1 (−0,144 y −0,135). Contra `@ridge`, las MLP mejoran por F1 (+0,232 mlp, +0,497 mlp-aug) junto con `rmse_pond` (−37,1 % / −41,7 %); las lineales bajan `rmse_pond` (−6,0 % / −8,8 %) pero pierden F1 (−0,089 / −0,137 > 0,03).
- **Nivel 2, contra `koop-mlp-cal`, DMDc meteo + calendario y AE MLP β0 (126 252 comunes):** ninguna mejora. Las MLP bajan `rmse_pond` frente a los tres (mlp −14,2 % / −4,8 % / −10,3 %; mlp-aug −12,9 % / −3,4 % / −9,0 %) pero pierden F1 (0,53/0,55 contra 0,64/0,65/0,70: −0,10 a −0,17 > 0,03). lin queda peor en `rmse_pond` que los tres; lin-aug solo mejora 2,1 % a `koop-mlp-cal` y pierde F1. Frente a la persistencia, las MLP también bajan `rmse_pond` y pierden F1 > 0,03; LightGBM B lidera `rmse_pond` (23,58) y queda cerca en F1 (0,68).
- **Nivel 3, picos contra DMDc y LightGBM B:** en `rmse_picos` las 4 mejoran al DMDc (25,6–29,0 contra 27,8/28,1), pero las 4 sobreestiman (`sesgo_picos` +4,7 a +12,2) frente a LightGBM B (−0,5) y al DMDc (−19,7 / −20,1), que subestiman; `lin` queda además peor que LightGBM B en `rmse_picos` (29,0 contra 27,1). No se cumple la regla de mejora en picos.

### Hallazgos

- `HALLAZGO:` el latente se mueve poco (`quieto`/`den_lin` mediana 1,4 % en `valid` y 3,0 % en `test` en búsqueda) y ρ queda > 1 (mediana 1,30 `valid`, 1,16 `test`; rango 0,39–5,97): la dinámica lineal no supera al latente quieto.
- `HALLAZGO:` con decoder lineal el error de dinámica supera al de red en 92 % de las filas (`rmse_red`/`rmse_din` mediana 0,79 en `valid`; 42,4/52,7 µg/m³); con MLP la mediana es 0,99 (34,6/36,2) y `din` > `red` en 52 %. En `test` la mediana global es 29,1/36,8.
- `HALLAZGO:` `L_lin` mediana baja de 1,20 a 0,015 en búsqueda y de 1,61 a 0,020 en reajuste; `num_lin` baja 53 % / 32 % mientras `den_lin` sube 29× / 27× en la mediana (1 575→45 730 y 1 348→35 950; razón mediana por corrida 42× / 36×).
- `HALLAZGO:` ρ mediana por mes en reajuste `valid` va de 0,92 (2025-06) a 2,01 (2025-12); fuera de GEC 1,48 (0,76–4,29) frente a GEC 1,18 (0,79–1,91); en `test` 1,14 GEC y 1,50 fuera.
- `HALLAZGO:` `L_lin` no converge a 60 épocas: pendiente mediana −1,71e-4 en búsqueda y −3,26e-4 en reajuste; el cambio mediano en las últimas 15 épocas es −0,0026 (búsqueda) y −0,0052 (reajuste).
- `HALLAZGO:` el decoder MLP mejora al lineal en `valid` (28,13 contra 33,57 de `rmse_pond`; F1 0,502 contra 0,486) y en `test` (28,46 contra 41,36; F1 0,530 contra 0,461). `w_lin` ×1 es mejor en `rmse_pond` que ×20 en `valid` (29,30 contra 32,86) y `test` (31,88 contra 38,39) con F1 casi plano; `param_r` y `aumentado` mueven poco (`param_r` test 34,96/34,86; `aumentado` sube `valid` 30,37→31,32 y baja `test` 37,31→32,51).
- `HALLAZGO:` en `test` las 4 aprendidas tienen recall del `ICAP_zona` de 0,97–1,00 y precision 0,35–0,38 (F1 0,51–0,55; tp 28–29, fp 48–53, fn 0–1); su `@pre` tiene F1 0,68–0,69 (fp 12–14, fn 9–10) y LightGBM B 0,68.
- `HALLAZGO:` fuera de GEC en `test` el `rmse_pond` de las 4 es 10,4–15,4 frente a 6,0–6,7 de DMDc/AE/LightGBM (y 5,9–6,9 de su `@pre`); en GEC es 27,7–31,8 frente a 27,8–28,8 del DMDc/LightGBM (salvo lin 31,8).
- `HALLAZGO:` las 4 sobreestiman los picos en `test` (`sesgo_picos` +4,7 a +12,2, `rmse_picos` 25,6–29,0) frente a LightGBM B (−0,5; 27,1) y al DMDc (−19,7/−20,1; 27,8/28,1) que subestiman.
- `HALLAZGO:` en `test` las 4 mejoran al `@ridge` en `rmse_pond` (6–42 %), pero solo las MLP mejoran por F1; frente a su `@pre` las MLP bajan `rmse_pond` 6,4–6,5 % y pierden F1 0,13–0,14, y las lineales quedan peor en ambas.
- **Decisión / siguiente paso:** el change cierra como comparativo. Ninguno de los 3 niveles de D60 cumple la regla de mejora: las 4 campañas quedan atrás de su `@pre` en F1 y de las referencias del nivel 2 en F1 (aunque las MLP bajan `rmse_pond`), y en picos sobreestiman. Criterio de cierre: prueba corta sin paradas y descartada, 8 campañas `COMPLETA` dentro de `max_runtime_s` (3 de reajuste sobre su cota en ≤ 3,8 %, todas ≤ 10 h), `verificacion.json` sin faltantes en las 8, 120 redes por reajuste, la media de las 3 semillas de `khp-mlp-aug-aj` reproduce su corte en `test` con dif. máx. 1,3e-4 µg/m³, y `make test` y `make test-real` en verde. `dashboard-koopman` sigue pendiente y no se toca.

## 2026-12-15 — koopman-hp-sp: búsqueda sin ponderación de `L_pred` con 3 semillas

- **Hipótesis:** la ponderación de `L_pred` (`w = 1 + max(0, y − umbral)`) empuja la predicción hacia arriba y explica el exceso de falsos positivos del `ICAP_zona` y el sesgo positivo de picos de `koopman-hp` (48–53 fp en `test`, +4,7 a +12,2 µg/m³). Se prueba apagando la ponderación con `ponderar = false` (`L_pred` = media de `e²`), búsqueda con 3 semillas y ensamble por media, y análisis pareado frente a `khp-mlp` y `khp-mlp-aug` (D61).
- **Qué se probó:** 2 campañas de búsqueda `koopman_hp`, run `zona`, `ml.m5.2xlarge` on-demand: `khp-mlp-sp` (`aumentado = false`, `w_lin_base` 0,8542) y `khp-mlp-aug-sp` (`aumentado = true`, `w_lin_base` 1,1849). Params: `fase = busqueda`, `decoder = mlp`, `ponderar = false`, `factores_w_lin = [0.2, 1, 5]`, `params_r = ["sigmoide"]`, `semillas_busqueda = [0, 1, 2]`, cortes 15/30/45/60, 12 ventanas de búsqueda (~220 días) + test. 3 combos × 4 cortes = 12 candidatos por campaña; 117 entrenamientos de 60 épocas y 39 precalentados por campaña. Sin reajuste. Análisis en `data/comparacion/koopman-hp-sp-pareado.md` y `data/comparacion/koopman-hp-sp-semisillas.md`.
- **Regla de lectura (D61, fijada antes de lanzar):** pareada con semilla 0, en ×1 y ×5, en los 4 cortes, sobre los días de búsqueda (~220) en filas comunes; se confirma si en ≥ 3 de los 4 cortes de cada factor `fp ≤ 20` y `sesgo_picos ≤ 0`. El sesgo medio y el corte elegido (ensamble de 3 semillas) se informan y no deciden; `khp-mlp-aug-sp` informa y no decide.

### Smoke local y flujo

Imagen `sinca-train:smoke`, `--cpus 8`: 2 casos (aumentado sí/no), 1 ventana (2023-07), 3 épocas, cortes reducidos, 2 combos (×0,2 y ×5) y 2 semillas. 173/187 s (≈ 6,2/6,7 s/época), 4 filas en `configs.json`, semillas -1/0/1, ensamble = media (dif. 0), JSON sin inf/NaN, `verificacion.json` `{"faltan": [], "vacios": []}`. Imagen `93bea5fec752` (digest `sha256:6a0a8be4…9393a`); lote `lote-20261214-2035` (concurrencia 2) `COMPLETA`.

### Cotas y tiempos reales

| campaña | cota búsqueda | tiempo real | `max_runtime_s` |
|---|---|---|---|
| khp-mlp-sp-20261214-2035 | 6,37 h (22 932 s) | 22 896 s (−0,2 %) | 69 600 |
| khp-mlp-aug-sp-20261214-2036 | 6,69 h (24 102 s) | 24 256 s (+0,6 %) | 72 600 |

  - Cotas con los tiempos reales de `koopman-hp` y `cota_horas_hp` con 3 combos y 3 semillas; `max_runtime_s` = cota × 3 a múltiplo de 600. Gasto esperado ≈ 13,1 h de jobs (≈ 6,0 USD); máximo por topes 141 600 s (39,3 h, ≈ 18,1 USD). Importadas las 2: 2 874 filas en `metricas.parquet`, `configs.json` con 12 filas y `por_semilla` con 3, `verificacion.json` sin faltantes, `hp_predicciones` con semillas -1/0/1/2.

### Lectura de la regla (análisis 1)

Pareado con semilla 0 en ×1 y ×5, 4 cortes, filas comunes del par por ventana (`ICAP_zona` y métricas medias de las 6 series).

- **×1:** 4/4 cortes cumplen; c15 fp 14, sesgo_picos −32,44; c30 fp 12, −34,31; c45 fp 14, −33,30; c60 fp 12, −34,68 → cumple.
- **×5:** 4/4 cortes cumplen; c15 fp 10, sesgo_picos −35,61; c30 fp 11, −32,50; c45 fp 16, −31,96; c60 fp 16, −28,51 → cumple.

**Regla: se confirma.** Sesgo medio sin pesos entre −3,03 y +1,99 µg/m³ (×1 −0,60 a +0,19; ×5 −3,03 a +1,99) frente a 12,37–23,12 con pesos. `khp-mlp-aug-sp` informa y no decide.

### Corte elegido de cada campaña (ensamble de 3 semillas)

Solo informa; no decide. `test_*` describe test.

| campaña | combo | corte | tp | fp | fn | tn | dias | sesgo | sesgo_picos | rmse_pond | f1 | test_rmse_pond | test_f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| khp-mlp-sp-20261214-2035 | x5_sigmoide | 45 | 35 | 13 | 5 | 167 | 220 | 2,09 | −27,46 | 18,89 | 0,7955 | 27,55 | 0,5862 |
| khp-mlp-aug-sp-20261214-2036 | x5_sigmoide | 60 | 36 | 10 | 4 | 170 | 220 | 0,3613 | −32,55 | 19,34 | 0,8372 | 27,94 | 0,6154 |

### Análisis 1: pareado sin pesos frente a con pesos

**Corte 15**

| aumentado | factor | pesos | campaña | tp | fp | fn | tn | dias | sesgo | sesgo_picos | rmse_pond | f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no | 1 | sin | khp-mlp-sp | 31 | 14 | 9 | 166 | 220 | −0,5971 | −32,44 | 20,18 | 0,7294 |
| no | 1 | con | khp-mlp | 40 | 81 | 0 | 99 | 220 | 23,12 | 20,69 | 29,94 | 0,4969 |
| no | 5 | sin | khp-mlp-sp | 15 | 10 | 25 | 170 | 220 | −3,034 | −35,61 | 22,38 | 0,4615 |
| no | 5 | con | khp-mlp | 40 | 87 | 0 | 93 | 220 | 20,86 | 17,80 | 30,70 | 0,4790 |
| sí | 1 | sin | khp-mlp-aug-sp | 34 | 13 | 6 | 167 | 220 | 0,3662 | −31,61 | 19,70 | 0,7816 |
| sí | 1 | con | khp-mlp-aug | 39 | 59 | 1 | 121 | 220 | 21,21 | 11,86 | 28,43 | 0,5652 |
| sí | 5 | sin | khp-mlp-aug-sp | 21 | 7 | 19 | 173 | 220 | −1,413 | −33,82 | 20,96 | 0,6176 |
| sí | 5 | con | khp-mlp-aug | 40 | 61 | 0 | 119 | 220 | 21,17 | 8,843 | 26,66 | 0,5674 |

**Corte 30**

| aumentado | factor | pesos | campaña | tp | fp | fn | tn | dias | sesgo | sesgo_picos | rmse_pond | f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no | 1 | sin | khp-mlp-sp | 32 | 12 | 8 | 168 | 220 | 0,1854 | −34,31 | 21,12 | 0,7619 |
| no | 1 | con | khp-mlp | 40 | 97 | 0 | 83 | 220 | 18,26 | 5,747 | 28,46 | 0,4520 |
| no | 5 | sin | khp-mlp-sp | 33 | 11 | 7 | 169 | 220 | 0,1425 | −32,50 | 20,10 | 0,7857 |
| no | 5 | con | khp-mlp | 40 | 94 | 0 | 86 | 220 | 19,12 | 4,299 | 28,89 | 0,4598 |
| sí | 1 | sin | khp-mlp-aug-sp | 34 | 13 | 6 | 167 | 220 | 0,5004 | −29,58 | 20,07 | 0,7816 |
| sí | 1 | con | khp-mlp-aug | 38 | 75 | 2 | 105 | 220 | 15,12 | 3,098 | 27,20 | 0,4967 |
| sí | 5 | sin | khp-mlp-aug-sp | 33 | 8 | 7 | 172 | 220 | 0,6578 | −34,21 | 20,48 | 0,8148 |
| sí | 5 | con | khp-mlp-aug | 39 | 96 | 1 | 84 | 220 | 16,00 | 0,2270 | 27,81 | 0,4457 |

**Corte 45**

| aumentado | factor | pesos | campaña | tp | fp | fn | tn | dias | sesgo | sesgo_picos | rmse_pond | f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no | 1 | sin | khp-mlp-sp | 33 | 14 | 7 | 166 | 220 | 0,0676 | −33,30 | 20,78 | 0,7586 |
| no | 1 | con | khp-mlp | 40 | 81 | 0 | 99 | 220 | 15,28 | 0,5428 | 26,91 | 0,4969 |
| no | 5 | sin | khp-mlp-sp | 36 | 16 | 4 | 164 | 220 | 1,939 | −31,96 | 20,89 | 0,7826 |
| no | 5 | con | khp-mlp | 40 | 99 | 0 | 81 | 220 | 20,73 | 5,394 | 28,74 | 0,4469 |
| sí | 1 | sin | khp-mlp-aug-sp | 35 | 16 | 5 | 164 | 220 | 1,366 | −28,03 | 20,00 | 0,7692 |
| sí | 1 | con | khp-mlp-aug | 39 | 67 | 1 | 113 | 220 | 16,87 | 3,952 | 24,59 | 0,5342 |
| sí | 5 | sin | khp-mlp-aug-sp | 33 | 12 | 7 | 168 | 220 | 0,9783 | −30,92 | 20,17 | 0,7765 |
| sí | 5 | con | khp-mlp-aug | 40 | 53 | 0 | 127 | 220 | 14,86 | −3,602 | 24,11 | 0,6015 |

**Corte 60**

| aumentado | factor | pesos | campaña | tp | fp | fn | tn | dias | sesgo | sesgo_picos | rmse_pond | f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| no | 1 | sin | khp-mlp-sp | 32 | 12 | 8 | 168 | 220 | −0,8377 | −34,68 | 21,57 | 0,7619 |
| no | 1 | con | khp-mlp | 40 | 68 | 0 | 112 | 220 | 12,37 | 4,618 | 25,47 | 0,5405 |
| no | 5 | sin | khp-mlp-sp | 33 | 16 | 7 | 164 | 220 | 1,993 | −28,51 | 21,07 | 0,7416 |
| no | 5 | con | khp-mlp | 40 | 84 | 0 | 96 | 220 | 13,50 | 2,164 | 25,40 | 0,4878 |
| sí | 1 | sin | khp-mlp-aug-sp | 36 | 22 | 4 | 158 | 220 | 1,795 | −25,53 | 20,78 | 0,7347 |
| sí | 1 | con | khp-mlp-aug | 40 | 78 | 0 | 102 | 220 | 14,85 | 4,117 | 24,62 | 0,5063 |
| sí | 5 | sin | khp-mlp-aug-sp | 34 | 11 | 6 | 169 | 220 | −0,1719 | −32,72 | 20,14 | 0,8000 |
| sí | 5 | con | khp-mlp-aug | 39 | 75 | 1 | 105 | 220 | 19,94 | 8,953 | 32,39 | 0,5065 |

### Análisis 2: aumentado y `w_lin` con 3 semillas (media [rango])

12 ventanas de búsqueda (~220 días), `ICAP_zona` y métricas medias de las 6 series; filas comunes de los 12 candidatos por ventana y semilla. Media y rango entre semillas 0, 1 y 2.

| aumentado | factor | corte | tp | fp | fn | tn | sesgo | sesgo_picos | rmse_pond | f1 |
|---|---|---|---|---|---|---|---|---|---|---|
| no | x0.2 | 15 | 32,67 [1] | 12,67 [3] | 7,33 [1] | 167,3 [3] | 0,3833 [1,494] | −31,87 [9,841] | 20,29 [0,6546] | 0,7657 [0,0125] |
| no | x0.2 | 30 | 31,00 [4] | 14,33 [8] | 9,00 [4] | 165,7 [8] | 0,3249 [1,778] | −34,35 [2,414] | 20,34 [1,138] | 0,7268 [0,0133] |
| no | x0.2 | 45 | 32,67 [4] | 16,33 [7] | 7,33 [4] | 163,7 [7] | −0,0724 [1,844] | −33,56 [5,877] | 20,49 [1,051] | 0,7343 [0,0584] |
| no | x0.2 | 60 | 31,33 [4] | 15,67 [14] | 8,67 [4] | 164,3 [14] | 0,3686 [1,455] | −33,19 [6,645] | 20,44 [0,9685] | 0,7246 [0,1687] |
| no | x1 | 15 | 33,00 [3] | 12,67 [4] | 7,00 [3] | 167,3 [4] | 0,2705 [1,511] | −30,36 [4,909] | 20,18 [0,5276] | 0,7706 [0,0801] |
| no | x1 | 30 | 33,33 [2] | 15,00 [6] | 6,67 [2] | 165,0 [6] | 0,8251 [1,498] | −32,90 [4,042] | 21,10 [1,704] | 0,7550 [0,0249] |
| no | x1 | 45 | 33,33 [3] | 14,67 [8] | 6,67 [3] | 165,3 [8] | 0,7642 [1,718] | −31,39 [4,584] | 20,08 [1,276] | 0,7581 [0,0264] |
| no | x1 | 60 | 31,67 [7] | 13,33 [6] | 8,33 [7] | 166,7 [6] | −0,0800 [1,437] | −34,22 [0,9032] | 21,13 [1,189] | 0,7439 [0,0530] |
| no | x5 | 15 | 27,00 [20] | 13,00 [5] | 13,00 [20] | 167,0 [5] | 0,5257 [5,826] | −28,86 [13,09] | 20,68 [2,622] | 0,6563 [0,325] |
| no | x5 | 30 | 31,00 [10] | 12,33 [3] | 9,00 [10] | 167,7 [3] | −0,0743 [1,478] | −33,13 [5,260] | 20,29 [0,8771] | 0,7411 [0,1717] |
| no | x5 | 45 | 33,00 [6] | 20,67 [10] | 7,00 [6] | 159,3 [10] | 2,09 [0,8227] | −27,46 [10,93] | 19,99 [1,659] | 0,7058 [0,1576] |
| no | x5 | 60 | 34,67 [3] | 18,00 [3] | 5,33 [3] | 162,0 [3] | 1,857 [1,608] | −29,44 [1,790] | 20,32 [1,693] | 0,7480 [0,0163] |
| sí | x0.2 | 15 | 31,33 [6] | 12,33 [7] | 8,67 [6] | 167,7 [7] | −0,2512 [0,7953] | −32,49 [1,829] | 19,82 [1,182] | 0,7484 [0,0635] |
| sí | x0.2 | 30 | 32,67 [5] | 10,00 [5] | 7,33 [5] | 170,0 [5] | −0,2385 [0,6255] | −33,44 [5,271] | 19,70 [2,227] | 0,7899 [0,0357] |
| sí | x0.2 | 45 | 32,67 [4] | 13,67 [1] | 7,33 [4] | 166,3 [1] | 0,0463 [0,8076] | −32,33 [2,372] | 19,81 [0,892] | 0,7561 [0,0498] |
| sí | x0.2 | 60 | 32,67 [2] | 12,33 [5] | 7,33 [2] | 167,7 [5] | −0,2937 [0,9953] | −32,52 [2,058] | 20,04 [1,618] | 0,7690 [0,0459] |
| sí | x1 | 15 | 32,00 [3] | 13,00 [4] | 8,00 [3] | 167,0 [4] | 0,0307 [1,861] | −32,18 [3,266] | 19,94 [0,8454] | 0,7529 [0,0607] |
| sí | x1 | 30 | 32,67 [3] | 12,33 [4] | 7,33 [3] | 167,7 [4] | 0,6381 [0,512] | −30,59 [2,453] | 20,09 [1,191] | 0,7687 [0,0658] |
| sí | x1 | 45 | 32,33 [5] | 12,33 [8] | 7,67 [5] | 167,7 [8] | −0,6145 [3,120] | −32,39 [7,539] | 20,51 [1,386] | 0,7640 [0,0771] |
| sí | x1 | 60 | 33,33 [6] | 14,67 [13] | 6,67 [6] | 165,3 [13] | 0,3588 [2,580] | −31,43 [9,982] | 20,44 [1,050] | 0,7586 [0,0469] |
| sí | x5 | 15 | 29,67 [14] | 7,67 [1] | 10,33 [14] | 172,3 [1] | −0,3774 [2,775] | −32,90 [11,54] | 20,56 [1,931] | 0,7586 [0,2257] |
| sí | x5 | 30 | 31,67 [4] | 9,67 [4] | 8,33 [4] | 170,3 [4] | 0,0561 [1,466] | −34,35 [1,589] | 20,88 [1,102] | 0,7786 [0,0988] |
| sí | x5 | 45 | 31,33 [3] | 16,00 [8] | 8,67 [3] | 164,0 [8] | 0,4615 [1,041] | −32,34 [3,900] | 20,71 [1,142] | 0,7186 [0,1098] |
| sí | x5 | 60 | 34,33 [5] | 13,67 [4] | 5,67 [5] | 166,3 [4] | 0,3613 [2,830] | −32,55 [10,81] | 20,17 [2,299] | 0,7800 [0,0687] |

### Hallazgos

- `HALLAZGO:` la regla D61 se confirma en ×1 y ×5 (4/4 cortes cada uno): `fp` 10–16 y `sesgo_picos` −35,61 a −28,51 sin pesos, frente a `fp` 53–99 y `sesgo_picos` −3,60 a +20,69 con pesos. `rmse_pond` sin pesos 19,99–22,38 frente a 24,11–32,39 con pesos; F1 0,4615–0,8148 frente a 0,4457–0,6015.
- `HALLAZGO:` el sesgo medio sin pesos queda entre −3,03 y +1,99 µg/m³ (×1 −0,60 a +0,19; ×5 −3,03 a +1,99) frente a 12,37–23,12 con pesos.
- `HALLAZGO:` con 3 semillas (análisis 2) `rmse_pond` medio por (aumentado, factor, corte) va de 19,70 a 21,13 y F1 medio de 0,6563 a 0,7899; `sesgo_picos` medio entre −34,35 y −27,46; el rango entre semillas llega a 2,622 de `rmse_pond` (×5 sin aug c15) y 0,325 de F1 (×5 sin aug c15).
- `HALLAZGO:` corte elegido (ensamble): `khp-mlp-sp` c45 ×5 sigmoide (`rmse_pond` 18,89, F1 0,7955, `sesgo_picos` −27,46; test 27,55 / 0,5862); `khp-mlp-aug-sp` c60 ×5 sigmoide (`rmse_pond` 19,34, F1 0,8372, `sesgo_picos` −32,55; test 27,94 / 0,6154).
- `HALLAZGO:` tiempos reales: mlp 22 896 s ≤ cota 22 932 s y max 69 600 s; mlp-aug 24 256 s (+0,6 %) sobre cota 24 102 s y ≤ max 72 600 s.
- **Decisión / siguiente paso:** la regla D61 se confirma; el change cumple el criterio de cierre (regresión con defaults, pérdida sin ponderación = media de `e²`, smoke sin faltantes, 2 campañas `COMPLETA` dentro de `max_runtime_s`, importadas con `configs.json` de 12 filas, `por_semilla` 3 y `verificacion.json` sin faltantes, análisis en `data/comparacion/koopman-hp-sp-*.md` con la lectura de la regla, y `make test` y `make test-real` en verde). Cierre con orden del operador; D61 se completa con este resultado.

---

## 2026-12-15 - rho-dmdc: ρ del DMDc para decidir la línea Koopman

- **Hipótesis:** si un modelo lineal simple (DMDc, D38/D46) también pierde contra "quieto" en horizontes de 4 a 24 h (ρ ≥ 1), el problema es del estado o del horizonte y no de Koopman; se mide ρ del DMDc ya ajustado y se decide con D62, fijada antes de correr.
- **Qué se probó:** 2 campañas DMDc ya ajustadas, local, sin AWS ni campañas: `dmda-meteo-cal-sin-pesos-20261205-1959` (decide) y `dmda-meteo-sin-pesos-20261205-1958` (informa). `scripts/rho_dmdc.py` lee `zona/operadores.npz` (`K`, `U`, `B`) y `zona/params.json` de cada campaña, arma las ventanas con el código del job (`zona_frame.load`, `zona_frame.ventana_data`, `dmdc.states_in`, `dmd.state_mask`; meteo de test desde `meteo_test.parquet`), avanza k = 1, 4, 8, 12, 16, 20, 24 con control y mide `num = ‖x̂_{t+k} − x_{t+k}‖²` y `quieto = ‖x_t − x_{t+k}‖²` en estado completo y en el bloque MP (6 primeras columnas), por ventana, tramo (`valid` en las 36 ventanas, 35 con filas, `valid_busqueda` en las 12 de `ventanas_busqueda(3)` y `test` en la 37.ª) y zona (GEC / fuera por la hora local de `t`). Tabla completa en `data/comparacion/rho-dmdc.md` y sumas por celda en `data/comparacion/rho-dmdc.parquet`. Sin NaN fuera de celdas sin filas; `n` por celda: valid 77-736 por ventana y 181-717 por zona GEC, test 3083-3230.
- **Ventanas valid con filas:** 35 de 36; `2023-01` queda fuera porque Las Encinas no tiene datos desde fines de dic-2022 hasta ~20-ene-2023 y el estado pide 144 h.
- **Regla D62 (fijada antes de correr):** decide `dmda-meteo-cal-sin-pesos`, versión bloque MP, k ∈ {4, 8, 12, 16, 20, 24}, GEC y fuera juntos en test y mediana entre las ventanas valid con filas en valid. `M_test = 0,6806`, `M_valid = 0,7161`. Veredicto: **Koopman sigue**. El estado completo, GEC / fuera, la otra campaña y `khp-mlp-sp` informan y no deciden.

### Resultados del bloque MP (decide)

#### `dmda-meteo-cal-sin-pesos-20261205-1959` (decide)

| tramo | zona | k=1 | k=4 | k=8 | k=12 | k=16 | k=20 | k=24 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| valid | juntos | 0,9483 | 0,7406 | 0,6860 | 0,6896 | 0,6996 | 0,7325 | 0,8317 |
| valid | gec | 0,9140 | 0,7132 | 0,6563 | 0,6658 | 0,6558 | 0,7148 | 0,8075 |
| valid | fuera | 0,9821 | 0,8353 | 0,7750 | 0,7356 | 0,7355 | 0,8080 | 0,8970 |
| valid_busqueda | juntos | 0,9214 | 0,7309 | 0,6816 | 0,6521 | 0,7008 | 0,7266 | 0,8340 |
| valid_busqueda | gec | 0,9023 | 0,7168 | 0,6582 | 0,6737 | 0,6614 | 0,7148 | 0,8150 |
| valid_busqueda | fuera | 0,9527 | 0,7726 | 0,6951 | 0,6491 | 0,7202 | 0,7670 | 0,8600 |
| test | juntos | 0,8952 | 0,7023 | 0,6380 | 0,6428 | 0,6590 | 0,7281 | 0,8229 |
| test | gec | 0,8896 | 0,6936 | 0,6286 | 0,6335 | 0,6518 | 0,7233 | 0,8175 |
| test | fuera | 0,9511 | 0,8281 | 0,7864 | 0,7897 | 0,7695 | 0,7971 | 0,8983 |

#### `dmda-meteo-sin-pesos-20261205-1958` (informa)

| tramo | zona | k=1 | k=4 | k=8 | k=12 | k=16 | k=20 | k=24 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| valid | juntos | 0,9464 | 0,7634 | 0,6887 | 0,6842 | 0,7008 | 0,7330 | 0,8169 |
| valid | gec | 0,9104 | 0,7099 | 0,6515 | 0,6593 | 0,6534 | 0,7053 | 0,7988 |
| valid | fuera | 0,9767 | 0,8463 | 0,7699 | 0,7262 | 0,7356 | 0,8045 | 0,9041 |
| valid_busqueda | juntos | 0,9223 | 0,7354 | 0,6868 | 0,6664 | 0,7046 | 0,7277 | 0,8026 |
| valid_busqueda | gec | 0,8956 | 0,7123 | 0,6539 | 0,6664 | 0,6535 | 0,7024 | 0,7928 |
| valid_busqueda | fuera | 0,9481 | 0,7789 | 0,6941 | 0,6687 | 0,7202 | 0,7985 | 0,9028 |
| test | juntos | 0,8922 | 0,7022 | 0,6401 | 0,6458 | 0,6621 | 0,7315 | 0,8268 |
| test | gec | 0,8872 | 0,6940 | 0,6309 | 0,6363 | 0,6543 | 0,7256 | 0,8201 |
| test | fuera | 0,9426 | 0,8205 | 0,7847 | 0,7959 | 0,7825 | 0,8145 | 0,9218 |

### Estado completo (informa)

#### `dmda-meteo-cal-sin-pesos-20261205-1959`

| tramo | zona | k=1 | k=4 | k=8 | k=12 | k=16 | k=20 | k=24 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| valid | juntos | 0,4475 | 0,3662 | 0,3688 | 0,3887 | 0,4230 | 0,5006 | 0,6249 |
| valid | gec | 0,3488 | 0,3597 | 0,3808 | 0,4131 | 0,4352 | 0,4983 | 0,5829 |
| valid | fuera | 0,4797 | 0,4038 | 0,3623 | 0,3635 | 0,4156 | 0,5190 | 0,7037 |
| valid_busqueda | juntos | 0,4160 | 0,3654 | 0,3700 | 0,3922 | 0,4257 | 0,4969 | 0,6250 |
| valid_busqueda | gec | 0,3552 | 0,3621 | 0,3749 | 0,4138 | 0,4340 | 0,4969 | 0,5832 |
| valid_busqueda | fuera | 0,4723 | 0,3975 | 0,3545 | 0,3556 | 0,4065 | 0,5116 | 0,7236 |
| test | juntos | 0,3932 | 0,3773 | 0,3793 | 0,4091 | 0,4399 | 0,5207 | 0,6154 |
| test | gec | 0,3718 | 0,3660 | 0,3756 | 0,4102 | 0,4377 | 0,5124 | 0,6005 |
| test | fuera | 0,5069 | 0,4404 | 0,3975 | 0,4042 | 0,4504 | 0,5652 | 0,7027 |

#### `dmda-meteo-sin-pesos-20261205-1958`

| tramo | zona | k=1 | k=4 | k=8 | k=12 | k=16 | k=20 | k=24 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| valid | juntos | 0,4171 | 0,3751 | 0,3768 | 0,4126 | 0,4491 | 0,5329 | 0,6529 |
| valid | gec | 0,3295 | 0,3477 | 0,3743 | 0,4075 | 0,4334 | 0,5005 | 0,5872 |
| valid | fuera | 0,4854 | 0,4149 | 0,4092 | 0,4130 | 0,4707 | 0,5672 | 0,7666 |
| valid_busqueda | juntos | 0,3959 | 0,3579 | 0,3695 | 0,4075 | 0,4322 | 0,5280 | 0,6456 |
| valid_busqueda | gec | 0,3358 | 0,3520 | 0,3695 | 0,4075 | 0,4301 | 0,5018 | 0,5876 |
| valid_busqueda | fuera | 0,4854 | 0,4183 | 0,3959 | 0,4030 | 0,4572 | 0,5662 | 0,7477 |
| test | juntos | 0,3717 | 0,3665 | 0,3767 | 0,4123 | 0,4433 | 0,5240 | 0,6212 |
| test | gec | 0,3528 | 0,3542 | 0,3681 | 0,4059 | 0,4349 | 0,5116 | 0,6036 |
| test | fuera | 0,4958 | 0,4600 | 0,4369 | 0,4534 | 0,5009 | 0,6133 | 0,7539 |

### Referencia `khp-mlp-sp` (latente, solo referencia)

Semilla 0, `variante = aprendida`, combo y corte de la elegida de `configs.json`; no entra en la regla.

| tramo | zona | k=1 | k=4 | k=8 | k=12 | k=16 | k=20 | k=24 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| valid_busqueda | juntos | 1,6653 | 1,2172 | 1,0193 | 0,9567 | 1,0051 | 1,0427 | 1,1149 |
| valid_busqueda | gec | 1,6192 | 1,1076 | 0,8648 | 0,7816 | 0,7828 | 0,7781 | 0,7898 |
| valid_busqueda | fuera | 2,3682 | 1,6016 | 1,2244 | 1,1069 | 1,1563 | 1,2838 | 1,5200 |
| test | juntos | 1,1313 | 0,7028 | 0,5349 | 0,5149 | 0,5249 | 0,5726 | 0,6049 |
| test | gec | 1,1086 | 0,6791 | 0,5108 | 0,4914 | 0,5029 | 0,5513 | 0,5841 |
| test | fuera | 1,6230 | 1,2616 | 1,1384 | 1,1386 | 1,1468 | 1,2495 | 1,4231 |

### Hallazgos

- `HALLAZGO:` DMDc, bloque MP: ρ < 1 en todo k; mejor entre 8 y 16 h; en k = 24, 0,83 valid y 0,82 test, con 6 de 35 ventanas en ρ ≥ 1.
- `HALLAZGO:` con y sin calendario, casi igual: `M_test` 0,681 y 0,682.
- `HALLAZGO:` `khp-mlp-sp` (latente, solo referencia), test: GEC 0,49-0,68 y fuera 1,14-1,42 en k ≥ 4; k = 1 > 1 en ambas zonas.

- **Decisión / siguiente paso:** la regla D62 da **Koopman sigue**: `M_test = 0,6806 < 1` y `M_valid = 0,7161 < 1` en `dmda-meteo-cal-sin-pesos`, bloque MP (k = 4, 8, 12, 16, 20, 24, GEC y fuera juntos). El estado completo, GEC / fuera, la otra campaña y `khp-mlp-sp` se informan y no deciden. Cierre con orden del operador; D62 se completa con este resultado.

---

## 2026-12-16 - koopman-hp-lin: `L_lin` centrada en la trayectoria de cada fila

- **Hipótesis:** `L_lin` divide por ‖z‖², y como el latente es grande y casi no se mueve en 24 h, la pérdida sale baja aunque la dinámica pierda contra "nada cambia" (ρ mediano 1,03 en `khp-mlp-sp`). Centrar `L_lin` en la trayectoria de cada fila (D63) debería hacer que el latente aprendido baje de ρ = 1.
- **Qué se probó:** 1 campaña de búsqueda `koopman_hp`, run `zona`, `ml.m5.2xlarge` on-demand: `khp-mlp-lc-20261215-2228`. Params iguales a `khp-mlp-sp` (`fase = busqueda`, `aumentado = false`, `decoder = mlp`, `ponderar = false`, `factores_w_lin = [0.2, 1, 5]`, `params_r = ["sigmoide"]`, `semillas_busqueda = [0, 1, 2]`, cortes 15/30/45/60, 12 ventanas de búsqueda + test) salvo `l_lin = "centrada"`, `w_lin_base` medido (0,4580) y `redes_busqueda = {ventanas: [2023-07, 2024-01, 2024-10, 2025-04, test], semillas: [0]}` (60 redes). 3 combos × 4 cortes = 12 candidatos; 117 entrenamientos y 39 precalentados. Sin reajuste. Análisis en `data/comparacion/koopman-hp-lin-analisis.md`, `...-regla.md` y `...-pareado.md`.
- **`w_lin_base` medido (local, semilla 0, MLP, E0 = 30):** 2023-07 0,4476; 2024-01 0,4682; 2024-10 0,5091; 2025-04 0,4477; mediana **0,4580** (0,54 × 0,854 de `khp-mlp`).
- **Smoke local:** 177,1 s (6,33 s/época), 8 redes de 5,00 MB, 4 filas en `configs.json`, 16 épocas de historial con `eps_lin` finito, `verificacion.json` sin faltantes, predicciones sin NaN/inf.
- **Cota y tiempo real:** cota 6,37 h (22 932 s, la de `khp-mlp-sp`), `max_runtime_s` 69 600 (cota × 3). Tiempo real `tiempo_s = facturable_s = 24 356 s` (+6,2 % sobre la cota, 35,0 % de `max_runtime_s`). Importada: 12 filas en `configs.json`, `por_semilla` de 3, 5 `hp_*`, `verificacion.json` sin faltantes, 60 `.pt` en `zona/redes/` (314,7 MB), `hp_predicciones` con semillas -1/0/1/2.
- **Regla D63 (fijada antes de lanzar):** en valid, con la elegida de cada campaña, ρ = √(Σ num / Σ quieto) de `hp_linealidad` (GEC y fuera juntos, k ∈ {4, 8, 12, 16, 20, 24}), mediana sobre k de la mediana entre las 12 ventanas y mediana de las 3 semillas; F1 y `rmse_pond` del ensamble de 3 semillas en filas comunes. Control `khp-mlp-sp` (×5 c45): ρ = 1,03 (1,03 / 1,09 / 0,98) -> cumple.
  - **Elegida `khp-mlp-lc`: x5 sigmoide c15**, ρ 0,3447 (s0 0,3447 / s1 0,3747 / s2 0,294), tp 36, fp 16, fn 4, tn 164, `rmse_pond` 19,20, F1 0,7826, `sesgo_picos` −29,85; test `rmse_pond` 25,51, F1 0,6269.
  - **Elegida `khp-mlp-sp`: x5 sigmoide c45**, ρ 1,031 (1,03 / 1,09 / 0,98), tp 35, fp 13, fn 5, tn 167, `rmse_pond` 18,89, F1 0,7955, `sesgo_picos` −27,46; test `rmse_pond` 27,55, F1 0,5862.
  - (a1) ρ lc 0,3447 < 1: cumple. (a2) factor ×5, ρ lc < ρ sp en 4/4 cortes (c15 0,345 vs 1,181; c30 0,245 vs 1,107; c45 0,217 vs 1,031; c60 0,194 vs 0,969): cumple. (b) F1 lc 0,7826 ≥ sp 0,7955 − 0,03: cumple. (c) `rmse_pond` lc 19,20 ≤ 1,02 × 18,89 = 19,27: cumple. **Lectura: hay mejora.**
- **Informado (no decide):** test lc 0,6269 / 25,51 vs sp 0,5862 / 27,55; GEC lc F1 0,809 / `rmse_pond` 31,46 vs sp 0,8046 / 31,27, fuera lc 0 / 6,938 vs sp 0 / 6,515; `sesgo_picos` valid lc −29,85 vs sp −27,46; `@ridge` lc ρ 0,1945, F1 0,7727, `rmse_pond` 19,82 vs sp ρ 0,7897, F1 0,625, `rmse_pond` 23,33; `@pre` ambos F1 0,7727, `rmse_pond` 18,59 (media de semillas 0, 1 y 2).

### Pareado por factor y corte (ensamble, valid, filas comunes)

| factor | corte | campaña | ρ | tp | fp | fn | tn | sesgo | sesgo_picos | rmse_pond | f1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.2 | 15 | khp-mlp-lc | 0,7121 | 34 | 15 | 6 | 165 | 0,46 | −33,59 | 20,05 | 0,7640 |
| 0.2 | 15 | khp-mlp-sp | 1,574 | 33 | 8 | 7 | 172 | 0,3833 | −31,87 | 19,49 | 0,8148 |
| 0.2 | 30 | khp-mlp-lc | 0,6026 | 36 | 15 | 4 | 165 | 0,635 | −32,67 | 20,11 | 0,7912 |
| 0.2 | 30 | khp-mlp-sp | 1,434 | 31 | 12 | 9 | 168 | 0,3249 | −34,35 | 19,60 | 0,7470 |
| 0.2 | 45 | khp-mlp-lc | 0,5073 | 34 | 18 | 6 | 162 | 0,666 | −32,64 | 20,45 | 0,7391 |
| 0.2 | 45 | khp-mlp-sp | 1,398 | 32 | 13 | 8 | 167 | −0,0724 | −33,56 | 19,45 | 0,7529 |
| 0.2 | 60 | khp-mlp-lc | 0,4606 | 33 | 13 | 7 | 167 | 0,1726 | −34,85 | 20,19 | 0,7674 |
| 0.2 | 60 | khp-mlp-sp | 1,371 | 32 | 12 | 8 | 168 | 0,3686 | −33,19 | 19,52 | 0,7619 |
| 1 | 15 | khp-mlp-lc | 0,4973 | 35 | 14 | 5 | 166 | 0,8265 | −32,13 | 19,75 | 0,7865 |
| 1 | 15 | khp-mlp-sp | 1,356 | 33 | 13 | 7 | 167 | 0,2705 | −30,36 | 19,39 | 0,7674 |
| 1 | 30 | khp-mlp-lc | 0,3828 | 35 | 11 | 5 | 169 | 1,084 | −32,80 | 20,16 | 0,8140 |
| 1 | 30 | khp-mlp-sp | 1,254 | 34 | 11 | 6 | 169 | 0,8251 | −32,90 | 20,39 | 0,8000 |
| 1 | 45 | khp-mlp-lc | 0,3245 | 36 | 14 | 4 | 166 | 0,8644 | −33,17 | 20,00 | 0,8000 |
| 1 | 45 | khp-mlp-sp | 1,216 | 35 | 15 | 5 | 165 | 0,7642 | −31,39 | 19,19 | 0,7778 |
| 1 | 60 | khp-mlp-lc | 0,3005 | 34 | 12 | 6 | 168 | 0,5943 | −34,43 | 20,06 | 0,7907 |
| 1 | 60 | khp-mlp-sp | 1,173 | 33 | 12 | 7 | 168 | −0,07995 | −34,22 | 20,40 | 0,7765 |
| 5 | 15 | khp-mlp-lc | 0,3447 | 36 | 16 | 4 | 164 | 1,403 | −29,85 | 19,20 | 0,7826 |
| 5 | 15 | khp-mlp-sp | 1,181 | 30 | 9 | 10 | 171 | 0,5257 | −28,86 | 19,29 | 0,7595 |
| 5 | 30 | khp-mlp-lc | 0,2451 | 36 | 13 | 4 | 167 | 1,688 | −29,99 | 19,73 | 0,8090 |
| 5 | 30 | khp-mlp-sp | 1,107 | 34 | 10 | 6 | 170 | −0,07432 | −33,13 | 19,55 | 0,8095 |
| 5 | 45 | khp-mlp-lc | 0,2169 | 34 | 17 | 6 | 163 | 0,9297 | −32,27 | 19,72 | 0,7473 |
| 5 | 45 | khp-mlp-sp | 1,031 | 35 | 13 | 5 | 167 | 2,09 | −27,46 | 18,89 | 0,7955 |
| 5 | 60 | khp-mlp-lc | 0,1945 | 34 | 14 | 6 | 166 | 0,9623 | −32,96 | 19,87 | 0,7727 |
| 5 | 60 | khp-mlp-sp | 0,9695 | 35 | 16 | 5 | 164 | 1,857 | −29,44 | 19,39 | 0,7692 |

### Hallazgos

- `HALLAZGO:` con `L_lin` centrada, ρ de la elegida baja de 1,031 a 0,3447; en los 12 (factor, corte) queda en 0,1945–0,7121 frente a 0,9695–1,574 en `khp-mlp-sp`.
- `HALLAZGO:` `F1` y `rmse_pond` de las elegidas quedan cerca: lc 0,7826 / 19,20 vs sp 0,7955 / 18,89 (lc pierde 0,013 de F1 y sube 1,6 % de `rmse_pond`); test lc 0,6269 / 25,51 vs sp 0,5862 / 27,55.
- `HALLAZGO:` `@ridge` ρ lc 0,1945 vs sp 0,7897; `@pre` igual en ambas (F1 0,7727, `rmse_pond` 18,59).
- `HALLAZGO:` `eps_lin` / `den_lin` en la última época llega como máximo a 0,11 % (umbral de aviso ~20 %).
- `HALLAZGO:` `w_lin_base` medido con la pérdida centrada 0,4580 = 0,54 × 0,8542; tiempo real 24 356 s = cota 22 932 s + 6,2 % y 35,0 % del `max_runtime_s` 69 600.
- `HALLAZGO:` la baja de ρ viene en su mayor parte de un ciclo diario: 2 direcciones concentran ~96 % de la varianza del latente. Sin ellas, ρ (mediana k = 4 a 24; semilla 0, ×5 c15) es 0,84 en 4 ventanas valid y 0,76 en test.
- `HALLAZGO:` sin mejora de pronóstico frente a `@pre`. Test, filas comunes (F1 / `rmse_pond` / RMSE): lc 0,627 / 25,9 / 16,1; `@pre` 0,676 / 25,5 / 15,3; DMDc cal 0,676 / 24,9 / 15,1.
- `HALLAZGO:` memoriza. Semilla 0, ×5 c15, RMSE train / test: aprendida 9,6 / 17,0; `@ridge` 13,6 / 15,2; DMDc cal 16,1 / 15,1.
- **Decisión / siguiente paso:** la regla D63 da **mejora**: (a1) ρ 0,3447 < 1, (a2) 4/4 cortes del factor ×5, (b) F1 −0,013, (c) `rmse_pond` +1,6 %. El change cumple el criterio de cierre (regresión con el default `z2`, medición de `w_lin_base`, smoke sin faltantes, `khp-mlp-lc` `COMPLETA` dentro de `max_runtime_s`, import con 12 filas, `por_semilla` 3, 60 redes y `verificacion.json` sin faltantes, análisis en `data/comparacion/koopman-hp-lin-*.md`, y `make test` y `make test-real` en verde). Cierre con orden del operador; D63 se completa con este resultado.

---

## 2026-12-17 — koopman-ridge: dinámica por ridge en cada época (D64)

- **Hipótesis:** `khp-mlp-lc` baja ρ pero memoriza: semilla 0, ×5 c15, RMSE train / test = 9,6 / 17,0; `@ridge` sobre la misma red da 13,6 / 15,2 y el DMDc cal 16,1 / 15,1. Con `A = P·M·P⁻¹` y `P` fija, la dinámica no sigue al latente; recalcular `A` y `B` por ridge al inicio de cada época (D64) y regularizar la red debería cerrar la brecha.
- **Qué se probó:** 4 campañas de búsqueda `koopman_hp`, run `zona`, `ml.m5.2xlarge` on-demand: `khp-rid-a-20261216-2351`, `khp-rid-b-20261216-2350`, `khp-rid-c-20261216-2354` y `khp-rid-d-20261216-2353`. Comunes: `fase = busqueda`, `aumentado = false`, `decoder = mlp`, `ponderar = false`, `entradas = ["meteo", "calendario"]`, `l_lin = "centrada"`, `dinamica = "ridge_epoca"`, `factores_w_lin = [1, 5]`, `params_r = ["sigmoide"]`, `semillas_busqueda = [0, 1, 2]`, `cortes = [5, 10, 15, 30]`, `redes_busqueda = {ventanas: [2023-07, 2024-01, 2024-10, 2025-04, test], semillas: [0]}` (40 redes). Red: A 512/256, d 128, dropout 0, weight decay 0; B 512/256, d 128, 0,1, 0,1; C 128/64, d 64, 0, 0; D 128/64, d 64, 0,1, 0,1. 2 combos × 4 cortes = 8 candidatos; 78 entrenamientos de 30 épocas y 39 precalentados por campaña; sin reajuste. Imagen `9bf9fa1263ab` (digest `sha256:9553a3cc…bd5ee`), lote `khp-rid-20261216-2350` (concurrencia 2) `COMPLETA`. Análisis en `data/comparacion/koopman-ridge-analisis.md`.
- **`w_lin_base` medido (local, semilla 0, MLP, E0 = 30; ventanas 2023-07 / 2024-01 / 2024-10 / 2025-04):** A 0,4476 / 0,4682 / 0,5091 / 0,4477 -> mediana **0,4580**; B 0,7610 / 0,7725 / 0,8318 / 0,8399 -> **0,8021** (1,75×); C 0,8565 / 0,8175 / 0,9577 / 0,9455 -> **0,9010** (1,97×); D 1,2212 / 1,2944 / 1,4347 / 1,4146 -> **1,3545** (2,96×). Todos finitos y > 0.
- **Smoke local:** imagen `sinca-train:smoke`, `--cpus 8`, 1 ventana + test, 3 épocas, cortes (1, 3), 2 combos, 2 semillas, 8 redes por campaña. A: pre 3,8 s (1,26 s/época), ent 4,85 s/época, corte 1,2 s, redes 5,00 MB; B: 2,5 (0,83), 5,57, 1,2, 5,00 MB; C: 0,9 (0,29), 1,84, 0,9, 1,04 MB; D: 1,6 (0,52), 3,36, 1,2, 1,04 MB. `recortes` 0, `|λ|máx < 1`, `hp_corte` 16 filas, sin inf/NaN, `verificacion.json` sin faltantes.
- **Cotas y tiempos reales:** cotas A 3,6682 h (13 206 s), B 3,9953 h (14 383 s), C 1,3715 h (4 937 s), D 2,4613 h (8 861 s); suma 11,4963 h (< 18 h), gasto esperado 5,29 USD, máximo 16,02 USD. `max_runtime_s` A 40 200, B 43 200, C 15 000, D 27 000. Tiempos reales (`tiempo_s = facturable_s`): A 7 983 s (2,22 h, −39,5 % vs cota), B 12 725 (3,53 h, −11,5 %), C 3 302 (0,92 h, −33,1 %), D 4 792 (1,33 h, −45,9 %); todas dentro de cota y max. Importadas las 4: 8 filas en `configs.json` con `por_semilla` de 3, `hp_corte` 312 filas con valid y test en cortes 5/10/15/30, 40 `.pt` en `zona/redes/`, `verificacion.json` sin faltantes, semillas -1/0/1/2.
- **Regla D64 (fijada antes de lanzar):** en valid, filas comunes de las 4 elegidas y la referencia `@pre` de `khp-mlp-lc` (media de semillas 0, 1 y 2). Mejora si (i) `rmse_pond` < 0,98 × ref y F1 ≥ ref − 0,03, o (ii) F1 ≥ ref + 0,03 y `rmse_pond` ≤ 1,02 × ref. Control `@pre` de `khp-mlp-lc` con sus filas: F1 0,7727 y `rmse_pond` 18,59 -> cumple.
  - **Elegida `khp-rid-a`: x5 sigmoide c5**, `rmse_pond` 19,98 vs ref 18,59 (0,98× = 18,22), F1 0,8000 vs 0,7727 (ref − 0,03 = 0,7427; ref + 0,03 = 0,8027): (i) no, (ii) no -> no mejora.
  - **Elegida `khp-rid-b`: x5 sigmoide c30**, 20,51 vs 18,59; F1 0,8049 vs 0,7727: (i) no, (ii) no -> no mejora.
  - **Elegida `khp-rid-c`: x1 sigmoide c5**, 18,03 vs 18,59; F1 0,8090 vs 0,7727: (i) sí, (ii) sí -> **mejora**.
  - **Elegida `khp-rid-d`: x5 sigmoide c30**, 20,14 vs 18,59; F1 0,8434 vs 0,7727: (i) no, (ii) no -> no mejora.
  - **Lectura: hay mejora en `khp-rid-c`.**
- **Informado (no decide):** (1) pareado `khp-rid-a` contra `khp-mlp-lc` en ×1/×5 y cortes 15/30: A pierde en los 4 (`rmse_pond` 21,31–22,32 vs 19,20–20,16; F1 0,6667–0,7595 vs 0,7826–0,8140); (2) DMDc cal valid 17,83 / 0,8372 y test 24,88 / 0,6761; (3) test, filas comunes: A 27,29 / 0,5667, B 27,10 / 0,4815, C 26,03 / 0,6032, D 27,81 / 0,5424 (`@pre` 25,13 / 0,6761); (4) brecha `rmse_train` / `rmse_eval` (corte elegido, cociente eval/train), valid y test: A c5 12,66 / 9,90 (0,78) y 11,00 / 15,96 (1,45); B c30 9,28 / 9,47 (1,02) y 7,39 / 16,01 (2,17); C c5 14,29 / 9,34 (0,65) y 13,54 / 16,07 (1,19); D c30 14,92 / 9,75 (0,65) y 12,94 / 16,14 (1,25); (5) sesgo de picos valid/test: A −35,36 / −46,17, B −35,74 / −41,60, C −28,63 / −46,24, D −34,66 / −44,08 (`@pre` −32,46 / −41,60); (6) ρ a k = 24: A 0,5950, B 0,5961, C 0,5911, D 0,8094; (7) ρ sin las 2 direcciones principales (valid / test; varianza de las 2 dir): A 0,4642 / 0,3771 (0,83 / 0,90), B 0,4540 / 0,3903 (0,94 / 0,97), C 0,4864 / 0,3166 (0,77 / 0,65), D 0,7397 / 0,6464 (0,99 / 0,99); (8) `recortes` 0 en 5/10/15/30 de las 4 y `ρ_ridge` máx 0,9982 / 0,9975 / 0,9992 / 0,9988; (9) control `@pre` de A contra `lc`: dif. máx 0 en 39 comparaciones (≤ 1e-5) -> cumple.

### Elegidas y regla D64 (valid, filas comunes)

| campaña | elegida | rmse_pond | f1 | ref rmse_pond | ref f1 | i | ii | mejora |
|---|---|---|---|---|---|---|---|---|
| khp-rid-a | x5_sigmoide c5 | 19,98 | 0,8000 | 18,59 | 0,7727 | no | no | no |
| khp-rid-b | x5_sigmoide c30 | 20,51 | 0,8049 | 18,59 | 0,7727 | no | no | no |
| khp-rid-c | x1_sigmoide c5 | 18,03 | 0,8090 | 18,59 | 0,7727 | sí | sí | sí |
| khp-rid-d | x5_sigmoide c30 | 20,14 | 0,8434 | 18,59 | 0,7727 | no | no | no |

### Hallazgos

- `HALLAZGO:` la regla D64 da mejora solo en `khp-rid-c` (x1 c5: `rmse_pond` 18,03 vs 18,59, F1 0,8090 vs 0,7727); A, B y D no mejoran (19,98 / 0,8000; 20,51 / 0,8049; 20,14 / 0,8434).
- `HALLAZGO:` en valid, cociente `rmse_eval` / `rmse_train` del corte elegido 0,78 (A c5), 1,02 (B c30), 0,65 (C c5) y 0,65 (D c30); en test 1,45, 2,17, 1,19 y 1,25.
- `HALLAZGO:` test de las elegidas (F1 / `rmse_pond`): A 0,5667 / 27,29, B 0,4815 / 27,10, C 0,6032 / 26,03, D 0,5424 / 27,81; `@pre` de `khp-mlp-lc` 0,6761 / 25,13; DMDc cal 0,6761 / 24,88.
- `HALLAZGO:` `recortes` 0 en todos los cortes de las 4; `ρ_ridge` máx 0,9982 / 0,9975 / 0,9992 / 0,9988; ρ a k = 24 0,5950–0,8094; ρ sin 2 direcciones 0,3166–0,7397.
- `HALLAZGO:` `w_lin_base` medido: A 0,4580 (= 0,54 × 0,854 de `khp-mlp-lc`), B 0,8021 (1,75×), C 0,9010 (1,97×), D 1,3545 (2,96×).
- `HALLAZGO:` tiempos reales: A 7 983 s (60,5 % de la cota 13 206 s), B 12 725 s (88,5 % de 14 383 s), C 3 302 s (66,9 % de 4 937 s), D 4 792 s (54,1 % de 8 861 s); todas dentro de su `max_runtime_s`.
- **Decisión / siguiente paso:** la regla D64 da **mejora en `khp-rid-c`** (i y ii). El change cumple el criterio de cierre (regresión con los defaults, `w_lin_base` de las 4, smoke sin faltantes, cotas antes de lanzar, las 4 `COMPLETA` dentro de `max_runtime_s`, import con 8 filas, `por_semilla` 3, 40 redes, `hp_corte` y `verificacion.json` sin faltantes, análisis en `data/comparacion/koopman-ridge-analisis.md` con la regla y lo informado, y `make test` y `make test-real` en verde). Cierre con orden del operador; D64 se completa con este resultado.

---

## 2026-12-18 - calibracion-salida: calibración de salida D65 (Grupo 1)

- **Hipótesis:** calibrar la salida por serie con `y = a + b·ŷ` (`w = 1 + 0,02·max(0, y - umbral)`, umbral 50 MP2.5 / 150 MP10, `aplicar = max(0, a + b·ŷ)`) al final del entrenamiento (Grupo 1) baja `rmse_pond` sin tocar la red; en AE y `koopman_hp` los bloques de 2 semanas apartados (~14 % del train) permiten calibrar sin fuga. Para seguir al Grupo 2, D65 exige (a1) que `cal-dmdc` reproduzca la referencia local (17,3 en valid, mismas filas) y (b) que reentrenar sin bloques no degrade la `alternativa` frente a la original (≤ 1,02× `rmse_pond` y ≥ −0,03 F1); (a2) solo se informa.
- **Qué se probó:** 6 series `zona`, `ml.m5.2xlarge` on-demand, 3 semillas, `valid` de 35 meses (14 035 h comunes en DMDc) y `test`; 4 campañas con `params.calibracion = {modo: "final"}`:
  - `cal-dmdc`: `dmd_entradas` con parámetros de `dmda-meteo-cal-sin-pesos` (`entradas = ["meteo", "calendario"]`, `pesos = false`, `espacio = "ampliado"`), `a`, `b` con todo el train y alternativa sin calibrar.
  - `cal-ae-b0`: `ae_dmd` GEC `aedmdg-mlp-b0` (`beta = 0`, `h = 144`, `m = 24`, `busqueda = "gec"`, `config_fija = {d: 64, ridge: 1e-3}`, `pasos_entrenamiento = 6`), bloques apartados.
  - `cal-khp-lc`: `koopman_hp` `khp-mlp-lc` (`fase = busqueda`, `decoder = mlp`, `aumentado = false`, `ponderar = false`, `factores_w_lin = [5]`, `params_r = ["sigmoide"]`, `cortes = [15]`, `l_lin = "centrada"`, `w_lin_base = 0,4579790994`, `redes_busqueda` 5 ventanas × 1 semilla).
  - `cal-khp-rid-c`: `koopman_hp` `khp-rid-c` (`dinamica = "ridge_epoca"`, `capas = [128, 64]`, `d = 64`, `factores_w_lin = [1]`, `cortes = [5]`, `l_lin = "centrada"`, `w_lin_base = 0,900998509`).
  - Imagen `sinca-train:6d7a2071ac34` (digest `sha256:47294375…`), lote `cal-g1-20261217-2219` (concurrencia 2, lanzado 2026-12-17 22:19) `COMPLETA`; 4 importadas con `--con-redes` en AE y Koopman, `verificacion.json` sin faltantes y `calibracion.json` con `a`, `b` finitos por ventana, semilla y serie. Control de filas: `alternativa` de `cal-dmdc` vs `dmda-meteo-cal-sin-pesos`, dif. máx. 0 en 133 926 celdas.
- **Cotas y tiempos reales** (`max_runtime_s = cota × 3`, suma de cotas 2,2943 h < 24 h; gasto esperado 1,06 USD, máximo 3,22 USD):

| campaña | cota (s) | `max_runtime_s` | `tiempo_s` = `facturable_s` | tiempo / cota |
|---|---:|---:|---:|---:|
| cal-dmdc | 2 595,0 | 7 800 | 2 922 | 1,126 |
| cal-ae-b0 | 2 776,9 | 8 400 | 1 770 | 0,637 |
| cal-khp-lc | 2 368,5 | 7 200 | 2 202 | 0,930 |
| cal-khp-rid-c | 519,1 | 1 800 | 541 | 1,042 |

- **Regla D65 (fijada antes de lanzar):** en valid, filas comunes de original, alternativa y calibrada; referencia de la regla = `alternativa` sin calibrar de la misma red. (i) `rmse_pond` < 0,98 × ref y F1 ≥ ref − 0,03; (ii) F1 ≥ ref + 0,03 y `rmse_pond` ≤ 1,02 × ref. El intervalo es bootstrap por bloques de semanas de la diferencia calibrada − referencia (n = 1 000, semilla 0), informativo.

| campaña | rmse ref/alt | f1 ref/alt | rmse cal | f1 cal | dif rmse [IC] | dif F1 [IC] | (i) | (ii) | veredicto |
|---|---:|---:|---:|---:|---|---|---|---|---|
| cal-dmdc | 18,07 | 0,7837 | 17,31 | 0,7596 | −0,77 [−0,84; −0,19] | −0,024 [−0,072; 0,016] | sí | no | i |
| cal-ae-b0 | 17,52 | 0,7581 | 19,09 | 0,7234 | +1,57 [0,75; 1,93] | −0,035 [−0,078; 0,003] | no | no | no |
| cal-khp-lc | 18,63 | 0,7912 | 19,13 | 0,7308 | +0,50 [0,07; 0,97] | −0,060 [−0,160; 0,006] | no | no | no |
| cal-khp-rid-c | 19,06 | 0,8140 | 18,82 | 0,7451 | −0,24 [−0,67; 0,60] | −0,069 [−0,172; 0,005] | no | no | no |

  - (a1) `cal-dmdc`: calibrada 17,31 vs 17,3 local → sí; alternativa 18,07 vs 18,0 (control de filas) → sí; mismas filas: 14 035 h, 116 días con episodio.
  - (a2): `cal-ae-b0` no baja (19,09 vs 17,52), `cal-khp-lc` no baja (19,13 vs 18,63), `cal-khp-rid-c` baja (18,82 vs 19,06).
  - (b): `cal-dmdc` sí; `cal-ae-b0` sí (alternativa 17,52 / 0,7581 vs original 17,52 / 0,7840); `cal-khp-lc` sí (18,63 / 0,7912 vs 19,20 / 0,7826); `cal-khp-rid-c` no (19,06 / 0,8140 vs 18,03 / 0,8090: 1,057× `rmse_pond`, F1 +0,005).
- **Informado (no decide):**
  - Test, filas comunes (original / alternativa / calibrada, `rmse_pond` / F1): `cal-dmdc` 24,88 / 0,6761 / 24,88 / 0,6761 / 22,02 / 0,7073; `cal-ae-b0` 28,24 / 0,6774 / 30,17 / 0,5667 / 26,99 / 0,7397; `cal-khp-lc` 25,51 / 0,6269 / 28,72 / 0,6557 / 25,04 / 0,6750; `cal-khp-rid-c` 26,03 / 0,6032 / 24,82 / 0,6154 / 23,68 / 0,7013.
  - `a`, `b` por serie (mediana; orden `pm25-plc2 / pm10-plc2 / pm25-nie / pm10-nie / pm25-enc / pm10-enc`): `cal-dmdc` −3,24/1,22; −4,55/1,12; −1,95/1,16; −1,58/1,05; −3,92/1,23; −2,73/1,08. `cal-ae-b0` 2,27/1,13; 3,91/0,94; 0,98/1,04; 5,85/0,82; 1,19/1,09; 5,26/0,84. `cal-khp-lc` 3,02/1,08; 3,56/0,92; 0,59/1,06; 3,75/0,89; −0,06/1,10; 3,20/0,90. `cal-khp-rid-c` 0,20/1,15; 0,05/1,02; −0,20/1,15; 0,93/1,02; −1,64/1,18; −0,10/0,94.
  - Bloques apartados: AE 20,24 % de pares de train perdidos (13,92–24,29 %, 37 ventanas); Koopman 21,21 % (18,73–24,29 %, 13 ventanas). Días con episodio en los bloques (mediana por ventana, mismo orden de series): AE 26 / 3 / 11 / 0 / 18 / 0; Koopman 26 / 4 / 12 / 0 / 18 / 2.
  - Brecha train/valid: `cal-dmdc` 36,51 / 17,56; `cal-ae-b0` 43,88 / 19,38; `cal-khp-lc` sin `hp_corte` (modal); `cal-khp-rid-c` valid 15,72 / 10,33 (0,66) y test 15,37 / 15,61 (1,02).
  - `sesgo_picos` de la calibrada valid / test: `cal-dmdc` −20,98 / −34,49; `cal-ae-b0` −26,25 / −45,14; `cal-khp-lc` −21,09 / −44,02; `cal-khp-rid-c` −17,73 / −41,99.
- **Hallazgos:**
  - `HALLAZGO:` `cal-dmdc` calibra 18,07 → 17,31 (`rmse_pond`) y 0,7837 → 0,7596 (F1) en valid; test 24,88 / 0,6761 → 22,02 / 0,7073; la `alternativa` iguala a `dmda-meteo-cal-sin-pesos` (dif. 0); 14 035 h y 116 días con episodio.
  - `HALLAZGO:` en AE y Koopman entrenar sin bloques y calibrar al final no baja `rmse_pond` frente a su `alternativa`: AE +1,57 [0,75; 1,93], Koopman lc +0,50 [0,07; 0,97] y rid-c −0,24 [−0,67; 0,60]; las diferencias de F1 son negativas en las 3 (−0,035; −0,060; −0,069).
  - `HALLAZGO:` (b) falla en `cal-khp-rid-c`: `alternativa` 19,06 vs original 18,03 (1,057× `rmse_pond`); DMDc, AE y Koopman lc quedan dentro de 1,02× y −0,03 F1.
  - `HALLAZGO:` % de train perdido 20,24 % (AE) y 21,21 % (Koopman); tiempos reales DMDc 2 922 s (1,126× cota), AE 1 770 s (0,637×), Koopman lc 2 202 s (0,930×), rid-c 541 s (1,042×), todas dentro de su `max_runtime_s`.
- **Decisión / siguiente paso:** lectura de D65: (a1) sí, (a2) informado, (b) no; la regla (i)/(ii) da veredicto (i) solo en `cal-dmdc`. Pendiente la decisión del operador (5.6) sobre correr el Grupo 2 (Tramos 6–9) o pasar al Tramo 10.

### Variantes de calibración V0–V7 y V2+V4+V1 (5.5b)

- **Qué se probó:** variantes locales sobre el lote `cal-g1-r-20261218-0235` (AE β0, `khp-lc`, `khp-rid-c`; DMDc como referencia), sin reentrenar. AE β0 se evalúa sobre el promedio de semillas (bloques y valid). Mismas filas comunes de 5.4. Script `scripts/calibracion_variantes.py`; tabla completa en `data/comparacion/calibracion-variantes.md`.
- **Control:** V0 reproduce la calibrada de 5.4 en DMDc (17,3059 vs 17,31), `khp-lc` (19,1327 vs 19,13) y `khp-rid-c` (18,8224 vs 18,82). En AE β0 V0 da 18,6349 vs 19,09 (fuera del rango 18,90–19,28): la calibrada de 5.4 calibra cada semilla y luego promedia; aquí la variante se ajusta y aplica sobre el promedio de semillas, como pide 5.5b. Se anota (instrucción del operador en 5.6).
- **V2+V4+V1:** V4 (tramo sobre media móvil 24 h de `raw`) y afín acotada (`a ≤ 0`, `b ≥ 1`) ajustados y aplicados solo en filas GEC.

| calibración | DMDc | AE β0 | khp-lc | khp-rid-c |
|---|---|---|---|---|
| V0 | 17.31 / 0.7596 / 7 / 62 | 18.63 / 0.7260 / 15 / 62 | 19.13 / 0.7308 / 2 / 26 | 18.82 / 0.7451 / 2 / 24 |
| V1 | 17.31 / 0.7596 / 7 / 62 | 17.70 / 0.7286 / 15 / 61 | 18.50 / 0.7600 / 2 / 22 | 18.40 / 0.7600 / 2 / 22 |
| V2 | 16.99 / 0.7649 / 7 / 60 | 18.48 / 0.6218 / 6 / 129 | 19.93 / 0.5758 / 2 / 54 | 19.08 / 0.6179 / 2 / 45 |
| V3 | 17.52 / 0.7837 / 20 / 33 | 17.50 / 0.7581 / 23 / 37 | 18.16 / 0.7826 / 4 / 16 | 18.40 / 0.8276 / 4 / 11 |
| V4 | 17.47 / 0.7903 / 18 / 34 | 17.69 / 0.7550 / 23 / 38 | 17.85 / 0.8043 / 3 / 15 | 18.25 / 0.8182 / 4 / 12 |
| V5 | 17.36 / 0.7596 / 7 / 62 | 17.69 / 0.7399 / 16 / 55 | 18.79 / 0.7551 / 3 / 21 | 18.87 / 0.7708 / 3 / 19 |
| V6 | 17.31 / 0.7552 / 8 / 62 | 18.15 / 0.7391 / 15 / 57 | 18.93 / 0.7677 / 2 / 21 | 18.61 / 0.7327 / 3 / 24 |
| V7 | 20.09 / 0.7580 / 33 / 20 | 19.01 / 0.7649 / 21 / 38 | 20.30 / 0.7912 / 4 / 15 | 21.08 / 0.8182 / 4 / 12 |
| V2+V4+V1 | 16.95 / 0.7576 / 16 / 48 | 17.73 / 0.7519 / 20 / 44 | 17.81 / 0.7957 / 3 / 16 | 17.78 / 0.8182 / 4 / 12 |

- **Hallazgos:**
  - `HALLAZGO:` V2+V4+V1 baja `rmse_pond` frente a V0 en DMDc (16,95 vs 17,31), AE β0 (17,73 vs 18,63), `khp-lc` (17,81 vs 19,13) y `khp-rid-c` (17,78 vs 18,82), y frente a la calibrada de 5.4 en las 4; F1: 0,7576 / 0,7519 / 0,7957 / 0,8182.
  - `HALLAZGO:` V4 sola también baja `rmse_pond` en las 4 (17,47 / 17,69 / 17,85 / 18,25) y sube F1 frente a V0 en las 4; V7 (log) empeora en DMDc y Koopman.
- **Decisión / siguiente paso:** el operador decide en 5.6 correr el Grupo 2 con la calibración por época definida como V2+V4+V1 y comparar contra el control y contra el Grupo 1 con V2+V4+V1.

---

## 2026-12-18 - calibracion-salida: calibración de salida D65 (Grupo 2)

- **Hipótesis:** calibrar por época con V2+V4+V1 dentro de la pérdida (`L_cal` reemplaza a `L_pred`) cambia lo que aprende la red; cada campaña se compara contra su control (misma pérdida y bloques, `a = 0`, `b = 1`, `c = 0` fijos) con la regla D65. Contra el Grupo 1 con V2+V4+V1 del mismo modelo solo informa (en AE β0 con `L_cal` ya no es β0 puro; la comparación limpia es contra el control).
- **Qué se probó:** 6 series `zona`, `ml.m5.2xlarge` on-demand, 3 semillas, `valid` de 35 meses (37 ventanas en AE, 13 en Koopman) y `test`; 6 campañas con `params.calibracion = {modo: "epoca", alpha: 0.02, control: false/true}`:
  - `calep-ae-b0` y `-ctl`: `ae_dmd` GEC `aedmdg-mlp-b0` (`beta = 0`, `h = 144`, `m = 24`, `busqueda = "gec"`, `config_fija = {d: 64, ridge: 1e-3}`, `pasos_entrenamiento = 6`), bloques apartados, `L_red = L_rec + L_cal`, calibración por época con 24 pasos y actualización suave; elección de época sobre `rmse_pond` de valid con `ŷ_cal` (control sin calibrar).
  - `calep-khp-lc` y `-ctl`: `koopman_hp` `khp-mlp-lc` (`fase = busqueda`, `decoder = mlp`, `aumentado = false`, `ponderar = false`, `factores_w_lin = [5]`, `params_r = ["sigmoide"]`, `cortes = [15]`, `l_lin = "centrada"`, `w_lin_base = 0,4579790994`, `redes_busqueda` 5 ventanas × 1 semilla).
  - `calep-khp-rid-c` y `-ctl`: `koopman_hp` `khp-rid-c` (`dinamica = "ridge_epoca"`, `capas = [128, 64]`, `d = 64`, `factores_w_lin = [1]`, `cortes = [5]`, `l_lin = "centrada"`, `w_lin_base = 0,900998509`, `redes_busqueda` 5 ventanas × 1 semilla; corte 5 fijo sin elección de corte).
  - Imagen `sinca-train:cd294aff5c91` (digest `sha256:95646815…`), lote `cal-g2-20261218-1458` (concurrencia 2, lanzado 2026-12-18 14:58) `COMPLETA`; 6 importadas con `--con-redes`, `verificacion.json` de Koopman `{"faltan": [], "vacios": []}` (AE no lo escribe), `calibracion.json` con `a`, `b`, `c` finitos por ventana, semilla y serie (234/234/234/234/666/666 filas) y controles en identidad (`a = 0`, `b = 1`, `c = 0`). Análisis en `data/comparacion/calibracion-salida-g2.md`; control de filas: V2+V4+V1 del Grupo 1 reproduce `calibracion-variantes.md` (17,73 / 17,81 / 17,78).
- **Cotas y tiempos reales** (`max_runtime_s = cota × 3`, suma de cotas 4,2623 h < 24 h; con el Grupo 1, 6,5566 h; gasto esperado 1,96 USD, máximo 6,06 USD):

| campaña | cota (s) | `max_runtime_s` | `tiempo_s` = `facturable_s` | tiempo / cota |
|---|---:|---:|---:|---:|
| calep-ae-b0 | 4 540,5 | 13 800 | 3 382 | 0,745 |
| calep-ae-b0-ctl | 4 965,8 | 15 000 | 3 223 | 0,649 |
| calep-khp-lc | 2 563,4 | 7 800 | 2 259 | 0,881 |
| calep-khp-lc-ctl | 2 239,1 | 7 200 | 2 267 | 1,012 |
| calep-khp-rid-c | 540,3 | 1 800 | 576 | 1,066 |
| calep-khp-rid-c-ctl | 494,7 | 1 800 | 572 | 1,156 |

- **Regla D65 contra el control (fijada antes de lanzar):** en valid, filas comunes de original, control, calibrada y alternativa (AE 14 059 h; Koopman 6 507 h); referencia de la regla = el control `calep-*-ctl` de la misma campaña. (i) `rmse_pond` < 0,98 × ref y F1 ≥ ref − 0,03; (ii) F1 ≥ ref + 0,03 y `rmse_pond` ≤ 1,02 × ref. El intervalo es bootstrap por bloques de semanas de la diferencia calibrada − control (n = 1 000, semilla 0), informativo.

| campaña | rmse ctl | f1 ctl | rmse cal | f1 cal | dif rmse [IC] | dif F1 [IC] | (i) | (ii) | veredicto |
|---|---:|---:|---:|---:|---|---|---|---|---|
| calep-ae-b0 | 16,19 | 0,7407 | 16,00 | 0,7454 | -0,20 [-0,31; 0,19] | +0,005 [-0,014; 0,024] | no | no | no |
| calep-khp-lc | 22,58 | 0,5517 | 22,12 | 0,6383 | -0,46 [-0,95; 1,19] | +0,087 [-0,015; 0,190] | sí | sí | i y ii |
| calep-khp-rid-c | 21,41 | 0,6800 | 20,47 | 0,6939 | -0,93 [-1,26; 0,19] | +0,014 [-0,016; 0,045] | sí | no | i |

  - Lectura: `calep-ae-b0` no cumple (i) ni (ii) contra su control; `calep-khp-lc` mejora (i y ii); `calep-khp-rid-c` mejora (i).
- **Informado (no decide):**
  - Test, filas comunes (original / control / calibrada / alternativa, `rmse_pond` / F1): `calep-ae-b0` 28,24 / 0,6774 / 24,35 / 0,6250 / 23,58 / 0,6562 / 25,45 / 0,6129; `calep-khp-lc` 25,51 / 0,6269 / 35,28 / 0,5000 / 31,57 / 0,5763 / 56,64 / 0,1702; `calep-khp-rid-c` 26,03 / 0,6032 / 25,86 / 0,6494 / 24,45 / 0,6575 / 27,59 / 0,5974.
  - Grupo 1 con V2+V4+V1 (valid, mismas filas comunes; solo informa): AE β0 17,73 / 0,7519; `khp-lc` 17,81 / 0,7957; `khp-rid-c` 17,78 / 0,8182.
  - `a`, `b`, `c` por serie (mediana; orden `pm25-plc2 / pm10-plc2 / pm25-nie / pm10-nie / pm25-enc / pm10-enc`): `calep-ae-b0` a 0 en las 6; b 1,00 en las 6; c 0 en las 6 (épocas elegidas 1–20, mediana 6; por época en `calibracion-salida-g2.md`). `calep-khp-lc` (corte 15) a -1,61 / -2,67 / -4,91 / -10,94 / -2,21 / -5,14; b 1,00 / 1,01 / 1,00 / 1,00 / 1,00 / 1,01; c 0,87 / 0,27 / 1,06 / 0,00 / 0,71 / 0,00. `calep-khp-rid-c` (corte 5) a -2,18 / -1,19 / -1,13 / -1,61 / -0,49 / -1,62; b 1,00 / 1,02 / 1,00 / 1,01 / 1,01 / 1,00; c 0,18 / 0,07 / 0,21 / 0,00 / 0,18 / 0,00.
  - Bloques apartados: AE 20,24 % de pares de train perdidos (13,92-24,29 %, 37 ventanas); Koopman 21,21 % (18,73-24,29 %, 13 ventanas). Días con episodio en los bloques (mediana por ventana, mismo orden de series): AE 26 / 3 / 11 / 0 / 18 / 0; Koopman `khp-lc` y `khp-rid-c` 26 / 4 / 12 / 0 / 18 / 2.
  - Brecha train/valid: `calep-ae-b0` 26,07 / 16,15 (0,62); `calep-khp-lc` sin `hp_corte` (modal); `calep-khp-rid-c` valid 20,97 / 10,88 (0,52) y test 20,94 / 17,76 (0,85).
  - `sesgo_picos` de la calibrada valid / test: `calep-ae-b0` -22,86 / -32,75; `calep-khp-lc` -32,86 / -55,88; `calep-khp-rid-c` -28,51 / -44,29.
- **Hallazgos:**
  - `HALLAZGO:` contra su control, `calep-ae-b0` no cumple (i) ni (ii) (rmse 16,00 vs 16,19, dif -0,20 [-0,31; 0,19]; F1 0,7454 vs 0,7407); `calep-khp-lc` mejora (i y ii) (22,12 vs 22,58; F1 0,6383 vs 0,5517; dif -0,46 [-0,95; 1,19] y +0,087 [-0,015; 0,190]); `calep-khp-rid-c` mejora (i) (20,47 vs 21,41; F1 0,6939 vs 0,6800; dif -0,93 [-1,26; 0,19] y +0,014 [-0,016; 0,045]). Los intervalos de rmse incluyen 0 en las 3.
  - `HALLAZGO:` reentrenar con `L_cal` frente al Grupo 1 con V2+V4+V1 (valid, mismas filas): AE 16,00 vs 17,73 (baja), `khp-lc` 22,12 vs 17,81 (sube; alternativa sin calibrar 30,97), `khp-rid-c` 20,47 vs 17,78 (sube; alternativa 21,87); test de las calibradas: AE 23,58 / 0,6562, lc 31,57 / 0,5763, rid-c 24,45 / 0,6575.
  - `HALLAZGO:` % de train perdido igual que el Grupo 1 (20,24 % AE, 21,21 % Koopman); tiempos reales: AE 3 382 s (0,745× cota), AE ctl 3 223 s (0,649×), lc 2 259 s (0,881×), lc ctl 2 267 s (1,012×), rid-c 576 s (1,066×), rid-c ctl 572 s (1,156×), todas dentro de su `max_runtime_s`.
- **Decisión / siguiente paso:** lectura informativa: hay mejora (i)/(ii) contra el control en `calep-khp-lc` y (i) en `calep-khp-rid-c`, no en `calep-ae-b0`; el resultado no condiciona el cierre. Pasa al Tramo 10 (registro y cierre).
- **Revisión (2026-12-18, sin bug):** la degradación de los controles de Koopman (`calep-khp-lc-ctl` 22,58 vs 19,20 de `khp-mlp-lc`; `calep-khp-rid-c-ctl` 21,41 vs 18,03 de `khp-rid-c`) viene del diseño: `L_cal` reemplaza a `L_pred` y pasa de 7 objetivos por paso (`k = 1 … 24`) a 1 objetivo (`target` a `t+24` vs media de los pasos). En AE β0 suma supervisión que no tenía; por eso mejora el control (16,19 vs 17,52).
- **Conclusión:** el Grupo 2 tal como se diseñó no supera al Grupo 1 con V2+V4+V1. La diferencia calibrado − control no es distinguible de 0 en ningún modelo.
- **Pendientes para otros changes (no se hacen aquí):** (1) adoptar V2+V4+V1 al final del entrenamiento en DMDc y Koopman; (2) AE β0 con término de predicción; (3) Koopman con `L_pred` + `L_cal`.

---

## 2026-12-20 - relanzamiento: configuración fija D66 de AE y Koopman HP

- **Hipótesis:** relanzar AE y Koopman HP con una configuración fija comparable (D66): bloques de D65 apartados sin calibrar, 36 ventanas `valid` + `test`, 3 semillas, épocas fijas, sin búsqueda ni elección, y las salidas que piden el dashboard y la calibración offline.
- **Qué se probó:** 6 series `zona`, `ml.m5.2xlarge` on-demand, 3 semillas, 37 ventanas (36 `valid` de 2023-01 a 2025-12 + `test` 2026-01-01 a 2026-11-22), `h = 144`, `calibracion = {modo: "apartar"}` (bloques de 2 semanas fuera del ajuste), imagen `sinca-train:5d2c78d715f2`, lote `rl-20261219-2354` (concurrencia 2) `COMPLETA`; las 5 importadas con `--con-redes` y `verificacion.json` sin faltantes ni vacíos.
  - AE (`ae_dmd`): `busqueda = "fija"`, `beta = 0`, `seed = 0`, `epocas = 30`, `cortes = [20]`. `rl-ae-mlp-20261219-2359`: `entradas ["meteo"]`, `encoder "mlp"`, `m = 24`, `config_fija {d 64, ridge 1e-3}`. `rl-ae-mlp-cal-20261219-2358`: `entradas ["meteo", "calendario"]`, `encoder "mlp"`, `m = 48`, `{64, 1e-3}`. `rl-ae-conv-20261219-2356`: `entradas ["meteo"]`, `encoder "conv1d"`, `m = 24`, `{128, 1e-3}`.
  - Koopman (`koopman_hp`): `fase = "fija"`, `aumentado = true`, `decoder = "mlp"`, `ponderar = false`, `entradas ["meteo", "calendario"]`, `l_lin = "centrada"`, `capas [128, 64]`, `d = 128`, `dropout = 0.1`, `weight_decay = 0.1`, `cortes = [10, 20, 30]`, `factores_w_lin = [1, 5]`, `params_r = ["sigmoide"]`, `semillas_busqueda = [0, 1, 2]`, `redes = "final"`, sin `w_lin_base` (lo mide el job). `rl-khp-modal-20261219-2354`: `dinamica "modal"`. `rl-khp-ridge-20261219-2355`: `dinamica "ridge_epoca"`.
- **Cotas y tiempos reales** (`max_runtime_s = cota × 3`, suma de cotas 13,05 h; gasto esperado 6,00 USD, máximo 18,17 USD; suma real 32 820 s = 9,12 h):

| campaña | cota (s) | `max_runtime_s` | `tiempo_s` = `facturable_s` | tiempo / cota |
|---|---:|---:|---:|---:|
| rl-khp-modal | 14 328 | 43 200 | 14 191 | 0,990 |
| rl-khp-ridge | 17 316 | 52 200 | 12 809 | 0,740 |
| rl-ae-conv | 5 832 | 18 000 | 2 786 | 0,478 |
| rl-ae-mlp-cal | 4 536 | 13 800 | 1 560 | 0,344 |
| rl-ae-mlp | 4 968 | 15 000 | 1 474 | 0,297 |

- **Tamaño de las salidas:** AE `zona/` 610 / 638 / 677 MB (redes 557 / 584 / 612 MB, `hp_predicciones` 37,8 MB, `hp_reconstruccion` 11,5 MB, `predictions.parquet` 2,8 MB); Koopman `zona/` 531 / 531 MB (redes 380 MB, `hp_predicciones` 113,6 MB, `hp_reconstruccion` 30,5 MB, `predictions.parquet` y `predictions_x5.parquet` 2,8 MB cada uno).
- **`w_lin_base` medido (ambas Koopman, semilla 0):** **2,0757**; por ventana 2023-07 1,8792 / 2024-01 1,6080 / 2024-10 2,2721 / 2025-04 2,5289.
- **Bloques:** 20,24 % de pares de train perdidos (13,92–24,29 %, 37 ventanas), igual en las 5.
- **Métricas (`metricas.parquet`, `_campana` `valid` / `test`; `rmse_pond` / F1 de `icap_zona`, solo como dato):**

| campaña | `rmse_pond` valid | F1 valid | `rmse_pond` test | F1 test |
|---|---:|---:|---:|---:|
| rl-ae-mlp | 19,96 | 0,7401 | 29,13 | 0,6441 |
| rl-ae-mlp-cal | 20,13 | 0,7288 | 26,25 | 0,6667 |
| rl-ae-conv | 19,67 | 0,7368 | 27,87 | 0,6230 |
| rl-khp-modal | 19,69 | 0,7401 | 23,30 | 0,6000 |
| rl-khp-ridge | 19,20 | 0,7401 | 26,87 | 0,5185 |

- **Hallazgos:**
  - `HALLAZGO:` tiempos reales: `rl-khp-modal` 14 191 s (99,0 % de la cota), `rl-khp-ridge` 12 809 s (74,0 %), `rl-ae-conv` 2 786 s (47,8 %), `rl-ae-mlp-cal` 1 560 s (34,4 %), `rl-ae-mlp` 1 474 s (29,7 %); las 5 dentro de cota y `max_runtime_s`.
  - `HALLAZGO:` `w_lin_base` 2,0757 (= mediana de 1,8792 / 1,6080 / 2,2721 / 2,5289) igual en las 2 Koopman.
  - `HALLAZGO:` % de pares de train perdidos por bloques 20,24 % (13,92–24,29 %, 37 ventanas) igual en las 5; redes máx 612 MB (AE) / 380 MB (Koopman), `hp_predicciones` máx 113,6 MB.
  - `HALLAZGO:` 111 redes por campaña AE y 222 por Koopman; `bloques.json` con las mismas fechas en las 5; `@x5` de las 2 Koopman carga con `compare.load_campaign`.
- **Decisión / siguiente paso:** registro del relanzamiento (D66); las cifras de `metricas.parquet` van solo como dato. Cierre con orden del operador.

---

## 2026-12-20 - calibracion-offline: calibración offline D65 (D67)

- **Hipótesis:** calibrar sin reentrenar con V0 y V2+V4+V1 las 5 campañas `rl-*` (con `@x5` en las 2 Koopman) y las 10 DMD/DMDc, con `calibracion.py`, `max(0, ·)`, alpha 0,02 y solo el ensamble y el corte final; escribir alternas, coeficientes, ρ y una tabla de cifras.
- **Qué se probó:** script local `scripts/calibracion_offline.py` (Docker, sin S3), núcleo en `src/sinca/train/calibracion_offline.py`; `compare.ALTERNAS` suma `v0`, `x5v0` y `x5v241`. 17 modelos: 3 AE (`rl-ae-mlp`, `rl-ae-mlp-cal`, `rl-ae-conv`), 2 Koopman ×1/×5 (`rl-khp-modal`, `rl-khp-ridge`) y 10 DMD/DMDc (`dmd-sin-pesos`, `dmd-con-pesos`, `dmd-cal-sin-pesos`, `dmd-cal-con-pesos`, `dmd-meteo-sin-pesos`, `dmd-meteo-con-pesos`, `dmd-meteo-cal-sin-pesos`, `dmda-meteo-sin-pesos`, `dmda-meteo-cal-sin-pesos`, `dmda-meteo-log`).
- **Archivos escritos y tamaños:** por campaña, `predictions_v0.parquet` y `predictions_v241.parquet` por serie (más `predictions_x5_v0.parquet` y `predictions_x5_v241.parquet` en Koopman) y `zona/calibracion_v0.json` y `zona/calibracion_v241.json`.

| campaña | archivos | tamaño |
|---|---:|---:|
| rl-ae-mlp | 14 | 5,47 MB |
| rl-ae-mlp-cal | 14 | 5,46 MB |
| rl-ae-conv | 14 | 5,47 MB |
| rl-khp-modal | 26 | 10,97 MB |
| rl-khp-ridge | 26 | 10,97 MB |
| dmd-sin-pesos | 14 | 6,25 MB |
| dmd-con-pesos | 14 | 6,06 MB |
| dmd-cal-sin-pesos | 14 | 5,97 MB |
| dmd-cal-con-pesos | 14 | 5,62 MB |
| dmd-meteo-sin-pesos | 14 | 5,89 MB |
| dmd-meteo-con-pesos | 14 | 5,54 MB |
| dmd-meteo-cal-sin-pesos | 14 | 6,42 MB |
| dmda-meteo-sin-pesos | 14 | 5,40 MB |
| dmda-meteo-cal-sin-pesos | 14 | 5,38 MB |
| dmda-meteo-log | 14 | 5,47 MB |

  - `data/comparacion/rho-dmd-offline.parquet`: 101 808 bytes, 5 698 filas (10 campañas).
  - `data/comparacion/calibracion-offline.parquet`: 12 163 bytes; `calibracion-offline.md`: 2 815 bytes (17 filas).
- **Tiempos de corrida:** `rl-ae-*` 47–97 s; `rl-khp-*` 107–112 s; DMD/DMDc 94–211 s por campaña; ρ 403 s; tabla 47 s.
- **Controles:**
  - Reconstrucción DMD/DMDc (`valid` y `test` desde `operadores.npz`): 10/10 con máx. |dif| ≤ 1e-3 µg/m³.
  - V0 de `dmda-meteo-cal-sin-pesos` contra `cal-dmdc/zona/calibracion.json`: 222 filas (37 ventanas × 6 series); `a` y `b` dif 0 y `n` exacto.
  - ρ: filas de `dmda-meteo-cal-sin-pesos` y `dmda-meteo-sin-pesos` (1 120 filas) iguales a `rho-dmdc.parquet`.
  - Identidad: con `a = 0`, `b = 1`, `c = 0` la alterna iguala a la base.
- **Tabla `data/comparacion/calibracion-offline.md` (cifras):**

| modelo | familia | sin_rmse_pond_valid | sin_f1_valid | sin_rmse_pond_test | sin_f1_test | v0_rmse_pond_valid | v0_f1_valid | v0_rmse_pond_test | v0_f1_test | v241_rmse_pond_valid | v241_f1_valid | v241_rmse_pond_test | v241_f1_test | horas_valid | horas_test |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rl-ae-mlp | ae | 19.96 | 0.7401 | 29.13 | 0.6441 | 19.94 | 0.7228 | 23.33 | 0.7089 | 19.21 | 0.7279 | 23.87 | 0.7089 | 17548 | 6437 |
| rl-ae-mlp-cal | ae | 20.13 | 0.7288 | 26.25 | 0.6667 | 20.36 | 0.6842 | 23.30 | 0.7000 | 19.57 | 0.7042 | 24.66 | 0.6753 | 17524 | 6437 |
| rl-ae-conv | ae | 19.67 | 0.7368 | 27.87 | 0.6230 | 19.34 | 0.7581 | 23.04 | 0.6667 | 18.91 | 0.7591 | 23.57 | 0.6316 | 17548 | 6437 |
| rl-khp-modal | koopman | 19.69 | 0.7401 | 23.30 | 0.6000 | 19.96 | 0.6944 | 23.10 | 0.6000 | 18.89 | 0.7287 | 22.54 | 0.6250 | 17548 | 6437 |
| rl-khp-modal@x5 | koopman | 19.84 | 0.7217 | 25.59 | 0.5263 | 19.71 | 0.6977 | 23.05 | 0.6364 | 18.77 | 0.7253 | 22.69 | 0.6349 | 17548 | 6437 |
| rl-khp-ridge | koopman | 19.20 | 0.7401 | 26.87 | 0.5185 | 19.28 | 0.7305 | 23.96 | 0.6567 | 18.34 | 0.7333 | 23.77 | 0.6769 | 17548 | 6437 |
| rl-khp-ridge@x5 | koopman | 19.38 | 0.7478 | 26.66 | 0.5556 | 19.35 | 0.7123 | 23.66 | 0.6377 | 18.45 | 0.7246 | 23.51 | 0.6769 | 17548 | 6437 |
| dmd-sin-pesos | dmd | 18.60 | 0.7143 | 25.63 | 0.6486 | 18.01 | 0.7290 | 23.67 | 0.7000 | 17.68 | 0.7368 | 23.45 | 0.7000 | 20715 | 6921 |
| dmd-con-pesos | dmd | 21.53 | 0.6873 | 25.58 | 0.6154 | 19.26 | 0.6740 | 25.02 | 0.6301 | 21.09 | 0.6875 | 25.72 | 0.6316 | 20715 | 6921 |
| dmd-cal-sin-pesos | dmdc | 18.58 | 0.7321 | 25.37 | 0.6933 | 17.94 | 0.7304 | 23.04 | 0.6500 | 17.78 | 0.7310 | 22.95 | 0.6500 | 19588 | 6759 |
| dmd-cal-con-pesos | dmdc | 24.04 | 0.6810 | 25.16 | 0.6747 | 19.14 | 0.6849 | 24.68 | 0.6757 | 22.16 | 0.6797 | 25.37 | 0.6849 | 19588 | 6759 |
| dmd-meteo-sin-pesos | dmdc | 18.45 | 0.7568 | 24.66 | 0.7123 | 17.67 | 0.7410 | 22.08 | 0.7160 | 17.33 | 0.7459 | 21.75 | 0.6988 | 19561 | 6759 |
| dmd-meteo-con-pesos | dmdc | 24.55 | 0.6928 | 24.76 | 0.6105 | 19.74 | 0.6797 | 24.23 | 0.6582 | 21.37 | 0.6829 | 24.45 | 0.6582 | 19561 | 6759 |
| dmd-meteo-cal-sin-pesos | dmdc | 17.90 | 0.7584 | 24.04 | 0.6329 | 17.18 | 0.7359 | 21.87 | 0.6353 | 16.85 | 0.7359 | 21.77 | 0.6353 | 21802 | 7089 |
| dmda-meteo-sin-pesos | dmdc | 18.39 | 0.7934 | 24.54 | 0.6857 | 17.68 | 0.7742 | 21.91 | 0.6835 | 17.39 | 0.7730 | 21.68 | 0.6914 | 17548 | 6437 |
| dmda-meteo-cal-sin-pesos | dmdc | 18.31 | 0.7837 | 24.50 | 0.6761 | 17.56 | 0.7596 | 21.73 | 0.7073 | 17.24 | 0.7649 | 21.65 | 0.6914 | 17524 | 6437 |
| dmda-meteo-log | dmdc | 19.62 | 0.7071 | 31.95 | 0.4583 | 16.86 | 0.7500 | 23.99 | 0.7671 | 16.22 | 0.7586 | 23.77 | 0.7568 | 17548 | 6437 |

- **Hallazgos:**
  - `HALLAZGO:` 17 modelos calibrados: 3 AE × 14 archivos (5,46–5,47 MB), 2 Koopman × 26 archivos (10,97 MB) y 10 DMD/DMDc × 14 archivos (5,38–6,42 MB); `rho-dmd-offline.parquet` 5 698 filas y tabla 17 filas.
  - `HALLAZGO:` controles: reconstrucción DMD/DMDc 10/10 (≤ 1e-3 µg/m³); V0 de `dmda-meteo-cal-sin-pesos` contra `cal-dmdc` 222 filas (`a`/`b` dif 0, `n` exacto); ρ de las 2 campañas de control 1 120 filas iguales a `rho-dmdc.parquet`.
- **Decisión / siguiente paso:** registro de `calibracion-offline` (D67). Cierre con orden del operador.

---

## 2026-12-23 — dashboard-relanzamiento: dashboard sobre los 20 modelos de D66/D67

- **Hipótesis:** el dashboard puede quedar reducido a 20 modelos visibles (5 campañas `rl-*` de D66 con sus `@x5` y calibraciones de D67, 10 DMD/DMDc y 3 referencias), con selector de calibración por modelo, Calibración por (modelo, versión) y Dinámica/AE sobre los formatos `hp_*`, sin tocar el job ni los datos.
- **Qué se probó:** `config/dashboard-modelos.json` (versionado), `calc/visibles.py`, selector de familias y calibración, páginas Modelos, Calibración, Dinámica, AE y Línea de tiempo/Linealidad; precálculo de las 10 DMD/DMDc verificado (sin `make precalc-dmd`); `make test` y `make test-real` en verde.
- **Lista de visibles (20; 14 con selector):**
  - AE (3): `rl-ae-mlp`, `rl-ae-mlp-cal`, `rl-ae-conv`.
  - Koopman (4): `rl-khp-modal`, `rl-khp-modal@x5`, `rl-khp-ridge`, `rl-khp-ridge@x5`.
  - DMD (2): `dmd-sin-pesos`, `dmd-con-pesos`.
  - DMDc (8): `dmd-cal-sin-pesos`, `dmd-cal-con-pesos`, `dmd-meteo-sin-pesos`, `dmd-meteo-con-pesos`, `dmd-meteo-cal-sin-pesos`, `dmda-meteo-sin-pesos`, `dmda-meteo-cal-sin-pesos`, `dmda-meteo-log`.
  - Referencias (3): `lightgbm-a`, `lightgbm-b`, `persistencia`.
  - Sin selector (6): `dmd-con-pesos`, `dmd-cal-con-pesos`, `dmd-meteo-con-pesos`, `lightgbm-a`, `lightgbm-b`, `persistencia`. Los otros 14 tienen sin calibrar / V0 / V2+V4+V1.
- **Qué queda oculto:** todo lo demás de `data/training/` (campañas `cal-*`, `calep-*`, `koop-*`, `ae-*`, `koop-gru-*`, etc.), aunque no esté descartado; y lo descartado (`descartes.json`) manda igual. No se borra nada.
- **Cómo editarla:** editar `config/dashboard-modelos.json` (lista `visibles` con nombres de `campaign.json.nombre`; `@x5` como entrada propia) y la lista `sin_selector` (visibles sin selector de calibración). El nombre se resuelve a la carpeta más nueva no descartada de `data/training/`.
- **Hallazgos:**
  - `HALLAZGO:` ver `tasks.md` (Notas de implementación y traspasos) y el cierre del change; el arquitecto agrega D68.
- **Decisión / siguiente paso:** registro del change `dashboard-relanzamiento`. Cierre con orden del operador.
