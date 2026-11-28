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
- **Qué se probó:** 6 series y las 36 ventanas mensuales (36 valid en 2024-2025, `test` 2026-07-01 → 2026-10-04). LightGBM por ventana con 20 configuraciones muestreadas de 6561 con `seed` 0 (las mismas para A y B), selección por `rmse_pond` medio en `valid`, sin early stopping, pesos de los picos (D22). A = 22 features; B = A sin las de cobertura < 50 %: PLC II temp, rhum y glob; Las Encinas rhum y glob; Ñielol glob. Campañas `lightgbm-a-20261128-1127` y `lightgbm-b-20261128-1128` (`ml.m5.2xlarge`, 23–25 min por job), runs `_campana` `02910c6105c8416fbb572db708f249f8` y `fa3a3efef9ad4daf9a7145893360efe7`. Detalle completo en `data/comparacion/baseline.md`.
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
