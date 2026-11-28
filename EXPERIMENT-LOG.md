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
