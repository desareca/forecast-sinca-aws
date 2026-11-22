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
- **RMSE ponderado medio de las 6 series:** LightGBM 28.17, persistencia 31.09.
- **Lo aprendido en AE, DMD y Koopman:** ver `EXPERIMENT-LOG.md` en `forecast-sinca-aws-ref`.
