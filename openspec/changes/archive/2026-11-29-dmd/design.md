## Context

Un job por serie ya no sirve para el DMD: el sistema es uno solo (D28). El circuito de 005–007 se reutiliza: `campaign.json`, Step Functions, `import_run`, `compare` y el dashboard leen runs con nombre de serie. La salida de `zona` imita ese formato para no tocar el dashboard.

Cambios a `decisions.md`: D27–D32 ya agregadas; D16 y D18 ajustadas (job por campaña y run `zona`). Al cerrar, el arquitecto suma los hallazgos.

## Goals / Non-Goals

**Goals:** DMD comparable con persistencia y LightGBM (D15, D17, D23), entrenado en SageMaker; modos como diagnóstico reutilizable; clasificación del `ICAP_zona` en todas las campañas.

**Non-Goals:** lo que está en "Fuera de alcance" de `proposal.md`. Sin dependencias nuevas: solo NumPy (`linalg.svd`, `eig`).

## Decisions

### 1. Módulos (`src/sinca/train/`)
- `zona_frame.py`: frame multiserie.
- `dmd.py`: matemática (retardos, SVD, controles, rollout) y búsqueda.
- `modos.py`: contrato de modos, peso por temporada y bootstrap. No importa `dmd.py`: recibe `K` reducido, base, media/desviación y estados; así lo usa AE+DMD.
- `zona.py`: orquesta el run `zona` y escribe las salidas.

### 2. Frame multiserie
- Cada serie sale de `data.series_frame` (reusa `value` y `target` de `build_features`, así el target es idéntico al de los demás modelos). La grilla es el rango horario completo, con una columna por slug.
- Interpolación: se detectan los tramos de NaN consecutivos; los de ≤ 4 h con valor real a ambos lados se interpolan; los de > 4 h quedan enteros en NaN (no se interpolan ni sus primeras 4 h). Una matriz booleana `observado` marca lo real. El target y las métricas nunca miran lo interpolado.
- Un estado `x_t` es finito si sus `6·h` valores son finitos (los interpolados cuentan). Dos usos:
  - **Pares de ajuste** (train): basta que `x_t` y `x_{t+1}` sean finitos; pueden traer interpolados en cualquier posición.
  - **Estado inicial del rollout** (regla estricta, D28): además la fila `t` (la primera de cada serie) debe ser `observado` en las 6 series. Los retardos pueden ir interpolados: sus huecos cerraron antes de `t`, así que no usan datos posteriores. Esta regla es la que evita la fuga del hueco corto y aplica a todas las predicciones (`train`, `valid`, `test`).

### 3. Z-score por ventana
Media y desviación de los valores **observados** dentro del `train` de la ventana (desviación 0 → 1). Se aplica a la grilla completa. Las 37 ventanas (36 + `test`) usan los rangos de `partition.window_ranges`.

### 4. DMD y controles
- Retardos con `sliding_window_view` sobre el tramo necesario (no sobre toda la grilla: con `h = 72` el estado tiene 432 filas).
- Pares de ajuste: `t` y `t+1` con estado utilizable y `t+1 ≤ fin del train`. Con pesos, cada par pesa `w = max_s (1 + max(0, c_s(t+1) − umbral_s))` en µg/m³, y se escalan las columnas de `X1` y `X2` por `√w` (mínimos cuadrados ponderados).
- **Una SVD por (ventana, `h`)**: `X1 = U Σ Vᵀ` y `M = Uᵀ X2 V`. Para cada `r` y control, `K̃ = M[:r,:r]·diag(σ_r/(σ_r² + λ))`, con `λ = 0` en `exacto` y `recorte` y `λ = ε·σ₁²` en `ridge`. `recorte`: `eig(K̃)`, los `|λ| > 1` pasan a módulo 1 con su ángulo, se rearma `K̃` y se toma la parte real. Esto deja la búsqueda en 111 SVD por campaña (3 `h` × 37 ventanas).
- Rollout en el espacio reducido: `x̃ = U_rᵀ x_t`, la predicción de z-score es `C·(Σ_{k=1..24} K̃^k)·x̃ / 24`, con `C = U_r[:6]`; se desnormaliza con media y desviación de la ventana (es lineal: el promedio de los desnormalizados es el desnormalizado del promedio). La suma `Σ K̃^k` se calcula una vez por configuración y ventana.
- Con pesos, la SVD, `K̃` y los modos son los del **sistema ponderado** (columnas escaladas por `√w`). Los modos de `dmd-sin-pesos` y `dmd-con-pesos` no se comparan como el mismo sistema: son dos ajustes distintos del mismo dato. Se anota en `zona/params.json` (`pesos`) y en la entrada del `EXPERIMENT-LOG`.
- Test con un sistema lineal sintético que recupere sus autovalores (con `r` igual al rango y sin ruido).

### 5. Búsqueda y selección
Para cada una de las 48 configuraciones, `rmse_pond` por serie en las 36 `valid` (`metrics.evaluate` sobre los mismos `value/target` de cada serie); el puntaje es la media de las celdas con filas. Una sola elegida (empates: primera en el orden `h`, `r`, control). Con ella se repasan las 36 ventanas (`train` y `valid`) y se ajusta el modelo del test (2024-2025, D15). `configs.json` guarda las 48 con su puntaje.

### 6. Evaluación y formato de salida
- Se extrae de `runner.evaluate` la parte que arma métricas, filas y predicciones a partir de las predicciones ya hechas (`evaluate_predictions`); `evaluate` la llama sin cambiar su resultado (regresión: persistencia 26.62). `zona` la llama una vez por serie y escribe `<slug>/params.json`, `metrics.json` y `predictions.parquet` iguales a los de LightGBM. Sin `diagnostico.json` por serie: el dashboard muestra bloques solo si existen.
- `zona/` trae `params.json` (config, elegida, SHA, semilla 0 y semilla del remuestreo), `configs.json`, `modos.parquet`, `modos_temporada.parquet` y `operadores.npz` (por ventana: `K̃`, `U_r`, media y desviación).

### 7. Modos
- Autovalores de `K̃` (`eig`), ordenados por módulo descendente y luego por ángulo (`k` determinista). Modos proyectados `Φ = U_r·W`; `peso_<slug> = |Φ[s,k]|² / Σ_s |Φ[s,k]|²` sobre las 6 filas del instante actual. `periodo_h = 2π/|arg λ|` y `vida_media_h = −ln2/ln|λ|` (nulo si `arg λ = 0` o `|λ| ≥ 1`); `Δt = 1 h`.
- Peso por temporada: amplitudes `b = W⁻¹ x̃_t` sobre los estados utilizables del `train` de la ventana; energía media de `|b_k|²` en horas GEC (1 abr–15 sep, hora local, mismos límites que `gec_window`) y en las demás.
- `familia` identifica el modelo que produjo los modos (`dmd` aquí); AE+DMD usará otro valor sin cambiar el contrato.
- Bootstrap: el `train` de `2023-01`, `2025-01` y `test` se parte en bloques de 168 h; cada réplica sortea bloques con reposición (semilla en `params.json`), toma los pares de esos bloques, reajusta con la configuración elegida y agrega sus modos con `replica` 1…B. Los operadores de las réplicas no se guardan.

### 8. Runner, config y circuito
- `config.py`: `ZONA = "zona"`, registro `ZONE_MODELS = {"dmd": ...}`, validación de `params` (`pesos` bool, `seed` 0, `n_boot` ≥ 0, `boot_seed`), regla `zona` ⇔ modelo multiserie, y `series_runs(doc)` que expande `zona` en los 6 slugs (el resto igual).
- Spec de campaña: `"series": "zona"`, `"modelo": "dmd"`, `params` con `pesos` true/false; `campaigns/dmd-sin-pesos.json` y `dmd-con-pesos.json` (`ml.m5.2xlarge`, on-demand, `max_runtime_s` 3600 provisorio).
- `campaign.py`: la foto de datos se toma por serie aunque el run sea `zona`; `descartar --run` falla en campañas multiserie.
- `import_run.py` y `compare.py` usan `series_runs`: leen las 6 carpetas, el estado de las 6 sale del de `zona` en `resumen.json`, y los artefactos `modos.parquet` y `configs.json` se adjuntan al run `_campaña`. `operadores.npz` se baja a `data/` pero no va a MLflow.
- Sin cambios de Terraform: el nombre `sinca-<campaña>-zona` entra en `sinca-*`. `MaxConcurrency` 6 no molesta con una corrida.
- Dashboard: sin cambios. Un test carga una campaña `zona` sintética en el selector de Modelos.

### 9. Clasificación del `ICAP_zona`
`aggregate.episode_rows` suma `tp`, `fp`, `fn`, `tn`, `accuracy` y `f1` a `recall` y `precision`, sobre los mismos días (la fila de las 23:00 locales cubre el día siguiente) y con la regla de D17 (`ICAP_zona > 100`). `compare.py` los hereda de `icap_rows` y su `.md` agrega el bloque de clasificación. El dashboard solo lee `rmse`, `recall` y `precision`, así que no cambia.

### 10. Reimportar el baseline
`import_run` compara contra `metricas.parquet` de S3 y exige `--forzar` si difiere. Reimportar persistencia (`persistencia-20261127-2352`), A (`lightgbm-a-20261128-1127`) y B (`lightgbm-b-20261128-1128`) sobrescribe ese archivo: es `[OPERADOR]` (el bucket está versionado). Las predicciones no se tocan.

## Risks / Trade-offs

- [Filas perdidas por la regla estricta] Exigir `t` observada en las 6 series deja sin predicción las horas con algún dato faltante o interpolado en `t`, más que si se aceptara interpolar. → El tramo 1 mide cuántas horas son; las comunes (D23) las absorben y la conclusión informa cuántas quedan.
- [Tiempo] 111 SVD por campaña más 300 ajustes de bootstrap; con `h = 72` cada SVD de 432 × ~17 500 cuesta del orden de 1–3 s. → `train-smoke` mide por fase; `max_runtime_s` = estimado del job completo medido en `train-smoke` × 3 (se cobra el tiempo real, no el tope; el 006 mostró que 1860 s en `ml.m5.large` se quedó corto). El smoke corre en el PC del operador, no en `ml.m5.2xlarge`: el factor 3 cubre esa diferencia.
- [Estabilidad] `exacto` puede dar |λ| > 1 y un rollout que diverge en 24 pasos; `recorte` y `ridge` existen por eso, y entran en la búsqueda.
- [Filas comunes] El DMD pierde las horas con estado inutilizable; las comunes (D23) pueden bajar. La conclusión usa las comunes e informa cuántas quedan.
- [Selección en el borde] Si la elegida cae en el borde del espacio (`h = 24` o `72`, `r = 16` o `128`), se anota como `HALLAZGO:` sin ampliar el espacio.

## Migration Plan

Orden: frame y contrato → matemática del DMD → búsqueda y salidas (con `train-smoke`) → modos y bootstrap → import y descartes → clasificación y reimport → campañas en AWS. Nada de lo existente cambia de resultado: persistencia sigue en 26.62 en `ref`; el reimport solo agrega filas.

## Open Questions

Ninguna.
