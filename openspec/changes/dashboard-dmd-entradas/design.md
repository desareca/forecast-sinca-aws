## Context

010 dejó la sección DMD y el SHAP lineal de 009 (`calc/dmd_shap.py`): estado de 6 series × `h`, retardos 0–71 h, sin entradas. 011 agregó `dmd_entradas`: estado `x = [MP 6×h ; meteo 5×24]`, calendario como control (`x̃_{t+1} = Ã x̃_t + B̃ c_t`) y `zona/params.json` con `entradas`, `dim_estado`, `meteo`, `control` y `elegida`. Hoy `listar_dmd` oculta las 3 campañas con meteo y el SHAP no suma en las que tienen calendario o `h` = 96.

Decisión de base: D43 (ya en `decisions.md`; D28–D31 y D33–D38 siguen vigentes). Este change **no cambia `decisions.md`**; al cerrar, el arquitecto suma los `HALLAZGO:` de las notas.

## Goals / Non-Goals

**Goals:** ver las 8 campañas DMD (2 de 009, 6 de 011) en todas las páginas, con un SHAP que suma exacto a `y_pred` del test.

**Non-Goals:** lo de "Fuera de alcance" de `proposal.md`. Sin dependencias nuevas.

## Decisions

### 1. Parámetros de la campaña
`calc/campaigns.py`: se quita `_usa_meteo` y su filtro en `listar_dmd`. Se agrega `zona_info(folder) -> ZonaInfo(entradas, h, dim_estado, meteo, control)`, desde `zona/params.json`:
- Sin `entradas` (009) = `()`. `h` = `elegida.h`; si falta, se deduce de `U.shape[0]` y las entradas. `dim_estado` ausente = `6·h`.
- Archivo ausente o ilegible: la campaña se mantiene en el selector y `zona_info` devuelve el valor de 009 (`entradas = ()`; `h` se deduce de `U.shape[0]`).
- Al cargar `operadores.npz`, `dim_estado` debe igualar `U.shape[0]`; si no, `ValueError` con mensaje claro.

### 2. SHAP exacto
La predicción es `z = V[:6]·(P·x̃_t + Σ_{j=0}^{23} Q_j·c_{t+j})`, con `x̃ = Vᵀx`, `P` y `Q_j` de `dmdc.rollout_regressors` (la misma función del job). Es lineal, así que cada grupo aporta de forma exacta:
- **Estado** (MP y meteo): `A = V·(V[:6]·P)ᵀ` (D×6). Aporte del grupo `g` a la salida `k` = `desv_k · (x_g · A_gk)`.
- **Calendario:** `R_j = V[:6]·Q_j` (6×6). Aporte del grupo `g` = `desv_k · Σ_j Σ_{m∈g} c_{t+j,m}·R_j[k,m]`.
- Valor base: estado 0 y `c` = 0 en z-score (media del train de la ventana). Σ SHAP + media = `y_pred`, sin depender del test (D36).

Grupos, en este orden (`Grupo` suma `tipo` = `mp` / `meteo` / `calendario`):
- **MP:** serie × retardo `0–5, 6–23, 24–47, 48–71, 72–95`. Los que no existen con `h` menor se recortan (`ini < h`).
- **Meteo:** 5 grupos, uno por serie, sumando sus 24 retardos (`ini = 0`, `fin = 23`).
- **Calendario:** 4 grupos, por nombre en `control`: hora (`fourier_daily_sin/cos`), día de la semana (`dow_sin/cos`), feriado (`is_holiday`) y GEC (`gec_window`). Sin `ini`/`fin`.

`predicho` = `dmdc.predict_range` sobre las mismas filas (también para 009 y para el control sin entradas: `B = None`, equivale a `dmd.predict`; el test de regresión de las 2 campañas 009 lo confirma).

**Verdad de referencia: el job.** Los tests de suma comparan además Σ SHAP + media con el `y_pred` de `<slug>/predictions.parquet` (tramo `test`) de cada serie, por `timestamp`, exigiendo **el mismo conjunto de horas en ambos sentidos**: por serie, las horas del SHAP con target finito (`ventana.target` de `ventana_data`) son exactamente las filas del job. Ninguna fila del job puede faltar en el SHAP (la regla estricta, la meteo o `lo` estarían mal) ni sobrar una hora del SHAP con target que el job no tiene (el SHAP usaría estados que el job descartó). Las horas del SHAP sin target (las últimas 24 h) no se comparan. Luego los valores deben coincidir (atol 1e-6 µg/m³ en sintético; 1e-4 en las campañas reales por diferencias de BLAS entre SageMaker y el contenedor local). Si en una campaña real se pasa de 1e-4, el implementador se detiene (caso 2) y anota la diferencia máxima. Es la única prueba que cubre la meteo reimputada: la guardia de calce (decisión 3) solo ve `media`/`desv`. Un helper de test compartido hace la comparación.

### 3. Carga y reimputación
`dmd_shap.cargar` usa el código del job: `zona_frame.load(store, entradas=zona_info.entradas)` (`series_meteo="fijas"`) y `ventana_data(frame, "test")`, que entrega la meteo reimputada (vecina causal + ffill, `fit` = train del test), `c` en z-score, las medias y las desviaciones. Los estados salen de `dmdc.states_in` y la máscara es la de `predict_range` (fila `t` de MP observada, estado finito; `lo = max(h−1, 23)` con meteo).
- Caché `st.cache_data` por campaña y `mtime` de `operadores.npz`. La imputación del test cuesta ≈ 0,2 s.
- **Guardia de calce:** `media` y `desv` de MP (y `cmedia`/`cdesv` con calendario) de `ventana_data` frente a `operadores.npz`, tolerancia 1e-6. Si no calzan, `ValueError("validated/ cambió desde el entrenamiento")`; la página ya muestra el error. Detecta datos locales distintos de los del entrenamiento.
- La meteo no se guarda en el job: **al próximo change que toque el job** (D43) se guardan estados o aportes y el dashboard deja de reimputar.

### 4. Guardias provisorias entre tramos
Sin ellas, los tramos 1–4 mostrarían gráficos incorrectos en silencio: `dmd_shap.ENTRADAS_SOPORTADAS` (vacío en T1; `calendario` en T3; `calendario` y `meteo` en T4). `cargar` lanza `ValueError` si la campaña trae entradas fuera de ese conjunto. Familias → Forma avisa (`st.info`) mientras `dim_estado` ≠ 6·h (hasta T5). Se retiran en T4 y T5.

### 5. Diagnóstico → DMD
- Heatmap salida × entrada: columnas = 6 MP, 5 meteo y 4 calendario (según la campaña), con etiquetas legibles (`Nielol|pres` → `Ñielol · presión`, etc.). % dentro de cada salida, sumando los retardos.
- Barras por retardo y tabla propia vs otras **solo sobre MP**, con el % sobre el total de la salida (no se reescala: MP suma menos de 100 si hay meteo o calendario). Un caption da el reparto MP / meteo / calendario.
- Captions dinámicas con los retardos reales de `h` (ya no "0–71 h" fijo).

### 6. Resumen
`dmd_summary.FILAS` suma al inicio `Entradas` (`ninguna`, `meteo`, `calendario`, `meteo + calendario`), `h` y `dim_estado`. `Cifras` suma `info: ZonaInfo`. La página agrega un `multiselect` de campañas a comparar (clave fija, defecto: todas; vacío = aviso). Una campaña a la vez sigue valiendo para las demás páginas (D33).

### 7. Familias → Forma y páginas de modos
Espectro, Estabilidad y Energía solo usan `modos.parquet` y `K`: no dependen de D (se verifica en T5). Familias:
- `calc.forma(ventana, j, h, n_meteo)` separa `Φ` en el bloque MP (`h × 6`, bloque de `t` primero) y el de meteo (`24 × n_meteo`). Sin meteo, igual que hoy.
- La página dibuja 6 curvas de MP (0 a `h−1` h atrás) y, si hay meteo, 5 más (0 a 23 h), con la misma escala relativa y colores distintos.
- Pesos por serie sin cambios: las 6 filas de MP en `t` (la meteo no tiene peso por modo).
- La similitud y el emparejamiento (D37) usan `Φ` completa, meteo incluida. D37 no cambia; si el resultado difiere de 009, `HALLAZGO:`.

### 8. I1 — empuje del calendario (Energía)
Solo campañas con calendario. Por ventana (36 valid + `test`): sobre las horas usables del tramo `valid` (el `test` para la 37ª), con la regla de la máscara de la decisión 3, `razón = ‖B̃·c_t‖ / ‖Ã·x̃_t‖` en el estado reducido (`x̃ = V_rᵀx_t`, `c_t` en z-score, paso 1 del rollout), con mediana y p5–p95.
- Por ventana se rehace `ventana_data` (meteo reimputada con el `fit` de esa ventana: 37 imputaciones ≈ 7 s con meteo; sin meteo no hay imputación) y se usan `_K`, `_U`, `_B` de `operadores.npz`.
- **Costo evaluado:** bajo; sin cambios al job. Al vuelo con `st.cache_data` (campaña y `mtime`). Se anota el tiempo frío; si pasa de 2 min, el implementador se detiene (caso 2).
- Una ventana sin horas usables queda vacía, sin error.

## Risks / Trade-offs

- [Datos locales distintos del entrenamiento] `validated/` se actualizó después de entrenar y los z-score cambian. → Guardia de calce (decisión 3).
- [Reimputación en el dashboard] Duplica lógica del job. → Se llama al mismo código (`ventana_data`), sin copiarlo; pendiente de D43 la deja de necesitar. La comparación con `predictions.parquet` del job detecta cualquier diferencia de meteo.
- [Fixture] Un `operadores.npz` inventado no calza con `ventana_data` y no prueba la suma contra el job. → El fixture con entradas se genera con el fit del job sobre los datos sintéticos (tarea 1.3); incluye su `predictions.parquet`. El fixture de 009 existente (`K` diagonal inventada) no cambia.
- [Calendario con base en la media del train] El aporte de la hora/día es relativo a `c` = 0; no es "efecto aislado del calendario". → Se anota en la caption.
- [SHAP lineal con meteo correlacionada] No separa colinealidad (como en 009). → Se dice en la nota de la pestaña.
- [Familias con meteo] La forma completa cambia la similitud frente a 009. → `HALLAZGO:` si pasa; D37 intacto.
- [Memoria] `operadores.npz` de 51–64 MB y estados del test de ~8000 × 696. → Orden de decenas de MB; se mide en T4.
