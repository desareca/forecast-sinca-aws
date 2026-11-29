## Context

El 009 dejó en `data/training/<campaña>/zona/` (verificado en `dmd-sin-pesos-20261129-0125` y `dmd-con-pesos-20261129-0127`; las 0044 y 0055 están descartadas):
- `modos.parquet`: 37 ventanas con `replica = 0` (ajuste) y réplicas 1…100 solo en `2023-01`, `2025-01` y `test`. Columnas: `ventana, familia, semilla, replica, k, lambda_re, lambda_im, modulo, periodo_h, vida_media_h, peso_<slug>`. `k` ya viene ordenado por |λ| descendente (`ordered_indices`).
- `modos_temporada.parquet`: `energia_gec` y `energia_resto` por ventana y `k` (solo `replica 0`).
- `configs.json` (48 configuraciones con puntaje y la elegida) y `operadores.npz` (21 MB): por ventana `<v>_K` (r×r), `<v>_U` (base de estados, dim×r), `<v>_media` y `<v>_desv`.
- Ambas campañas eligieron `h = 72`, `r = 128` (control `ridge-1e-4` sin pesos, `ridge-1e-2` con pesos).

`train.dmd.predict` da la predicción `z = (x U) P^T`, con `P = U[:6] · ΣK^n / 24`, desnormalizada con media y desviación de la ventana. Es lineal en el estado `x` (432 = 6 series × 72 retardos, bloque `t` primero).

## Goals / Non-Goals

**Goals:** 4 páginas y una pestaña DMD, con cálculo puro y probado, reutilizable para AE+DMD (todo se lee de `modos.parquet` y `familia`).
**Non-Goals:** ver "Fuera de alcance" de la propuesta.

## Decisions

**1. Campañas.** `calc/campaigns.py` gana `listar_dmd(directory)`: las de `listar` que además tienen `zona/modos.parquet`. El selector de DMD es un `selectbox` (una a la vez). La pestaña DMD de Diagnóstico usa las que tienen `zona/operadores.npz`.

**2. Carga** (`dashboard/models.py`, `st.cache_data`; clave: campaña y `mtime` de los archivos de `zona/`). `modos.parquet`, `modos_temporada.parquet`, `configs.json` y `operadores.npz` (`np.load` por ventana, solo K y las claves que se piden). Sin escribir.

**3. Bandas** (`calc/modes.py`, puro). Período `2π/|ángulo|`, con ángulo en [0, π]. Diario 22 ≤ p ≤ 26, semidiario 11 ≤ p ≤ 13, lento `p > 72` o λ real positivo (ángulo 0); lo demás, "otras". Un λ real negativo (ángulo π, período 2 h) es "otras". Marca `inestable = modulo > 1`, independiente de la banda. El modo k de la banda: filtrar la banda en la ventana, ordenar por `modulo` descendente y tomar la posición (1-based). Bootstrap: la misma función sobre cada réplica; si faltan modos se omite y se cuenta `n`. p5–p95 con `np.nanpercentile`.

**4. Condición de `W`** (`calc/modes.py`). `W` no se guarda: `np.linalg.eig(K)` por ventana (r = 128, 37 ventanas, segundos), con las columnas ordenadas por `modos.ordered_indices` para calzar `k`. `cond = np.linalg.cond(W)`. Se cachea por campaña. Con λ degenerados puede dar valores enormes; se muestra tal cual (escala log en el gráfico).

**5. Energía** (`calc/modes.py`). GEC/resto del modo elegido sale de `modos_temporada` con `(ventana, k)`. El reparto por banda usa solo los modos con Im ≥ 0 (el conjugado no se cuenta dos veces, D34) y la energía `energia_gec + energia_resto` de cada modo, sin ponderar por horas (simplificación: es un reparto relativo entre bandas). % = energía de la banda / energía total de la ventana; suma 100 % por ventana, con la banda "otras" incluida.

**6. Resumen** (`calc/dmd_summary.py`). Columna por campaña, con las cifras de la ventana `test` (modelo final; sin medianas ni promedios): `configs.json` (elegida), modo 1 diario (|λ|, vida media y período), número de modos diarios, número de modos con |λ| > 1, condición y energía GEC/resto del modo 1 diario. Fila extra: rango mín–máx de |λ| del modo 1 diario en las 36 ventanas valid. Valores sin dato se muestran "—".

**7. SHAP lineal** (`calc/dmd_shap.py`, puro salvo la carga de datos).
- Datos: `ZonaFrame` desde `data/validated/` con `Store(data_dir())` (mismo camino de `zona_frame.load`), la ventana `test` normalizada con `media` y `desv` de `operadores.npz` (no se recalculan) y las horas del test con la regla estricta de D28 (`dmd.state_mask`).
- Matriz de aporte: `A = U (U[:6] · ΣK^n / 24)^T` (432 × 6, vía `dmd.operator_sum`). Para un estado `x` (z-score): `y_k = media_k + desv_k · (x · A)_k`. Como el estado 0 es la media del train, el SHAP de un grupo `g` en la salida `k` es `desv_k · (x_g · A_gk)`. Σ SHAP + `media_k` = `y_pred` sin aproximación. El test compara contra `dmd.predict` sobre las mismas filas.
- Grupos: columna `j` del estado = `lag * 6 + serie`; el retardo `lag` va a 0–5, 6–23, 24–47, 48–71 h (con `h` menor, se recortan los grupos que no existen). Salidas: 6 series.
- Agregados (tramo 6): aporte absoluto medio `mean|SHAP|` por salida × grupo, % por salida, µg/m³, heatmap salida × entrada (suma de retardos), barras por retardo y tabla "propia vs otras 5" (serie de entrada = serie de la salida frente al resto).
- Caché: `st.cache_data`, clave campaña y `mtime` de `operadores.npz`. Tamaño: ~7 900 h × 432 × 6 ≈ 20 M floats; no se guarda el SHAP completo, solo lo que pide el gráfico si el tamaño molesta.
- Riesgo: `sinca.train.dmd` y `zona_frame` deben importarse sin el extra `train`. Si no, el implementador lo anota y se avisa al arquitecto.

**8. Páginas.** Paquete `pages/dmd/` con `resumen`, `espectro`, `estabilidad` y `energia`; cada una con `TITLE`, `RANGO = "completo"` y `render()`; 4 líneas en `registry.py` reemplazan el placeholder `fase4` (la sección del menú pasa a llamarse "DMD") y se actualiza el test del registro. `filters.dmd_sidebar()`: selectbox de campaña, banda, modo (1…n de esa banda), familia y semilla si hay más de un valor; Espectro agrega la ventana. Diagnóstico agrega `st.tabs(["LightGBM", "DMD"])`; el contenido actual pasa a la primera pestaña sin cambios.

**9. Tests.** Fixture sintético de `zona/` (`tests/dashboard/conftest.py`): un `modos.parquet` pequeño (pocas ventanas, una con réplicas), `modos_temporada.parquet`, `configs.json` y un `operadores.npz` con `r` chico y `h` chico. Los tests con datos reales de `data/training/` y `data/validated/` se saltan si no existen. El test de cierre (Σ SHAP + media = `y_pred`) corre con el fixture y con datos reales.

## Risks / Trade-offs

- [`operadores.npz` pesa 21 MB y 37 ventanas] → carga perezosa por ventana y caché.
- [`eig(K)` mal condicionado] → se muestra la condición tal cual; no se corrige.
- [El número de modo cambia de identidad entre ventanas] → es una decisión (D34): se ve como un orden.
- [Los λ con peso y sin peso no son el mismo sistema (D31)] → Resumen compara cifras, no modos.
- [`validated/` local desactualizado frente al test de la campaña] → el test usa las horas de `validated/`; si faltan, se avisa y se muestran las disponibles.

## Cambios a `decisions.md`

D33–D36 ya están. Al cerrar, el arquitecto revisa las notas y agrega los `HALLAZGO:` nuevos. Sin servicios ni herramientas nuevas.
