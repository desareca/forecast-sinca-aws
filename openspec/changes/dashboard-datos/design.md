## Context

`003-ingesta` dejó `validated/` y `quarantine/` completos en `s3://sinca-data` (6 series desde 2021-01-01). Antes del baseline (`005`) se quiere ver los datos y justificar las features. Referencia (solo leer): `../forecast-sinca-aws-ref` (`pipeline/features/build.py`; `streamlit_app.py` es un visor de MLflow y solo sirve de idea de estructura).

Este change es **exploratorio**: un tramo base acotado y una sección `## Iteraciones` que el operador va llenando (reglas en `AGENTS.md`).

## Goals / Non-Goals

**Goals:** copia local de los datos, features y target portados, y un dashboard único y extensible con 4 páginas de Datos que responden las 4 preguntas de `docs/eda.md`.

**Non-Goals:** partición, entrenamiento, página Modelos, cambios en la ingesta, diseño pulido, autenticación, deploy, nada en AWS.

## Decisions

1. **`scripts/pull_data.py` (solo lectura de S3, no es `[OPERADOR]`).**
   - Flags `--src` (default `s3://sinca-data`) y `--dest` (default `data/`). Usa dos `Store` (S3 o carpeta) y copia con `list`/`get`/`put` todo `validated/` y `quarantine/` (incluye `reason.json`). No toca `raw/`. Sin lógica incremental.
   - Escribe `<dest>/.pull.json`: `{pulled_at, src, files, last_validated_date: {estacion: fecha}}`. Imprime un resumen de una línea. Sale con exit 1 si `validated/` está vacío en el origen.
   - Para la fecha por estación: `ingest/store.py` agrega `last_validated_dates(store) -> dict`, y `last_validated_date` pasa a ser el mínimo de ese dict (mismo comportamiento y tests de hoy).
   - `data/` ya está en `.gitignore`. También es el destino por defecto de la ingesta: una ingesta sin `--out` escribiría en el espejo. Se acepta; el siguiente pull sobrescribe.

2. **`src/sinca/features/build.py`: port de la referencia, sin partición.** `build_features(sinca, open_meteo, feriados, stations, pollutants)` y las mismas constantes y columnas (`FEATURE_COLUMNS`, `target`, `serie`). Cambios: imports relativos a `sinca.ingest.config` (estaciones, `TARGET_VARS`, `TIMEZONE`) y `GEC_START/GEC_END` (1-abr, 15-sep) definidos en `features/`. El ICAP no entra en `build_features` (la referencia tampoco lo usa); lo usa solo Episodios, vía `sinca.ingest.icap`.
   - Target: `mean(MP(t+1…t+24))` sobre grilla horaria completa, con `min_periods=24`.
   - Lags MP 1/24/48/72/168 h; meteo (`temp, rhum, pres, wspd, glob`) y BLH con lag 24 h; feriados, GEC, día de semana y Fourier (diaria, semanal, anual). Las variables meteo ausentes en una estación quedan en NaN.
   - Tests contra la referencia: fixture sintético chico; los valores esperados se calculan una vez corriendo la referencia (solo lectura) y se pegan como constantes. No se importa la referencia.

3. **Rango por página: "completo" o "eda".** `eda` = `timestamp` < 2026-01-01 (hora de Santiago). Se recorta la **entrada** (SINCA, Open-Meteo) antes de `build_features`, no el resultado: así el target de fines de diciembre no usa datos de 2026. Calidad usa "completo"; Series, Episodios y Relaciones usan "eda". Es más estricto que el test del baseline (2026-07-01 → 2026-10-04), a propósito.

4. **Estructura del dashboard** (`src/sinca/dashboard/`):
   ```
   app.py          st.navigation armado desde el registro
   registry.py     lista de páginas por sección (una línea por página)
   data.py         carga común (st.cache_data), recorte por rango, lectura de .pull.json
   filters.py      filtros del menú lateral: estación, contaminante, fechas
   calc/           quality.py, series.py, episodes.py, relations.py (funciones puras, sin streamlit)
   pages/datos/    calidad.py, series.py, episodios.py, relaciones.py
   pages/proximamente.py
   ```
   - Cada página es un módulo con `TITLE`, `RANGO` y `render()`. Agregar una etapa = un módulo nuevo + una línea en `registry.py`. Secciones: Datos, Modelos y Fase 4 (estas dos con "próximamente").
   - `data.py` lee de `SINCA_DATA_DIR` (default `data/`) con el `Store` de carpeta. La clave de caché incluye el `mtime` de `.pull.json`, así un pull nuevo invalida.
   - Las páginas solo grafican (Plotly); los cálculos viven en `calc/` y tienen tests. `st.cache_data` solo en la carga y en las features, no en cada cálculo.
   - Los filtros se muestran según la página; el filtro de fechas queda dentro del rango de la página. La barra lateral muestra la fecha del pull.

5. **Smoke test.** `AppTest` con `st.navigation` es poco fiable. El smoke usa `AppTest.from_file("tests/dashboard/_page_runner.py")`, que lee el id de página de una variable de entorno y llama a su `render()`. Recorre **todo** el registro con datos sintéticos (3 estaciones × 2 contaminantes, más de un año, con tramo en 2026 para probar el corte) escritos con las funciones de escritura del `Store`. Falla si alguna página lanza un error. Además, un test comprueba que el registro se construye.

6. **Páginas, resolución y contenido mínimo.**

   | Página | Pregunta | Resolución | Contenido |
   |---|---|---|---|
   | Calidad (completo) | ¿Huecos o cuarentenas que obliguen a imputar o excluir? | Horaria; heatmap mensual | Tabla por serie (primera/última fecha, horas con dato, % completitud, cuarentenas); heatmap de completitud mensual; cuarentenas por motivo y estación (`reason.json`); huecos más largos del target (inicio, fin, horas) |
   | Series (eda) | ¿Qué estacionalidades y diferencias GEC vs resto justifican calendario y Fourier? | Diaria y perfiles horarios agregados | Serie diaria con ventanas GEC y umbral (MP10 150, MP2.5 50); perfiles por hora, día de semana y mes, GEC vs resto; distribución diaria por estación |
   | Episodios (eda) | ¿Cuántos días ICAP_zona > 100 por año y quién los produce? | Diaria | KPIs; días por año y tramo (100, 200, 300, 500); origen del máximo (estación y contaminante); calendario semana × día de la semana por año; peores días |
   | Relaciones (eda) | ¿Qué lags de MP y meteo conviene usar y cuánto se parecen las estaciones? | Horaria | Correlación entre las 6 series; ACF 0–168 h; correlación cruzada MP vs meteo (lag 0–72 h); MP vs BLH; correlación de cada feature con el target |

   El perfil anual GEC vs resto es casi tautológico (GEC = abril–septiembre): se muestra por mes con la ventana sombreada; el contraste GEC vs resto se hace en los perfiles horario y semanal.

7. **Episodios: definiciones** (cierra la duda de la exploración).
   - **ICAP del día, por serie:** promedio del día calendario (00–23 h, mínimo `MIN_HOURS_24H` = 18 horas válidas) → `icap_array`. **ICAP_zona del día** = máximo de las 6 series disponibles ese día (NaN si no hay ninguna). **Origen del máximo** = la serie que lo produce.
   - **Día de episodio:** `ICAP_zona > 100`.
   - **KPI "% de horas con peso w > 1":** sobre las filas de `build_features` (rango eda), fracción con `target > umbral` (MP10 150, MP2.5 50), por serie y media de las 6. Es la mirada horaria de la métrica decisora (`w = 1 + α·max(0, y − umbral)`).

8. **Docker.** Extra `dashboard` en `pyproject.toml` (`streamlit>=1.40`, `plotly>=5.20`); `dev.Dockerfile` instala `.[dev,ingest,dashboard]`. El servicio `dashboard` en compose reusa la imagen dev (puerto 8501, `streamlit run src/sinca/dashboard/app.py`, con `.env` y volumen del repo). `make dashboard` lo levanta. Pull: `docker compose run --rm dev python scripts/pull_data.py`.

9. **`docs/eda.md`.** Las 4 preguntas con respuesta, cifra y página/gráfico. Cada respuesta cita la cifra y el gráfico, sin recomendaciones de modelado: esas van como `HALLAZGO:` en las notas, y el arquitecto lleva las que afecten features o partición a `decisions.md`.

**`decisions.md` (lo actualiza el arquitecto al proponer):** §3 (Análisis: dashboard Streamlit + Plotly; fila de datos locales), D12 (Streamlit + Plotly como herramienta de análisis local), D13 (changes de dashboard exploratorios), §8 (se inserta este change como `004-dashboard-datos`, baseline pasa a `005-baseline` con la página Modelos, se elimina `005-analisis-baseline`) y §4 (ajuste de IAM en `005`). No cambia ninguna decisión cerrada.

## Risks / Trade-offs

- [El implementador no ve los gráficos] → valida con los tests de `calc/` y el smoke; el operador los revisa en 6.2 y pide cambios por Iteraciones.
- [`AppTest` y `st.navigation`] → el smoke llama al `render()` de cada página con un runner propio y no depende de la navegación.
- [Pull lento (unos 600 archivos, 2 llamadas cada uno)] → se acepta; si pasa de ~2 min, queda como iteración.
- [Reruns de Streamlit lentos con 300 mil filas] → caché solo en carga y features; si duele, iteración.
- [ACF y correlaciones con huecos] → se calculan sobre la grilla horaria con pares completos (pairwise), y se muestra el número de pares.
- [Hallazgos que cambien features o partición] → `HALLAZGO:` en las notas y paso por el arquitecto; las iteraciones no cambian el criterio de cierre.
