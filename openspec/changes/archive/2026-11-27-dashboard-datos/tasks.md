Change exploratorio: tramos base (1-6), revisión del operador (6.3), `## Iteraciones` abierta y cierre (tramo 7). Reglas de iteración en `AGENTS.md` ("Changes exploratorios"). En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test`.

## Tramo 1 - Pull de datos

- [x] 1.1 Agregar el extra `dashboard` a `pyproject.toml` (`streamlit>=1.40`, `plotly>=5.20`) y que `docker/dev.Dockerfile` instale `.[dev,ingest,dashboard]`. Confirmar que `data/` está en `.gitignore`. Correr `docker compose build dev` y `make test` (design 8).
- [x] 1.2 En `ingest/store.py` agregar `last_validated_dates(store) -> dict[estacion, date]` y hacer que `last_validated_date` sea el mínimo de ese dict (design 1). Los tests existentes siguen verdes; test nuevo: una fecha por estación, y una estación sin datos no aparece.
- [x] 1.3 Crear `scripts/pull_data.py` (design 1): `--src` (default `s3://sinca-data`), `--dest` (default `data/`), dos `Store`; copia todo `validated/` y `quarantine/` (con `reason.json`), nunca `raw/`; escribe `<dest>/.pull.json` (`pulled_at`, `src`, `files`, `last_validated_date`) e imprime un resumen de una línea; exit 1 si `validated/` está vacío en el origen. Tests con dos `Store` de carpeta en `tmp_path`: copia `validated/` y `quarantine/` y no `raw/`; idempotente; escribe `.pull.json`; origen vacío → exit 1. Patrón de `tests/ingest/test_estado_datos.py`.
- [x] 1.4 Correr el pull real (solo lectura de S3, no es `[OPERADOR]`) y anotar en el traspaso el resumen, el tiempo y la última fecha por estación. `make test` en verde:
  ```powershell
  docker compose run --rm dev python scripts/pull_data.py
  ```

> Traspaso: pull real OK: 446 archivos (460 en `data/`, incluye 14 `reason.json`), 191,9 s (pasa los ~2 min del design; candidato a iteración), exit 0. Última fecha validada: 2026-11-21 en las 3 estaciones. Tramo 1 completo, 90 tests verdes.

## Tramo 2 - Features

- [x] 2.1 Crear `src/sinca/features/` (`__init__.py`, `build.py`) con las constantes de la referencia (`LAGS_HOURS`, `MET_COLUMNS`, lags de 24 h, Fourier, `GEC_START/GEC_END`, `FEATURE_COLUMNS`, `TARGET_COLUMN`) e imports relativos a `sinca.ingest.config`. Portar `_station_base` (meteo y BLH con lag, feriados, GEC, día de semana, Fourier). Tests: bordes GEC (31-mar, 1-abr, 15-sep, 16-sep), feriado, Fourier a las 0 h, variable meteo ausente en NaN (design 2).
- [x] 2.2 Portar `_series_rows` y `build_features` (sin partición ni ventanas): lags literales sobre grilla horaria completa, `target = mean(MP(t+1 … t+24))` con `min_periods=24`, columna `serie`. Tests: promedio completo, hueco dentro de la ventana (sin fila), lag con hueco previo (NaN) y que `build_features` sin datos lanza `ValueError`.
- [x] 2.3 Test de paridad con la referencia: fixture sintético chico (14 días, 2 estaciones, con un hueco); correr la referencia una vez, en solo lectura, y pegar target y features esperados como constantes. No se importa la referencia. `make test` en verde.

> Traspaso: implementado pero **sin cerrar**: `features/build.py` (base por estación con met/BLH lag 24 h, feriados, GEC, día de semana, Fourier; `build_features` con lags 1/24/48/72/168 h, `target` de 24 h completas y `serie`) y tests, incluida la paridad con la referencia sobre un fixture de 14 d × 2 estaciones con hueco (constantes pegadas, sin importar la referencia). 3 commits (`e1639e0`, `9c8cacc`, `6c1f38a`); 103 tests verdes. Pendiente: que el operador indique cuándo marcar 2.1-2.3.

## Tramo 3 - Esqueleto del dashboard

- [x] 3.1 Crear `src/sinca/dashboard/data.py` (design 3-4): carga de `validated/` (SINCA, Open-Meteo, feriados) y `quarantine/` (`reason.json`) con el `Store` de carpeta desde `SINCA_DATA_DIR` (default `data/`), `st.cache_data` con el `mtime` de `.pull.json` en la clave, lectura de `.pull.json` y la función pura `clip(df, rango)` para "completo" y "eda" (< 2026-01-01 hora de Santiago). Fixture compartido de datos sintéticos en `tests/dashboard/conftest.py`: 3 estaciones × 2 contaminantes, más de un año, con tramo en 2026, escrito con `write_sinca`/`write_open_meteo`/`write_feriados`. Tests del corte: "eda" no deja nada de 2026 y las features se construyen después del corte.
- [x] 3.2 Crear `registry.py`, `app.py`, `filters.py` y `pages/proximamente.py` (design 4). Cada página es un módulo con `TITLE`, `RANGO` y `render()`; el registro tiene una línea por página y las secciones Datos, Modelos y Fase 4 (las dos últimas "próximamente"). Los filtros del menú lateral (estación, contaminante, fechas dentro del rango) los usa cada página según necesite; la barra muestra la fecha del pull. Las 4 páginas de Datos se registran en sus tramos. Test: el registro se construye y cada entrada tiene título, rango y `render`.
- [x] 3.3 Servicio `dashboard` en `docker-compose.yml` (misma imagen dev, puerto 8501, `streamlit run src/sinca/dashboard/app.py`, `.env` y volumen del repo) y `make dashboard` en el `Makefile` (design 8). Verificar que levanta y que `http://localhost:8501/_stcore/health` responde `ok`; bajarlo después.
- [x] 3.4 Crear el smoke test (design 5): `tests/dashboard/_page_runner.py` (lee el id de página de una variable de entorno y llama a su `render()`) y `tests/dashboard/test_smoke.py`, que recorre **todo** el registro con `AppTest.from_file` y los datos sintéticos, y falla nombrando la página si hay una excepción. Probar que falla con una página rota y que pasa con las de "próximamente". `make test` en verde.

> Traspaso: Tramo 3 implementado, **sin marcar**: `dashboard/data.py` (carga cacheada de `validated/` y `quarantine/`, lectura de `.pull.json`, `clip` completo/eda), registro y navegación (`app.py`, `registry.py`, `filters.py`, `proximamente.py`), servicio `dashboard` en compose + `make dashboard` (health `ok`, bajado tras verificar) y smoke con `AppTest` sobre todo el registro. 119 tests verdes; el smoke quedó en `tests/dashboard/test_page_smoke.py` (el nombre `test_smoke.py` choca con `tests/test_smoke.py`). Sigue Tramo 4 (Calidad y Series); pendiente que el operador indique cuándo marcar 3.1-3.4.

## Tramo 4 - Calidad y Series

- [x] 4.1 Crear `dashboard/calc/quality.py` (design 6): tabla por serie (primera/última fecha, horas esperadas y con dato, % completitud, cuarentenas), completitud mensual (serie × mes), huecos más largos del target (inicio, fin, horas; top 10 por serie) y cuarentenas por motivo y estación a partir de `reason.json`. Tests con fixtures: hueco de 5 h conocido, mes con completitud parcial y suma de motivos.
- [x] 4.2 Crear la página Calidad (`pages/datos/calidad.py`, rango "completo") y registrarla: tabla resumen, heatmap de completitud mensual, cuarentenas por motivo y estación, y huecos más largos. Resolución horaria; heatmap mensual. El smoke la cubre.
- [x] 4.3 Crear `dashboard/calc/series.py`: serie diaria (promedio con mínimo 18 h válidas), perfiles por hora del día, día de la semana y mes con GEC vs resto, y distribución diaria por estación. Tests con fixtures (perfil conocido; GEC vs resto separado por la bandera).
- [x] 4.4 Crear la página Series (`pages/datos/series.py`, rango "eda") y registrarla: serie diaria con ventanas GEC y umbral (MP10 150, MP2.5 50), perfiles horario, semanal y mensual GEC vs resto (el anual por mes con la ventana sombreada) y distribución por estación. `make test` en verde.

> Traspaso: Tramo 4 implementado, **sin marcar** (igual que los tramos 2 y 3): `calc/quality.py` (resumen por serie, completitud mensual, huecos del target, matriz de cuarentenas) y `calc/series.py` (diaria con 18 h, perfiles hora/semana/mes GEC vs resto, distribución por estación), cada uno con tests; páginas Calidad ("completo") y Series ("eda") registradas. `calc/__init__.py` deja `to_long`, `THRESHOLDS` y `SERIE_SEP` compartidos. 131 tests verdes (el smoke cubre las dos páginas). Pendiente que el operador indique cuándo marcar 4.1-4.4; sigue Tramo 5 (Episodios y Relaciones).

## Tramo 5 - Episodios y Relaciones

- [x] 5.1 Crear `dashboard/calc/episodes.py` (design 7): ICAP del día por serie (promedio del día calendario, mínimo `MIN_HOURS_24H`, luego `icap_array` de `sinca.ingest.icap`), `ICAP_zona` del día (máximo de las series disponibles), origen del máximo, días con `ICAP_zona > 100` por año y por tramo (100, 200, 300, 500), calendario semana × día de la semana por año y peores días. Tests: 17 h válidas no aporta, 18 sí; máximo entre series con origen; conteo por año y tramo.
- [x] 5.2 Agregar a `calc/episodes.py` el KPI "% de horas con peso w > 1": sobre las filas de `build_features` (rango eda), fracción con `target > umbral` (MP10 150, MP2.5 50), por serie y media de las 6. Test: 10 de 100 filas sobre el umbral → 10 %.
- [x] 5.3 Crear la página Episodios (`pages/datos/episodios.py`, rango "eda") y registrarla: KPIs (días > 100 en total y por año, % de horas con w > 1), días por año y tramo, origen del máximo, calendario semanal y peores días. Resolución diaria.
- [x] 5.4 Crear `dashboard/calc/relations.py`: correlación entre las 6 series (horaria, pares completos), ACF 0–168 h por serie sobre la grilla horaria, correlación cruzada MP vs meteo (lag 0–72 h), MP vs BLH (lag 0–72 h) y correlación de cada feature con el target por serie, con el número de pares. Tests: serie periódica de 24 h con pico de ACF en 24, correlación cruzada con un desfase conocido y matriz simétrica con 1 en la diagonal.
- [x] 5.5 Crear la página Relaciones (`pages/datos/relaciones.py`, rango "eda") y registrarla, con los cinco gráficos. Resolución horaria. `make test` en verde.

> Traspaso: Tramo 5 implementado, **sin marcar** (igual que los tramos 2-4): `calc/episodes.py` (ICAP diario por serie con 18 h, `ICAP_zona` y origen, días por año y tramo, calendario semanal, peores días, KPI `w > 1`) y `calc/relations.py` (correlación entre series, ACF 0-168 h, MP vs meteo, MP vs BLH, features vs target), cada uno con tests; páginas Episodios y Relaciones ("eda") registradas. 5 commits (`4f6ef69`, `780c1e4`, `46f95e1`, `18b0075`, `f9b981d`); 142 tests verdes (el smoke cubre las 4 páginas). Pendiente que el operador indique cuándo marcar 5.1-5.5; sigue Tramo 6 (base de `docs/eda.md` y revisión).

## Tramo 6 - Base de `docs/eda.md` y revisión

- [x] 6.1 Crear `docs/eda.md` con las 4 preguntas (las de Calidad, Series, Episodios y Relaciones, tal como están en el design) y, bajo cada una, los huecos **Respuesta**, **Cifra** y **Página / gráfico**, sin llenar.
- [x] 6.2 Correr las 4 páginas con los datos reales de `data/` (el runner del smoke con `SINCA_DATA_DIR=data`, sin datos sintéticos) y anotar en el traspaso los tiempos de carga y cualquier error. Si una página tarda más de unos 10 s, anotarlo; no se optimiza sin una iteración.
- [x] 6.3 [OPERADOR] Levantar el dashboard, recorrer las 4 páginas con los datos completos y agregar a `## Iteraciones` los primeros ítems de una línea:
  ```powershell
  make dashboard   # http://localhost:8501
  ```

> Traspaso: 6.1 y 6.2 hechos, **sin marcar** (solo el Tramo 1 lleva marca). `docs/eda.md` con las 4 preguntas del design y los huecos Respuesta/Cifra/Página vacíos. Las 4 páginas con `data/` real (runner del smoke, `SINCA_DATA_DIR=data`, exit 0): Calidad 28,9 s, Series 5,8 s, Episodios 13,7 s, Relaciones 7,7 s; sin errores, solo avisos de `use_container_width` y un `FutureWarning` en `relations.py:128`. Calidad y Episodios pasan de 10 s: candidatos a iteración. Sigue 6.3 [OPERADOR]: `make dashboard` y agregar los primeros ítems.

## Iteraciones

> Reglas en `AGENTS.md` ("Changes exploratorios"). El operador agrega ítems abajo con el formato `- [ ] I<n> [<página o módulo>] <qué>`; el implementador toma 1 a 3 por sesión, en orden, y marca `[x]` con el hash del commit. Un commit por ítem, `make test` en verde. Una página nueva, una fuente de datos o una dependencia nueva pasa por el arquitecto. Tras unos 4 ítems hechos, el implementador pregunta si seguir o cerrar.

- [x] I1 [Calidad] Heatmap mensual: filas más juntas, tooltip de completitud con 1 decimal y escala rojo-blanco-azul (RdBu). (`dbd7b59`)
- [x] I2 [Series] Puntos rojos de outliers en la serie diaria, con selector de k × IQR de 1,0 a 3,0. (`6b20be9`)
- [x] I3 [Series] Banda intercuartil en los perfiles de línea y rango de error en el de barras. (`115a2da`)
- [x] I4 [Series] Distribución por estación en violinplot, agrupada por ventana GEC/resto. (`115a2da`)
- [x] I5 [Episodios] Gráfico de días por año y tramo, apilados por el origen del máximo de la zona. (`fbd7df6`)
- [x] I6 [Relaciones] Matriz de correlación entre series cuadrada (`aspect="equal"`). (`5d9e364`)
- [x] I7 [Relaciones] `ICAP_zona` como variable, en matriz diaria con las 6 series. (`5d9e364`)
- [x] I8 [Relaciones] Selector general Pearson/Spearman, aplicado a toda la página. (`5d9e364`)
- [x] I9 [Relaciones] `ICAP_zona` dentro de la primera matriz de correlación entre series, sin segundo gráfico (quitar la matriz diaria aparte). Matriz 7×7 diaria (opción B). (`d044b97`)
- [x] I10 [Series] Perfil semanal: barras de error en magenta fijo (corrección: negro/blanco por tema no cambiaba). (`0334ea8`, `2be32dd`)
- [x] I11 [Series] Perfil mensual: meses de enero a diciembre en el eje. (`08afbde`)
- [x] I12 [Series] Distribución por estación sin cajas: mediana e IQR como líneas de color que destaque y outliers como puntos pequeños. (`0af78ca`, `2be32dd`)
- [x] I13 [Series] Selector Original / log1p en perfiles y distribución. (`2be32dd`)
- [x] I14 [Relaciones] PACF bajo la ACF, sin dependencia nueva. (`6d4eb1a`)
- [x] I15 [Relaciones] Selector Diario / Semanal / Mensual que cambia todos los gráficos de la página. Diario: granularidad horaria (actual). Semanal y Mensual: granularidad diaria, con horizonte de lags distinto (semanal ACF 0–56 días y cruzadas 0–14 días; mensual ACF 0–365 días y cruzadas 0–90 días). (`fb655d9`, `73e7981`)

> Traspaso: I1-I8 hechos. Correcciones del operador: RdBu en Calidad y slider de k (1,0-3,0) en Series. 148 tests verdes; con `data/` real las 4 páginas renderizan (Spearman tarda ~16 s la primera vez). **Kendall no está**: pandas lo resuelve con scipy, que no viene en la imagen; agregarlo es una dependencia nueva y la decide el arquitecto. Iteraciones al día: ¿seguir explorando o pasar al Tramo 7?
>
> Sesión nueva (operador pidió I9-I14): hechos I9, I10 (corregido), I11 (corregido), I12, I13 y I14. 153 tests verdes. Pendiente solo el visto bueno del operador (ver `## Notas de implementación`). Ítems: I14 cerrado; I9 con opción B (matriz diaria, ver notas).
>
> Segunda corrección del operador: cyan en barras de error; distribución con violín y líneas finas; mensual con un tramo por mes. 156 tests verdes. Pendiente: confirmar que septiembre completo cuenta como GEC en el mensual.

## Tramo 7 - Cierre

Se pasa a este tramo cuando el operador decide cerrar las iteraciones. Los ítems de Iteraciones que queden pendientes se hacen o se borran antes del archive.

- [x] 7.1 Llenar `docs/eda.md`: una respuesta por pregunta, con la cifra (salida de las funciones de `calc/` sobre `data/`) y la página y gráfico que la respalda. Sin recomendaciones de modelado: si algo afecta features o partición, anotarlo como `HALLAZGO:` en las notas.
- [x] 7.2 [OPERADOR] Revisar `docs/eda.md` y confirmar que responde las 4 preguntas.
- [x] 7.3 Verificar el criterio de cierre y dejarlo escrito en el traspaso: (1) `make dashboard` muestra las 4 páginas con los datos completos tras `pull_data`; (2) `make test` en verde, con el smoke de todas las páginas; (3) `docs/eda.md` respondido y aprobado; (4) los `HALLAZGO:` listados para el arquitecto.
- [x] 7.4 [OPERADOR] Confirmar el cierre. Después, el arquitecto lleva los `HALLAZGO:` que afecten features o partición a `decisions.md` y actualiza `README.md`; el implementador corre `/opsx-archive` y crea el tag `004-dashboard-datos`.

> Traspaso: 7.1 hecho (`281d061`): `docs/eda.md` con las 4 respuestas y cifras de `calc/` sobre `data/`. 7.3 verificado: 160 tests verdes (en el host no hay `make`: `docker compose run --rm dev pytest -q`); las 4 páginas con `data/` real sin excepciones ni errores de UI (Calidad 28,0 s, Series 5,3 s, Episodios 14,8 s, Relaciones 8,2 s). Confirmados por el operador: (a) septiembre GEC, (b) I15, (c) I9 opción B. Tareas 2.1-6.3 marcadas. Falta 7.2 y 7.4 [OPERADOR]; `make dashboard` lo corre el operador. Sin archivar.

## Notas de implementación

- 3.4: el smoke quedó en `tests/dashboard/test_page_smoke.py`; con `test_smoke.py` pytest choca con `tests/test_smoke.py` (mismo nombre de módulo sin `__init__.py`).
- 4.3: `daily_mean` agrupa por fecha en hora de pared de Santiago (sin zona). `normalize()` sobre un índice con zona falla el día del cambio de hora (2025-09-07 00:00 no existe).
- 4.4: el perfil mensual va con dos líneas (GEC y resto) en vez de una franja sombreada; sobre un eje de meses las franjas de plotly no son fiables. La ventana GEC se sombrea en la serie diaria.
- 5.1: "días por tramo" son los días con `ICAP_zona >` ese tramo (100, 200, 300, 500). El calendario usa año calendario y semana ISO; cada celda es un día (0/1).
- 5.4: la ACF de una serie periódica de 24 h también da 1 en los múltiplos de 24; el test compara el lag 24 contra el máximo, no contra un pico único. Convención de lag: `corr(MP(t), driver(t - lag))`.
- 6.3: `streamlit run` ejecuta `app.py` como script (sin paquete padre); sus imports van absolutos (`sinca.dashboard.*`) o falla con `ImportError`.
- I8: el selector ofrece Pearson y Spearman (Spearman = rango + Pearson). Kendall requiere scipy, que no está en la imagen; sería dependencia nueva.
- I7 (corrección): `ICAP_zona` quedó en una matriz diaria aparte (segundo gráfico, `_icap` en Relaciones). El operador pidió sumarlo a la primera matriz (correlación entre series, horaria). Pendiente I9: la primera matriz es horaria y el ICAP es diario. Opciones: (A) 7×7 horaria, con el ICAP del día repetido en sus 24 h; (B) pasar la matriz a diaria (6 series con promedio diario + `ICAP_zona`), que es la única resolución consistente con el ICAP. Quitar el segundo gráfico en cualquier caso.
- I10: el cambio de `x` a texto (`astype(str)`) para perfiles por día y mes entró en el commit de I10 (`0334ea8`); el orden fijo está en I11 (`08afbde`).
- I10 (corrección 2): barras de error en cyan fijo (`ERROR_COLOR`); el magenta no se veía bien en todos los casos.
- I11 (corrección 2): causa real del mensual: septiembre tiene días GEC (1-15) y resto (16-30), así que aparecían dos intervalos en el mismo mes. Decisión tomada: cada mes va en un solo tramo (abr-sep GEC, resto el resto), con `calc.monthly_profile`. Septiembre completo queda como GEC. Confirmar con el operador; si no, se vuelve a día.
- I11 (corrección 2): la línea mensual es una sola, con el color del tramo; el tramo nuevo empieza con el último punto del anterior para no cortarse. Leyenda "Tramo".
- I12 (corrección 2): violín por estación y ventana (como antes). Mediana y límites del IQR son líneas finas (1,5 px) de rojo y naranjo. Outliers: puntos de 3 px con jitter uniforme ±0,07 y semilla fija.
- I13: `log1p` aplica a los valores horarios (negativos a 0) antes de agregar perfiles y distribución; la serie diaria no cambia. Test de humo con `log1p` en `test_series_log1p.py`.
- I9: el ICAP se pasó a la matriz diaria (opción B) porque es diario; la matriz horaria de `series_correlation` queda en `calc` y sus tests, sin uso en la página.
- I14: PACF por Durbin-Levinson sobre la ACF pareada (`pacf_from_acf`). Con huecos la ACF puede no ser definida positiva; el recurso corta en el primer NaN o divisor 0.

- Tercera corrección del operador (Series): curva mensual sin puntos y suavizada (spline 0,8); perfil semanal con barras de error #0891B2; distribución con mediana continua (2,5 px) e IQR punteado (1,5 px) del color del violín, leyenda en gris #64748B, outliers de 5,5 px con opacidad 0,8.
- I15: interpretación tomada (confirmar): Diario = horario como antes. Semanal y Mensual = datos diarios (promedio por día, mínimo 18 h) para ACF, PACF, cruzadas, features vs target; difieren en el horizonte de lags (semanal 56 días y 14 días; mensual 365 días y 90 días). La matriz de series + ICAP es diaria en los tres modos, así que no cambia entre Semanal y Mensual. Si se quiere que la matriz cambie por ventana (una matriz por semana o mes), es otro ítem.
- Tramo 7: (a), (b) y (c) confirmados por el operador. Septiembre completo queda GEC en el perfil mensual.
- HALLAZGO H1 (features): cobertura de covariables por estación (rango completo). Temperatura: Padre Las Casas II 39,1 %. Humedad: Padre Las Casas II 36,2 %, Las Encinas 4,0 %. Radiación (glob): Las Encinas 0,0 %, Padre Las Casas II 0,2 %, Ñielol 24,1 %. NO, NO2 y NOx solo en Padre Las Casas II (96,4 %); CO no está en Ñielol. `met_rhum_lag24` no nulo en 116.860 de 241.143 filas. La correlación de glob en Padre Las Casas II (0,67) sale de 98 pares: no es confiable.
- HALLAZGO H2 (features y partición): huecos largos del target en Las Encinas (MP10 y MP2,5, mismas horas): 724 h (22-dic-2022 a 20-ene-2023), 291 h (25-ene a 6-feb-2024) y 118 h (6-ago a 11-ago-2026, fuera del rango eda).
- HALLAZGO H3 (decisiones): el `ICAP_zona` lo produce casi siempre MP2,5 de Padre Las Casas II: 297 de 360 días con `ICAP_zona > 100` (2021-2025, 82,5 %). MP10 no es origen de ningún día sobre 100.
- Desvío de tiempos: Calidad tarda 28,0 s en carga fría (sobre los 10 s). No se optimizó; candidato a iteración si el arquitecto lo pide.
- `data/raw/` tiene 13 archivos del 22-nov, anteriores al pull. El pull no los toca y las páginas no los leen.
