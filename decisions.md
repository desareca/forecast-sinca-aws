# Decisiones

Fuente de verdad de arquitectura. Lo que está acá no se vuelve a discutir salvo que el operador lo cambie. Si algo cambia al implementar, se actualiza aquí y no solo en el `design.md`.

## 1. Problema

- **Qué se predice:** calidad del aire (MP2.5 y MP10) en la zona saturada de Temuco y Padre Las Casas, con un **horizonte de 24 h**.
- **Estaciones:** Ñielol, Las Encinas y Padre Las Casas II.
- **6 series objetivo:** MP2.5 y MP10 en cada una de las 3 estaciones.
- **Target:** promedio móvil de 24 h a `t+24h`, es decir `mean(MP(t+1 … t+24))`, por serie.
- **`ICAP_zona`:** se deriva siempre en post-proceso. Es el máximo entre las 3 estaciones, calculado con la fórmula oficial para MP10 y MP2.5, tomando el peor de los dos contaminantes.
- **Métrica decisora:** RMSE ponderado por serie.
  - Peso: `w = 1 + α·max(0, y − umbral)`, con `α = 1`.
  - `umbral`: ancla ICAP 100 (MP10 = 150, MP2.5 = 50).
- **Partición (compartida por todos los modelos, D15):**
  - **Test fijo:** 2026-01-01 → 2026-11-22 (último día con datos). No se usa para elegir nada. El análisis por tramos del test se hace después, sobre las predicciones guardadas.
  - **Ventanas deslizantes** sobre 2021-01 → 2025-12: train 2 años, valid 1 mes, avance 1 mes. La primera valid es 2023-01, así que son 36 ventanas.
  - **Corte de 24 h:** el train termina 24 h antes del inicio de valid y de test (el target de la fila `t` mira hasta `t+24h`; sin corte, el train vería parte del futuro).
  - **Ajuste para el test:** con los 24 meses previos (2024-01 → 2025-12, menos el corte), no con toda la historia: los episodios han bajado con los años y la historia larga mete ruido.
  - **Tramo de referencia (informativo, D8):** 2026-07-01 → 2026-10-04, dentro del test.
- **Métricas (tabla larga `metricas.parquet`, D17):** `rmse`, `rmse_pond`, `mae`, `sesgo` y, desde 006, `rmse_picos` y `sesgo_picos` (D21), por serie y por ventana (train y valid), su agregado (media ± desviación), test y tramo de referencia. A nivel campaña: promedio de las 6 series y métricas del `ICAP_zona`.

## 2. Datos

- **Fuentes públicas:**
  - SINCA: MP por estación, horario.
  - Open-Meteo: meteorología.
  - Nager.Date: feriados.
- **Bucket `sinca-data`:** `raw/`, `validated/` (pandera) y `quarantine/` (con `reason.json`), en Parquet particionado.
- **Ingesta manual desde local** (SINCA bloquea las IPs de AWS, ver D10):
  - **Backfill** desde 2021-01, una sola vez.
  - **Incremental** desde la última fecha en `validated/` menos 2 días de solape, antes de entrenar. La fecha es la menor entre las 3 estaciones (con algún target no nulo). Con `validated/` vacío y sin `--from`, falla (exit 2).
  - **Alertas (exit 1, persisten):** más de 5 % de nulos en un target, último dato a más de 48 h (solo incremental) y cuarentena sobre 20 % (esta última no escribe `validated/`).
  - **Validación:** un target fuera de rango va a cuarentena; una covariable fuera de rango queda en NaN y se copia a cuarentena.
  - Sin ejecución diaria automática hasta resolver la ingesta de producción (O1).

## 3. Arquitectura

| Pieza | Dónde | Cómo |
|---|---|---|
| Ingesta | Local | Contenedor dev: `python -m sinca.ingest --out s3://sinca-data`, a mano. Escribe en `sinca-data` con las llaves de `sinca-local`. Producción: decisión abierta (O1) |
| Entrenamiento | AWS | SageMaker Training Job (solo eso). **Un job por serie** (6 por campaña; DMD, un job por campaña con run `zona`, D30); la búsqueda de hiperparámetros corre dentro del job. `ml.m5.large` **on-demand** por defecto, spot configurable por campaña. Imagen ECR `sinca-train` (separada de `dev`, solo el extra `train`), tag = SHA del commit. En local solo pruebas cortas (`make train-smoke`) |
| Campañas de experimentos | AWS | Step Functions `sinca-campaign`: entrada {campaña, image_tag, corridas} → `Map` (`MaxConcurrency` 6) con `createTrainingJob.sync`. Una corrida que falla no tumba la campaña. Al final escribe solo `resumen.json` (estado por corrida y `estado` global `COMPLETA`/`PARCIAL`/`FALLIDA`, calculado en un `Pass` JSONata) con integración S3 nativa. **Sin Lambda** mientras no haga falta. Las campañas no se borran: se descartan (D24) |
| Resultados de entrenamiento | S3 → local | Fuente de verdad: `s3://sinca-data/training/<campaña>/` con `campaign.json` (registra, por serie, último timestamp y filas de `validated/` al lanzar), `resumen.json`, `partition.parquet`, `metricas.parquet` y por run `params.json` (con SHA), `metrics.json`, `predictions.parquet`, `model.tar.gz` y, en LightGBM, `diagnostico.json`. `scripts/import_run.py` los baja, calcula los resúmenes y el `ICAP_zona` (D17), escribe `metricas.parquet` y registra en el MLflow local (experimento por campaña, run por serie y un run `_campaña`; idempotente). MLflow se puede reconstruir desde S3. Logs de los Training Jobs: retención de 30 días |
| Tracking | Local | MLflow en Docker (`./mlruns`) |
| Datos locales | Local | `scripts/pull_data.py` copia `validated/` y `quarantine/` de S3 a `data/` (solo lectura, no toca `raw/`) |
| Análisis | Local | Dashboard Streamlit + Plotly en Docker (`make dashboard`), lee `data/`. Un único dashboard: cada etapa agrega páginas (Datos en 004, Modelos en 008). Sin servicio en AWS |
| Desarrollo y tests | Local | Docker (`docker compose`, `make test`) |
| Producción | AWS | Inferencia diaria y reentrenamiento periódico. Se diseña cuando haya un modelo que lo justifique |

**No se usa:**
- ECS/Fargate, EventBridge Scheduler ni SQS para la ingesta (SINCA bloquea AWS; el ECR `sinca-scraper` se mantiene);
- SageMaker Studio ni Spaces;
- un servidor MLflow en AWS;
- OIDC ni CI/CD (hasta que haga falta).

## 4. Cuenta, región y credenciales

- **Cuenta personal**, región `us-east-1`.
- **Host:** usa el profile `desareca_dev` (Terraform y CLI).
- **Contenedores:** usan las llaves del usuario IAM `sinca-local` (mínimo privilegio), guardadas en `.env`.
- **Estado de Terraform:** bucket `desareca-tfstate`, key `forecast-sinca-aws/terraform.tfstate`, con `use_lockfile` nativo de S3. Sin tabla de locks. El bucket de estado y las llaves de `sinca-local` se crean fuera de Terraform.
- **IAM (002, ajustada en 005):** `sinca-local` sin `DeleteObject` y sin ECR/ECS. Desde 005 no crea Training Jobs ni pasa roles: puede iniciar y consultar solo la state machine `sinca-campaign` (`StartExecution`, `DescribeExecution`) y hacer `Describe`/`Stop` de los jobs `sinca-*`. El rol `sinca-training` lee `validated/*` (con `ListBucket` condicionado a ese prefijo, que cubre el chequeo de existencia del `Store`) y lee/escribe `training/*`. El rol de la state machine puede crear/consultar/detener jobs `sinca-*`, pasar `sinca-training` y escribir `training/*/resumen.json`.

## 5. Código

- **Paquete instalable** en `src/sinca/` (`pip install -e .`), importable desde notebooks, jobs y tests.
- **Proyecto de referencia:** `forecast-sinca-aws-ref` (carpeta local, sin git). Se toma código e ideas revisándolos, no se copia a ciegas. No es una versión anterior de este proyecto.

## 6. Decisiones cerradas

| # | Decisión | Fecha |
|---|---|---|
| D1 | Repo `desareca/forecast-sinca-aws` desde cero; `forecast-sinca-aws-ref` solo como referencia | 2026-11-22 |
| D2 | Estado de Terraform en `desareca-tfstate`, key `forecast-sinca-aws/`, sin DynamoDB | 2026-11-22 |
| D3 | Backfill desde cero (no hay datos previos) | 2026-11-22 |
| D4 | Lanzar un Training Job o una ejecución de Step Functions es una parada `[OPERADOR]` | 2026-11-22 |
| D5 | La falla de ingesta se detecta con el código de salida (`RESULTADO exit=<n>`), las alertas de completitud y oportunidad, y `scripts/estado_datos.py`. Sin DLQ ni aviso por email mientras la ingesta sea manual (ajustada: antes DLQ + `estado_datos`) | 2026-11-22 |
| D6 | Modelos: arquitecto `claude-sonnet-5-5`, implementador `claude-haiku-5-5` (opencode v2.2.4) | 2026-11-22 |
| D7 | Código en `src/sinca/` | 2026-11-22 |
| D8 | Las cifras de la referencia (persistencia **27.14** y LightGBM **28.36**, `rmse_pond` medio de las 6 series en test 2026-07-01 → 2026-10-04, todas las filas válidas de cada modelo; LightGBM 28.17 es sobre filas comunes con DMD) son **solo informativas**: se reportan en ese tramo para comparar y, si difieren, se analiza la causa. No son criterio de cierre (ajustada 2026-11-27: antes ±2 %; el 31.09 anterior era DMD GRU, no persistencia) | 2026-11-27 |
| D9 | Campañas de experimentos con Step Functions, para dejar corridas largas en AWS sin ocupar el PC. Lambda solo si hace falta (ajustada 2026-11-27: el resumen lo escribe Step Functions) | 2026-11-22 |
| D10 | Ingesta manual desde local (contenedor dev → `s3://sinca-data`): SINCA responde 403 a las IPs de AWS (verificado desde Fargate y CloudShell; desde IP local, 200). Se quitan de Terraform ECS, task definition, roles de tarea, schedule, DLQ y log group; se mantiene el ECR `sinca-scraper` | 2026-11-22 |
| D11 | Backfill 2021-01-01 → 2026-11-22 hecho en `sinca-data` (003). Las 6 series parten en 2021-01-01, sin duplicados. Cuarentena: 2.085 filas, casi todas `fuera_de_rango` de covariables (`rhum` 100–105, `pres` 800–888, `temp` bajo −30) y 2 picos de MP en Las Encinas; rangos aceptados sin cambios. Hueco real de SINCA en Ñielol pm10 (20–21 nov) | 2026-11-22 |
| D12 | Streamlit + Plotly como herramienta de análisis local: un único dashboard con páginas por etapa, que lee `data/` (copia de S3 vía `pull_data.py`). Sin notebooks de análisis ni servicio en AWS | 2026-11-23 |
| D13 | Los changes de dashboard son exploratorios: tramo base acotado + `## Iteraciones` que el operador llena y el implementador ejecuta sin pasar por el arquitecto (reglas en `AGENTS.md`). Una página, fuente de datos o dependencia nueva sí pasa por el arquitecto | 2026-11-23 |
| D14 | `004-dashboard-datos` cerrado (tag `004-dashboard-datos`). Hallazgos del EDA (`docs/eda.md`), a considerar en 005: **H1** cobertura de covariables desigual por estación (temperatura Padre Las Casas II 39 %; humedad PLC II 36 % y Las Encinas 4 %; radiación casi nula salvo Ñielol 24 %; NO/NO2/NOx solo PLC II; CO no está en Ñielol); **H2** huecos largos del target en Las Encinas (724 h dic-2022/ene-2023, 291 h ene/feb-2024, 118 h ago-2026, este último dentro de la ventana de test de D8); **H3** `ICAP_zona` lo origina MP2,5 de Padre Las Casas II en 297 de 360 días > 100 (82,5 %); MP10 en ninguno. El dashboard no imputa; imputar o excluir se decide en 006 | 2026-11-27 |
| D15 | Partición compartida: test fijo 2026-01-01 → 2026-11-22 (último día con datos; sin incremental previo); ventanas deslizantes 2021-01 → 2025-12 (train 2 años, valid 1 mes, avance 1 mes; 36 ventanas desde 2023-01). El train termina 24 h antes de valid y de test. El modelo del test se ajusta con los 24 meses previos (2024-01 → 2025-12, menos el corte): los episodios han bajado con los años y entrenar con toda la historia mete ruido (ajustada 2026-11-27) | 2026-11-27 |
| D16 | Entrenamiento: un Training Job por serie (ajustada por D30: los modelos multiserie usan un job por campaña), on-demand por defecto (spot configurable), sin Lambda; tuning nativo de SageMaker como opción futura si la búsqueda crece | 2026-11-27 |
| D17 | Métricas en tabla larga `metricas.parquet` (`campaña, serie, ventana, tramo, métrica, valor, n`), tramo ∈ {train, valid, test, ref}; métricas iniciales `rmse`, `rmse_pond`, `mae`, `sesgo` (extensible). Cada job escribe sus filas en `metrics.json`; `import_run.py` las junta y agrega: por serie (media ± sd de ventanas y test), por campaña (promedio de las 6 series en valid y test) y por ventana (promedio de las 6 series), y la guarda en S3 y en el run `_campaña` de MLflow. **`ICAP_zona` de campaña** (serie `icap_zona`, en valid, test y ref): `sinca.ingest.icap` sobre real y predicho, solo en horas con las 6 series completas (si una corrida falló, no se calcula y se anota); `rmse` del `ICAP_zona` horario y, por día (`ICAP_zona > 100`, definición de `dashboard/calc/episodes.py`), recall y precisión de episodios | 2026-11-27 |
| D18 | Nombres: id de campaña `<nombre>-<yyyymmdd>-<hhmm>` (minúsculas, dígitos y guiones; máx. 40 caracteres), usado como nombre de la ejecución de Step Functions y prefijo `training/<campaña>/`. Run = slug de serie: `pm25-plc2`, `pm10-plc2`, `pm25-nie`, `pm10-nie`, `pm25-enc`, `pm10-enc`; más `zona` (D30) para los modelos multiserie. Training Job = `sinca-<campaña>-<slug>` (máx. 56 de los 63 permitidos). Prefijo `sinca-` obligatorio: los permisos IAM se atan a `sinca-*` | 2026-11-27 |
| D19 | **Regla B (resuelve H1 de D14).** Modelo A: todas las features de `build_features`. Modelo B: A sin las features con cobertura < 50 % de filas con dato en el periodo de ajuste del test (2024-01 → 2025-12, menos el corte), por estación y calculado por código (no lista fija). El conjunto excluido es fijo por serie y vale en las 36 ventanas y en el test. Sin imputación (LightGBM maneja NaN). Medido hoy: PLC II `temp`, `rhum`, `glob`; Las Encinas `rhum` (10 %) y `glob`; Ñielol `glob`. H2 (huecos del target) sin tratamiento: las filas sin target no se usan | 2026-11-27 |
| D20 | **H4 (hallazgo): `boundary_layer_height` viene nulo de 2024-01 a 2024-06 en las 3 estaciones.** Verificado contra la Archive API de Open-Meteo: el origen devuelve null, no es un fallo de ingesta. Cae en 6 de los 24 meses del ajuste del test. Se acepta: A y B lo llevan y LightGBM maneja el NaN. Buscar otra fuente sería otro change | 2026-11-27 |
| D21 | **Métricas de picos** (se suman a D17, en todas las campañas, persistencia incluida): `rmse_picos` y `sesgo_picos` sobre las horas con `y > umbral` (MP2.5 50, MP10 150, estricto). Cada métrica lleva su propio `n`. Una ventana sin picos no escribe valor y la media por serie usa solo las ventanas con picos | 2026-11-27 |
| D22 | **LightGBM (006).** Un job por serie. Búsqueda aleatoria de ~20 configuraciones dentro del job, con semilla fija: A y B prueban las mismas. Rangos del §9 de la referencia, más `n_estimators` y `learning_rate` dentro de la búsqueda. **Sin early stopping, sin validación interna y sin refit con iteración**: la selección usa la media de `rmse_pond` de las 36 ventanas valid, que cubren todas las estaciones del año. Ajuste con pesos `w` (los de `rmse_pond`). La mejor configuración se reentrena con 2024-2025 y se evalúa en el test; un solo modelo fijo durante los 11 meses del test, así que se espera test peor que valid (la referencia vio el mismo desfase). Diagnóstico por serie que no decide: importancia de variables y las configuraciones con su error en valid | 2026-11-27 |
| D23 | **Comparación entre campañas por horas comunes.** Las horas comunes son la intersección, por serie y `timestamp`, de las predicciones de las campañas comparadas (persistencia, A, B). Se reportan métricas con todas las horas de cada modelo y con las comunes; **la decisión usa las comunes**. Referencia informativa de LightGBM: 28.36 (todas las filas válidas de la referencia; 28.17 es sobre filas comunes con DMD), no comparable de forma pareja (ajustada hasta junio 2026) | 2026-11-27 |
| D24 | **Nunca se borra de S3; se descarta.** `training/<campaña>/descartes.json` (aparte de `campaign.json`, que no se toca): `{"campana": {motivo, fecha} \| null, "runs": {"<slug>": {motivo, fecha}}}`. Se escribe con `campaign.py descartar <campaña> [--run <slug>] --motivo "..."` (`[OPERADOR]`, solo S3); luego `import_run.py` reconcilia la copia local y MLflow (borra o restaura). `import_run`, `compare` y el dashboard (`008`) ignoran lo descartado por defecto; `--incluir-descartes` lo incluye. Un run descartado deja su campaña sin promedio ni `icap_zona` (D17). Deshacer: editar `descartes.json` (bucket versionado) y reimportar. `resumen.json` trae `estado`: `COMPLETA`, `PARCIAL` (alguna falló) o `FALLIDA` (ninguna terminó bien); las campañas anteriores no lo tienen. Hallazgo: en Step Functions, `$.resultados[*]` dentro de un intrínseco no produce array; el estado se calcula con JSONata. Descartadas: `lightgbm-a-20261128-0016` y `lightgbm-b-20261128-0018` (timeout) y la campaña de verificación `pers-corta` | 2026-11-28 |
| D25 | **Promedio de las métricas de picos en el dashboard (008).** La fila promedio de `rmse_picos` y `sesgo_picos` es la media de las series con valor, mostrada `x (k/6)` (k = series, no ventanas). Difiere del promedio de `metricas.parquet` (D17, D21), que exige las 6 series: en valid solo 2 de las 36 ventanas lo cumplen y en test no existe (MP10 Ñielol sin picos). Es comparable entre modelos con horas comunes, porque los picos se definen sobre `y_true`. En `rmse_pond` y las demás métricas coincide con `metricas.parquet` | 2026-11-28 |
| D26 | **Dashboard de Modelos (008).** Selector: campañas con `metricas.parquet` y `resumen.json`, sin descartes (D24) ni estado `FALLIDA`. Horas comunes al vuelo con `sinca.train.compare` (con una sola campaña equivale a todas). La sd de valid es la dispersión entre las 36 ventanas (`ddof=1`), no la incertidumbre de la media: es grande (15–18 en `rmse_pond`) porque el error de invierno triplica al de verano. Diagnóstico muestra cada bloque solo si viene en `diagnostico.json`; el análisis DMD/Koopman irá en Fase 4. **Hallazgo:** `resumen.json` viene doble codificado (un string JSON que contiene el JSON) y las campañas previas a 007 no traen `estado`; el dashboard decodifica y deriva el estado de `corridas` con las reglas de D24. El origen no se corrige aquí | 2026-11-28 |
| D27 | **Fase 4 por pasos.** Primero `009-dmd` (DMD sin AE); después AE+DMD, con su forma por definir (secuencial o conjunta; si es conjunta, la reconstrucción se evalúa dentro de ese change). El dashboard de Fase 4 va en un change posterior. Koopman con observables o K entrenable se decide después de AE+DMD | 2026-11-28 |
| D28 | **Modelo 009.** DMD autónomo `x_{t+1} = K·x_t`. Estado = las 6 series de MP con `h` retardos, reducido por SVD a rango `r`. Escala original con z-score (media y desviación del train de cada ventana); sin `log1p` por ahora. Los huecos ≤ 4 h se interpolan linealmente (con máscara) y alimentan el estado. En los pares de ajuste del train, cualquier valor del estado puede ir interpolado. **En el estado inicial del rollout (regla estricta, corregida 2026-11-28), la fila `t` debe estar observada en las 6 series**; los retardos pueden ir interpolados, porque sus huecos cerraron antes de `t` y no usan datos posteriores. Un estado con un hueco > 4 h no se usa. El target y las métricas usan solo datos reales; las filas sin target no se evalúan. Predicción = promedio de los 24 pasos desnormalizados, una por hora | 2026-11-28 |
| D29 | **Búsqueda DMD.** 48 = `h` {24, 48, 72} × `r` {16, 32, 64, 128} × control {exacto, recorte, ridge ε=1e-4, ridge ε=1e-2}; el control entra en la búsqueda. Recorte: tras ajustar, los λ con \|λ\| > 1 se llevan a módulo 1 y se rearma K. Ridge relativo λ = ε·σ₁². `r` con tope en la dimensión del estado. Selección común para las 6 series: menor media de `rmse_pond` (6 series × 36 ventanas valid); LightGBM sigue seleccionando por serie (D22 no cambia). Test ajustado con 2024-2025 (D15). Dos campañas: sin pesos y con pesos (mínimos cuadrados ponderados; cada par lleva `w` = máx. de los `w` de D17 de las 6 series en `t+1`, en µg/m³, umbral 50 MP2.5 / 150 MP10) | 2026-11-28 |
| D30 | **Circuito multiserie.** Un job por campaña, run `zona` (se agrega a D18), que escribe las 6 carpetas `<slug>/` con el formato actual. Ajusta D16. `import_run` acepta un run que trae 6 series. Descartes (D24) solo de campaña completa en campañas multiserie. `ml.m5.2xlarge`, on-demand, `max_runtime_s` provisorio 3600; el definitivo es el tiempo de `train-smoke` × 3 (se cobra el tiempo real, no el tope) | 2026-11-28 |
| D31 | **Modos (diagnóstico, sin forzarlos).** En `zona/`: `modos.parquet` (ventana, familia, semilla, réplica, λ, período, vida media, peso por serie) de las 37 ventanas; peso de cada modo por temporada; configs (las 48 con su puntaje); `operadores.npz`. Bootstrap por bloques de 7 días, ~100 réplicas, en 2023-01, 2025-01 y test, en el mismo job, después de la selección y solo con la configuración elegida. Módulo común reutilizable en AE+DMD. El emparejamiento y el conteo de modos se hacen en local (Fase 4). Regularizar hacia la ventana anterior queda como iteración, solo si los modos salen inestables. GEC = ventana de gestión de episodios críticos, 1 abr–15 sep (`gec_window` de `build_features`); peso por temporada = energía media de la amplitud de cada modo (\|b_k(t)\|²) en horas GEC frente al resto, por ventana y con el K de la ventana; no se ajustan DMD separados por temporada. Con pesos, la SVD y los modos son los del sistema ponderado: los modos de `dmd-sin-pesos` y `dmd-con-pesos` no se comparan como el mismo sistema. Semilla = 0 fija (el DMD no tiene azar; la columna queda para AE+DMD); réplica 0 = ajuste original y 1…B = bootstrap, con la semilla del remuestreo en `params.json` | 2026-11-28 |
| D32 | **Clasificación del `ICAP_zona`** (episodio diario > 100, D17): se extiende con matriz de confusión, accuracy y F1 (recall y precisión ya están). Aplica a todas las campañas; persistencia, A y B se reimportan sin reentrenar (actualizan `metricas.parquet` en S3 y local; sus runs de MLflow ya existen y no se actualizan, así que el MLflow del baseline no tendrá las métricas de clasificación: la fuente es `metricas.parquet`). Es el criterio más importante para el usuario; 009 es comparativo y no exige ganar | 2026-11-28 |

## 7. Decisiones abiertas

| # | Tema | Opciones | Decide |
|---|---|---|---|
| O1 | Ingesta en producción | (a) GitHub Actions programado; (b) tarea local programada; (c) reintentar AWS (otra región o IP fija). Ojo: los runners de GitHub también son rangos de nube y podrían estar bloqueados; probar antes | Operador, cuando haya un modelo que lo justifique |

## 8. Plan de changes

1. `001-bootstrap`: documentos, agentes y entorno Docker local.
2. `002-infra-datos`: backend Terraform, S3, ECR e IAM (`sinca-local` y rol de Training Job).
3. `003-ingesta`: scraper, validación, backfill e incremental desde local; se quita de AWS la ingesta de la primera versión.
4. `004-dashboard-datos` (hecho): pull de S3 a `data/`, features y target (sin partición) y dashboard Streamlit con las páginas de Datos (Calidad, Series, Episodios, Relaciones); `docs/eda.md`. Exploratorio.
5. `005-entrenamiento-aws` (hecho): circuito de experimentos en AWS (imagen `sinca-train`, Step Functions, `campaign.py`, `import_run.py`) y partición compartida, probado con persistencia. Cierre: campaña de 6 series termina sola, queda en MLflow sin duplicar, métricas por ventana y test, y una corrida fallida no tumba la campaña.
6. `006-baseline` (hecho): persistencia (con las métricas nuevas), LightGBM A y B con búsqueda sobre el circuito del 005, métricas de picos, script de comparación por horas comunes y tabla resumen en `EXPERIMENT-LOG`. Decide H1 (D19) y acepta H4 (D20). Criterio de cierre: las 3 campañas terminan solas en AWS, métricas completas y tabla con conclusión; no se exige que LightGBM gane a la persistencia.
7. `007-descartes` (hecho): descartar campañas o runs sin borrar de S3 (D24) y `estado` global en `resumen.json`. No estaba en el plan original; se agregó tras las campañas caídas por timeout del 006.
8. `008-dashboard-modelos` (hecho): sección Modelos del dashboard con 5 páginas (Resumen, Ventanas, Test, Episodios, Diagnóstico). Lee `data/training/`, respeta los descartes y compara por horas comunes al vuelo (D23). Exploratorio, 14 iteraciones. Agrega D25 y D26.
9. `009-dmd`: DMD con retardos sobre las 6 series como un solo sistema (D28–D32), run `zona`, modos con bootstrap, métricas de clasificación del `ICAP_zona` y comparación con persistencia y LightGBM. Cierre: 2 campañas (sin pesos y con pesos) terminan solas en AWS y tabla comparativa con conclusión; no se exige ganar.
10. Después: AE + DMD (forma por definir, D27), dashboard de Fase 4, decisión sobre Koopman, y producción.
