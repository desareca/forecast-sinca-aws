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
  - **Test fijo:** 2026-01-01 → 2026-11-30. No se usa para elegir nada. El análisis por tramos del test se hace después, sobre las predicciones guardadas.
  - **Ventanas deslizantes** sobre 2021-01 → 2025-12: train 2 años, valid 1 mes, avance 1 mes (~36 ventanas).
  - Métricas por ventana (train y valid), su agregado (media ± desviación) y test.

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
| Entrenamiento | AWS | SageMaker Training Job (solo eso). **Un job por serie** (6 por campaña); la búsqueda de hiperparámetros corre dentro del job. `ml.m5.large` **on-demand** por defecto, spot configurable por campaña. Imagen ECR `sinca-train` (separada de `dev`, solo el extra `train`), tag = SHA del commit. En local solo pruebas cortas (`make train-smoke`) |
| Campañas de experimentos | AWS | Step Functions `sinca-campaign`: entrada {campaña, image_tag, corridas} → `Map` (`MaxConcurrency` 6) con `createTrainingJob.sync`. Una corrida que falla no tumba la campaña. Al final escribe solo `resumen.json` (estado por corrida) con integración S3 nativa. **Sin Lambda** mientras no haga falta |
| Resultados de entrenamiento | S3 → local | Fuente de verdad: `s3://sinca-data/training/<campaña>/` con `campaign.json`, `resumen.json`, `partition.parquet` y por run `params.json` (con SHA), `metrics.json`, `predictions.parquet` y `model.tar.gz`. `scripts/import_run.py` los baja y los registra en el MLflow local (experimento por campaña, run por serie; idempotente). MLflow se puede reconstruir desde S3 |
| Tracking | Local | MLflow en Docker (`./mlruns`) |
| Datos locales | Local | `scripts/pull_data.py` copia `validated/` y `quarantine/` de S3 a `data/` (solo lectura, no toca `raw/`) |
| Análisis | Local | Dashboard Streamlit + Plotly en Docker (`make dashboard`), lee `data/`. Un único dashboard: cada etapa agrega páginas. Sin servicio en AWS |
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
- **IAM (002):** `sinca-local` sin `DeleteObject` y sin ECR/ECS; `iam:PassRole` solo del rol `sinca-training`. El rol `sinca-training` lee `validated/*` y lee/escribe `training/*`. Sus permisos se ajustan en 005 si hace falta.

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
| D8 | Las cifras de la referencia (LightGBM 28.17, persistencia 31.09, test 2026-07-01 → 2026-10-04) son **solo informativas**: se reportan en ese tramo para comparar y, si difieren, se analiza la causa. No son criterio de cierre (ajustada 2026-11-27: antes ±2 %) | 2026-11-22 |
| D9 | Campañas de experimentos con Step Functions, para dejar corridas largas en AWS sin ocupar el PC. Lambda solo si hace falta (ajustada 2026-11-27: el resumen lo escribe Step Functions) | 2026-11-22 |
| D10 | Ingesta manual desde local (contenedor dev → `s3://sinca-data`): SINCA responde 403 a las IPs de AWS (verificado desde Fargate y CloudShell; desde IP local, 200). Se quitan de Terraform ECS, task definition, roles de tarea, schedule, DLQ y log group; se mantiene el ECR `sinca-scraper` | 2026-11-22 |
| D11 | Backfill 2021-01-01 → 2026-11-22 hecho en `sinca-data` (003). Las 6 series parten en 2021-01-01, sin duplicados. Cuarentena: 2.085 filas, casi todas `fuera_de_rango` de covariables (`rhum` 100–105, `pres` 800–888, `temp` bajo −30) y 2 picos de MP en Las Encinas; rangos aceptados sin cambios. Hueco real de SINCA en Ñielol pm10 (20–21 nov) | 2026-11-22 |
| D12 | Streamlit + Plotly como herramienta de análisis local: un único dashboard con páginas por etapa, que lee `data/` (copia de S3 vía `pull_data.py`). Sin notebooks de análisis ni servicio en AWS | 2026-11-23 |
| D13 | Los changes de dashboard son exploratorios: tramo base acotado + `## Iteraciones` que el operador llena y el implementador ejecuta sin pasar por el arquitecto (reglas en `AGENTS.md`). Una página, fuente de datos o dependencia nueva sí pasa por el arquitecto | 2026-11-23 |
| D14 | `004-dashboard-datos` cerrado (tag `004-dashboard-datos`). Hallazgos del EDA (`docs/eda.md`), a considerar en 005: **H1** cobertura de covariables desigual por estación (temperatura Padre Las Casas II 39 %; humedad PLC II 36 % y Las Encinas 4 %; radiación casi nula salvo Ñielol 24 %; NO/NO2/NOx solo PLC II; CO no está en Ñielol); **H2** huecos largos del target en Las Encinas (724 h dic-2022/ene-2023, 291 h ene/feb-2024, 118 h ago-2026, este último dentro de la ventana de test de D8); **H3** `ICAP_zona` lo origina MP2,5 de Padre Las Casas II en 297 de 360 días > 100 (82,5 %); MP10 en ninguno. El dashboard no imputa; imputar o excluir se decide en 006 | 2026-11-27 |
| D15 | Partición compartida: test fijo 2026-01-01 → 2026-11-30 (la fecha final se puede ajustar antes de correr); ventanas deslizantes 2021-01 → 2025-12 (train 2 años, valid 1 mes, avance 1 mes) | 2026-11-27 |
| D16 | Entrenamiento: un Training Job por serie, on-demand por defecto (spot configurable), sin Lambda; tuning nativo de SageMaker como opción futura si la búsqueda crece | 2026-11-27 |

## 7. Decisiones abiertas

| # | Tema | Opciones | Decide |
|---|---|---|---|
| O1 | Ingesta en producción | (a) GitHub Actions programado; (b) tarea local programada; (c) reintentar AWS (otra región o IP fija). Ojo: los runners de GitHub también son rangos de nube y podrían estar bloqueados; probar antes | Operador, cuando haya un modelo que lo justifique |

## 8. Plan de changes

1. `001-bootstrap`: documentos, agentes y entorno Docker local.
2. `002-infra-datos`: backend Terraform, S3, ECR e IAM (`sinca-local` y rol de Training Job).
3. `003-ingesta`: scraper, validación, backfill e incremental desde local; se quita de AWS la ingesta de la primera versión.
4. `004-dashboard-datos` (hecho): pull de S3 a `data/`, features y target (sin partición) y dashboard Streamlit con las páginas de Datos (Calidad, Series, Episodios, Relaciones); `docs/eda.md`. Exploratorio.
5. `005-entrenamiento-aws`: circuito de experimentos en AWS (imagen `sinca-train`, Step Functions, `campaign.py`, `import_run.py`) y partición compartida, probado con persistencia. Cierre: campaña de 6 series termina sola, queda en MLflow sin duplicar, métricas por ventana y test, y una corrida fallida no tumba la campaña.
6. `006-baseline`: LightGBM con búsqueda sobre el circuito del 005; decide los hallazgos H1-H3 (covariables por estación, huecos); página Modelos del dashboard.
7. Después: fase 4 (AE + DMD/Koopman) y producción.
