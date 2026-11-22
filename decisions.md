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

## 2. Datos

- **Fuentes públicas:**
  - SINCA: MP por estación, horario.
  - Open-Meteo: meteorología.
  - Nager.Date: feriados.
- **Bucket `sinca-data`:** `raw/`, `validated/` (pandera) y `quarantine/` (con `reason.json`), en Parquet particionado.
- **Ingesta diaria** a las 01:00 America/Santiago, para capturar el día anterior completo.
- **Backfill** desde 2021-01.

## 3. Arquitectura

| Pieza | Dónde | Cómo |
|---|---|---|
| Ingesta | AWS | Tarea Fargate a pedido, sin servicio, disparada por EventBridge Scheduler. DLQ en SQS |
| Entrenamiento | AWS | SageMaker Training Job (solo eso), lanzado con `boto3`, sin el SDK de SageMaker. Imagen ECR `sinca-train` con el código adentro y tag = SHA del commit |
| Resultados de entrenamiento | S3 → local | El job escribe métricas, parámetros y diagnósticos en `sinca-data/training/<run>/`. `scripts/import_run.py` los registra en el MLflow local |
| Campañas de experimentos | AWS | Step Functions: lista de configuraciones → `Map` con `createTrainingJob.sync` → resumen en S3. Lambda solo para lo que Step Functions no hace sola (p. ej., consolidar resultados). Diseño simple, con `MaxConcurrency` y timeouts. Se crea en el change que la necesite |
| Tracking | Local | MLflow en Docker (`./mlruns`) |
| Análisis | Local | Notebook o dashboard, según el caso |
| Desarrollo y tests | Local | Docker (`docker compose`, `make test`) |
| Producción | AWS | Inferencia diaria y reentrenamiento periódico. Se diseña cuando haya un modelo que lo justifique |

**No se usa:**
- SageMaker Studio ni Spaces;
- un servidor MLflow en AWS;
- OIDC ni CI/CD (hasta que haga falta).

## 4. Cuenta, región y credenciales

- **Cuenta personal**, región `us-east-1`.
- **Host:** usa el profile `desareca_dev` (Terraform y CLI).
- **Contenedores:** usan las llaves del usuario IAM `sinca-local` (mínimo privilegio), guardadas en `.env`.
- **Estado de Terraform:** bucket `desareca-tfstate`, key `forecast-sinca-aws/terraform.tfstate`, con `use_lockfile` nativo de S3. Sin tabla de locks. El bucket de estado y las llaves de `sinca-local` se crean fuera de Terraform.
- **IAM (002):** `sinca-local` sin `DeleteObject` y sin ECR/ECS; `iam:PassRole` solo del rol `sinca-training`. El rol `sinca-training` lee `validated/*` y lee/escribe `training/*`. Sus permisos se ajustan en 004 si hace falta.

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
| D5 | La falla de ingesta se detecta con la DLQ más `scripts/estado_datos.py`. El aviso por email (SNS) es opcional | 2026-11-22 |
| D6 | Modelos: arquitecto `claude-sonnet-5-5`, implementador `claude-haiku-5-5` (opencode v2.2.4) | 2026-11-22 |
| D7 | Código en `src/sinca/` | 2026-11-22 |
| D8 | El baseline cierra con un RMSE ponderado a ±2 % de la referencia (LightGBM 28.17, persistencia 31.09, test 2026-07-01 → 2026-10-04), o con una explicación si SINCA cambió los datos | 2026-11-22 |
| D9 | Campañas de experimentos con Step Functions (+ Lambda mínima), para dejar corridas largas en AWS | 2026-11-22 |

## 7. Plan de changes

1. `001-bootstrap`: documentos, agentes y entorno Docker local.
2. `002-infra-datos`: backend Terraform, S3, ECR e IAM (`sinca-local` y rol de Training Job).
3. `003-ingesta`: ECS, schedule, DLQ, scraper, validación, backfill y corrida diaria.
4. `004-baseline`: persistencia y LightGBM; Training Job e importación a MLflow.
5. `005-analisis-baseline`: si hace falta.
6. Después: fase 4 (AE + DMD/Koopman) y producción.
