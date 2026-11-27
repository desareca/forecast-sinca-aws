## Context

Hoy hay datos validados en `s3://sinca-data`, `build_features` (004) y la infraestructura base (002: bucket, ECR `sinca-train` vacío, rol `sinca-training`, usuario `sinca-local`). No hay código de entrenamiento, ni state machine, ni partición. `decisions.md` ya fija D15 (partición), D16 (un job por serie), D17 (métricas) y D18 (nombres); este diseño solo los aterriza.

Hechos del terreno:
- Los `timestamp` de `validated/` son tz-aware (`America/Santiago`). Los límites de mes se miden en hora local; el corte de 24 h, en horas absolutas.
- `dashboard/data.py` importa streamlit, así que `train/` trae su propio lector de `validated/` (por `Store`). No se refactoriza el dashboard.
- El host tiene Python 3.13 pero sin dependencias del proyecto y sin `make`. `campaign.py build` usa solo la librería estándar; `start`/`status` corren en el contenedor dev (llaves de `sinca-local` de `.env`).
- Cuotas `ml.m5.large` para training: 20 on-demand, 10 spot (revisadas).
- El log group `/aws/sagemaker/TrainingJobs` no existe todavía: Terraform lo puede crear con retención.

## Goals / Non-Goals

**Goals:** circuito completo y probado con persistencia: partición, métricas, runner local y en AWS, campaña en Step Functions, import a MLflow con agregados e `ICAP_zona`.

**Non-Goals:** LightGBM, búsqueda, features H1-H3, página Modelos, tuning nativo, Lambda, ejecución diaria, refactor del dashboard.

## Decisions

1. **Módulos (`src/sinca/train/`).** `partition.py`, `metrics.py`, `persistence.py`, `config.py`, `data.py`, `runner.py`, `sagemaker.py` (adaptador del contrato), `aggregate.py` (resúmenes e `ICAP_zona`; solo lo usa `import_run.py`). Cada modelo futuro es una función `ajustar y predecir` registrada por nombre en `config.py`.

2. **Partición (D15), solo como función pura.**
   - Ventana de valid = un mes calendario local, de 2023-01 a 2025-12 (36). Train = `t` desde `valid_ini − 24 meses` hasta `valid_ini − 24 h` (inclusive). El target de `t` llega a `t+24 h`; sin el corte, el train vería parte de valid.
   - Test: `t` desde 2026-01-01 hasta 2026-11-22 (día completo). Ajuste del test: `t` desde 2024-01-01 hasta 2025-12-31 00:00 (= `test_ini − 24 h`). Tramo `ref`: 2026-07-01 → 2026-10-04 (día completo), subconjunto del test.
   - `partition.parquet`: tabla larga `ventana, tramo, ini, fin` (`fin` inclusive). Ventanas `2023-01`…`2025-12` con tramos `train` y `valid`; ventana `test` con tramos `train` (ajuste), `test` y `ref`. Son 75 filas.
   - Todas las corridas de una campaña usan el `partition.parquet` que sube `campaign.py start`; el job no recalcula.

3. **Persistencia.** `ŷ(t) = mean(y(t−23 … t))` sobre la grilla horaria completa, con las 24 horas presentes (igual que la referencia). Si falta alguna, no hay predicción y la fila no se evalúa. No hay ajuste: las métricas `train` son las de la regla sobre las filas de ese tramo. `metrics.json` informa filas totales y evaluadas por tramo; `n` de cada métrica es el número de filas evaluadas. En 006 la regla de "filas comunes" con LightGBM se decide (los huecos H2 hacen que no coincidan).

4. **Métricas (D17).** `rmse`; `rmse_pond = sqrt(Σ w·e² / Σ w)` con `w = 1 + α·max(0, y − umbral)`, `α = 1`, umbral = ancla ICAP 100 de `ingest.icap` (MP10 150, MP2.5 50); `mae`; `sesgo = media(ŷ − y)`. Registro `nombre → función`, para agregar métricas sin tocar el resto.
   - `metrics.json` de un run: lista de filas `ventana, tramo, metrica, valor, n` (la campaña y la serie van en el encabezado).
   - `predictions.parquet`: `ventana, tramo (valid|test), timestamp, y_true, y_pred`. `ref` no se duplica: se recorta del test.

5. **Resúmenes (`import_run.py`).** Escribe `metricas.parquet` (`campaña, serie, ventana, tramo, métrica, valor, n`) con:
   - filas base de cada run;
   - por serie: `ventana = media | sd` sobre las 36 ventanas, en `train` y `valid`;
   - serie `_campana`: promedio de las 6 series por ventana, `media` de ventanas en `valid`, `test` y `ref`.
   Solo se calcula con las 6 series presentes y OK; si falta una, se omiten y el run `_campaña` lleva el tag `incompleta` con el motivo. Mismo criterio para `icap_zona`.

6. **`ICAP_zona` de campaña.** Se arma desde las `predictions.parquet` de las 6 series, por `timestamp`, solo en horas con las 6 completas.
   - `y_true` e `y_pred` ya son promedios de 24 h: se aplica `icap_array` por contaminante, sin otra media móvil, y se toma el máximo.
   - Serie `icap_zona`: `rmse` horario por ventana (`valid`, con `media`/`sd`), `test` y `ref`.
   - Episodios por día: la fila de las 23:00 locales del día D−1 tiene como target el promedio del día calendario D, así que cada fila de esa hora es un día. Episodio = `ICAP_zona > 100` (umbral de `dashboard/calc/episodes.py`). `recall = TP/(TP+FN)` y `precision = TP/(TP+FP)`, sobre los días agrupados de cada tramo (`ventana = total` en valid; `test`; `ref`). `n` = denominador. Si el denominador es 0, no se escribe la fila.
   - Diferencia con `episodes.py`: aquí se exigen las 24 h completas del día (allá bastan 18).

7. **Contrato del job.** El adaptador `sagemaker.py` lee `/opt/ml/input/config/hyperparameters.json` (los valores llegan codificados como JSON, hay que decodificarlos): `campaign_uri` y `run`. Lee `campaign.json` y `partition.parquet` del mismo prefijo, y los datos de `validated/` con el `Store`; no hay canales de entrada. Escribe en `training/<campaña>/<run>/` (`params.json` con SHA y config, `metrics.json`, `predictions.parquet`). Ante cualquier error valida, escribe `/opt/ml/output/failure` y sale con código distinto de 0. La config se valida dentro del job (modelo o serie inexistente), no en `campaign.py start`: así la campaña de fallo prueba el circuito real. El mismo `runner` corre en local con `--data`/`--out` (carpeta o `s3://`). El SHA llega por `ARG GIT_SHA` al construir la imagen.
   - `model.tar.gz`: SageMaker escribe en `S3OutputPath/<job>/output/`. Se fija `S3OutputPath = training/<campaña>/_sagemaker/`; con persistencia no hay modelo que importar.

8. **Imagen y extras.** `docker/train.Dockerfile`: `python:3.12-slim`, `pip install ".[train]"`, `ENTRYPOINT` el adaptador (SageMaker pasa el argumento `train`, se ignora). Extra `train`: pandas, numpy, pyarrow, boto3, tzdata (sin pandera ni requests). Extra `dev` suma `mlflow==3.1.0` (igual al servidor). `make train-smoke`: construye y corre la imagen sobre `data/` con un `hyperparameters.json` de prueba y salida local.

9. **`campaign.py`.**
   - Spec versionada en `campaigns/<nombre>.json`: `nombre`, `modelo`, `params`, `series` (`todas` o slugs), `instancia` (`ml.m5.large`), `spot` (`false`), `max_runtime_s`, y opcional `corridas` explícitas (para la campaña de fallo).
   - `build`: falla si el árbol git está sucio; construye `sinca-train:<SHA12>` con `GIT_SHA`; imprime los comandos de push (los corre el operador).
   - `start <spec> --image-tag <tag>`: arma el id `<nombre>-<yyyymmdd>-<hhmm>` (hora local, máx. 40 caracteres, `[a-z0-9-]`); rechaza un prefijo `training/<campaña>/` que ya exista; sube `campaign.json` y `partition.parquet`; inicia la ejecución con ese id como nombre. `campaign.json` trae la config por corrida, el tag y SHA, y por serie el último timestamp y las filas no nulas de `validated/` al lanzar. El tag es obligatorio: si el HEAD cambió después del build, el operador usa el que imprimió `build`.
   - `status <campaña>`: estado de la ejecución y, por corrida, el estado del Training Job (`DescribeTrainingJob`).
   - El ARN de la state machine se arma con `sts get-caller-identity`; no se escribe el Account ID en ningún archivo.

10. **State machine `sinca-campaign` (Standard).** Definición en `infra/sfn/campaign.asl.json.tftpl`, renderizada por Terraform (el URI del repo ECR sale del recurso, sin Account ID).
    - `Map` sobre `corridas`, `MaxConcurrency` 6. Por corrida, un `Choice` según `spot` hacia dos tareas `createTrainingJob.sync` (on-demand o spot con `MaxWaitTimeInSeconds`); nombre `sinca-<campaña>-<slug>`; `MaxRuntimeInSeconds` de la entrada; hiperparámetros `campaign_uri` y `run`.
    - `Catch States.ALL` → estado `FAILED` con error y causa recortada; éxito → `SUCCEEDED`. Sin reintentos (las fallas son deterministas).
    - Al final, `aws-sdk:s3:putObject` escribe `training/<campaña>/resumen.json` con `{campana, corridas: [{run, estado, job, error, causa}]}`.
    - Rol propio: `CreateTrainingJob`, `DescribeTrainingJob`, `StopTrainingJob`, `ListTags` y `AddTags` sobre `training-job/sinca-*`; `iam:PassRole` solo de `sinca-training` (condición de servicio); `events:PutTargets/PutRule/DescribeRule` sobre la regla gestionada `StepFunctionsGetEventsForSageMakerTrainingJobsRule` (requisito de `.sync`); `s3:PutObject` solo sobre `training/*/resumen.json`.

11. **IAM de `sinca-local` y logs.** `sinca-local` pierde `CreateTrainingJob`, `AddTags` y `iam:PassRole`; conserva `Describe`/`Stop`/`List` de jobs `sinca-*` y logs; gana `states:StartExecution` y `states:DescribeExecution` sobre esa state machine (el ARN de ejecución es determinista: nombre = campaña). `sinca-training` no cambia: su `ListBucket` con `s3:prefix` en `validated/*` y `training/*` cubre el chequeo de existencia del `Store` (`list` con `Prefix = clave`); se confirma con el primer job real. Log group `/aws/sagemaker/TrainingJobs` creado por Terraform con retención de 30 días.

12. **MLflow (`import_run.py`).** `import_run.py <campaña>` baja `training/<campaña>/` (sin `model.tar.gz` ni `_sagemaker/`) a `data/training/<campaña>/`, calcula y sube `metricas.parquet`, y registra: experimento = campaña; un run por serie (params de `params.json`; métricas agregadas como escalares y las de cada ventana como serie por paso; `metricas.parquet` como artefacto) y el run `_campaña`. Cada run lleva el tag `sinca.run_key = <campaña>/<slug>`; si ya existe, se omite (idempotente). Un run fallido en `resumen.json` queda como run `FAILED` con su error. `metricas.parquet` se sube a S3 solo si no existe; si ya existe y los datos son iguales no se escribe, y si difieren falla salvo con `--forzar` (sobrescribir en S3 es parada `[OPERADOR]`).

**Cambios a `decisions.md`:** ya aplicados (D15, D17, D18, §1, §3, §4). Al cerrar, el arquitecto anota los resultados y hallazgos.

## Risks / Trade-offs

- [Imagen sin empujar o tag equivocado: fallan los 6 jobs de golpe] → `start` exige `--image-tag`; el fallo queda en `resumen.json`; `status` lo muestra rápido.
- [Faltan permisos de `.sync` o PassRole: la ejecución falla al primer task] → se ejerce primero la campaña de fallo (2 jobs); se valida la definición con `validate-state-machine-definition` antes del apply.
- [Nombre de job sobre 63 caracteres o repetido] → `start` valida largo y caracteres; el id lleva fecha y hora.
- [Horario de verano cambia la longitud de un día] → el corte y los lags son en horas absolutas; el día D de episodios puede tener 23 o 25 h, efecto despreciable y anotado.
- [Huecos del target (H2) dejan filas sin predicción] → se informa filas evaluadas; la comparación 1 a 1 se decide en 006.
- [`mlflow` 3.1.0 es pesado en la imagen dev] → solo dev; la imagen `train` no lo trae.
- [Re-importar tras cambiar el código de agregación deja `metricas.parquet` de S3 distinto del recalculado] → `import_run.py` falla y pide `--forzar`, que es del operador.
- [Spot implementado pero no ejercido en AWS] → queda como camino configurable; se prueba cuando el operador lo pida.

## Open Questions

- ¿Se ejerce spot con 1 job en 005? Por defecto no (no está en el criterio de cierre).
