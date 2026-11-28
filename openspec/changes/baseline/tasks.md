## Tramo 1 - Métricas de picos y modelo por ventana

- [x] 1.1 `src/sinca/train/metrics.py` (design 2): `rmse_picos` y `sesgo_picos` sobre `y > umbral` (estricto), `evaluate` devuelve `{métrica: (valor, n)}` y se expone `weights(y, umbral)`. Tests: caso del spec (real `[10, 200, 60]`, predicho `[10, 100, 60]`), real igual al umbral y sin picos (valor nulo, `n` 0).
- [x] 1.2 `config.py` y `runner.py` (design 1): el modelo pasa a `(frame, tabla, params, pollutant) -> (predicciones por (ventana, tramo), diagnóstico)`. Adaptar la persistencia (predice una vez y recorta), escribir el `n` de cada métrica y `diagnostico.json` si el modelo lo entrega. Test con un modelo falso que ajusta una predicción distinta por ventana.
- [x] 1.3 `aggregate.py`: comprobar que los valores nulos no entran en `media` ni `sd`. Test: 10 de 36 ventanas con picos dan `media` de 10 y `n` = 10; `_campana` sigue exigiendo las 6 series.
- [x] 1.4 Regresión de la persistencia: correr el runner sobre `data/` con las 6 series (salida local) y verificar `rmse_pond` medio en `ref` = 26.62 (por serie 23.51, 30.40, 19.24, 29.05, 25.23 y 32.31). Anotar las 6 cifras y las de picos en el traspaso.
- [x] 1.5 Correr `make test`.

> Traspaso: Tramo 1 cerrado: métricas de picos con `n` propio, runner por ventana con `diagnostico.json` y regresión de la persistencia. `rmse_pond` ref por serie: pm10-enc 23.51, pm25-enc 30.40, pm10-nie 19.24, pm25-nie 29.05, pm10-plc2 25.23, pm25-plc2 32.31 (media 26.62); picos solo en MP2.5: PLC II 31.94 (n=395), Ñielol 34.45 (215), Las Encinas 30.79 (346), sesgo_picos -16 a -20; MP10 sin picos.
> `make test` no existe en el host PowerShell: se corrió `docker compose run --rm dev pytest -q` (225 passed). Sigue el Tramo 2 (LightGBM: imagen, features y ajuste).

## Tramo 2 - LightGBM: imagen, features y ajuste

- [x] 2.1 Agregar `lightgbm>=4.3,<5` al extra `train` de `pyproject.toml`; `docker/dev.Dockerfile` instala también `train`; `libgomp1` en `dev.Dockerfile` y `train.Dockerfile` (`apt-get install -y --no-install-recommends`). Reconstruir (`make build`) y verificar `python -c "import lightgbm"` en dev.
- [x] 2.2 `src/sinca/train/lgbm.py`, features (design 3): `excluded_features(frame, ini, fin, min_cobertura)` por código sobre todas las `FEATURE_COLUMNS`, con la cobertura de cada una. Tests: cobertura 0, 0,1 y 0,75 con un frame sintético; solo cuentan filas entre 2024-01-01 y 2025-12-31 00:00.
- [x] 2.3 `lgbm.py`, ajuste de una ventana (design 4): `lgb.train` con pesos `metrics.weights`, `bagging_freq=1`, `seed`, `deterministic`, `force_row_wise`, NaN sin imputar, sin validación. Menos de 168 filas de train: sin predicción. Tests: dos ajustes iguales dan las mismas predicciones; el ajuste no usa filas de valid.
- [x] 2.4 Registrar `lightgbm_a` y `lightgbm_b` en `config.MODELS` y validar sus params (`n_configs`, `seed`, `min_cobertura` solo en B) antes de leer datos; el error nombra el campo. Tests.
- [x] 2.5 Correr `make test`.

> Traspaso: Tramo 2 cerrado: `lightgbm>=4.3,<5` (4.7.0) con `libgomp1` en dev y train, features A/B (`excluded_features` con cobertura) y ajuste por ventana (`fit`/`predict`, <168 filas sin prediccion), modelos `lightgbm_a`/`lightgbm_b` registrados con params validados. `make test` sigue sin existir en host: `docker compose run --rm dev pytest -q` (247 passed); 2.2 y 2.3 quedaron en un solo commit por compartir archivo.
> `model_a`/`model_b` lanzan `NotImplementedError` a proposito: la busqueda, la seleccion y el diagnostico son del Tramo 3.

## Tramo 3 - Búsqueda, diagnóstico y corrida local

- [x] 3.1 `lgbm.py`, espacio y muestreo (design 4): `n_configs` configuraciones distintas con `seed`, sin reposición e independientes de las features. Tests: A y B reciben la misma lista; sin repetidas.
- [x] 3.2 `lgbm.py`, selección (design 4): `rmse_pond` por ventana valid para cada configuración, media de las ventanas con filas, elegir la menor; repasar las 36 ventanas con la elegida (`train` y `valid`) y ajustar el modelo del test (`train` 2024-2025, sin filas de 2026). Test: la elegida tiene el menor puntaje y la ventana sin filas no entra en la media.
- [x] 3.3 `lgbm.py` y `runner.py`, `diagnostico.json` (design 5): features usadas y excluidas con cobertura, configuraciones con puntaje, la elegida e importancia `gain` del modelo del test; `params.json` guarda las excluidas. Test del contenido.
- [x] 3.4 Test de integración con datos sintéticos (`tests/conftest.py`) para A y B con `n_configs = 2`: salida completa, 6 métricas en 36 ventanas, `test` y `ref`, B excluye la feature sin datos.
- [x] 3.5 Corrida local de `pm25-plc2` con A y `n_configs = 1` sobre `data/` y salida local. Anotar en el traspaso el tiempo total, el tiempo por ajuste y la lista de excluidas de B para PLC II (esperadas: temp, rhum y glob).
- [x] 3.6 Correr `make test`.

> Traspaso: Tramo 3 cerrado: busqueda (espacio de 8x3, muestreo sin reposicion con `seed`), seleccion por media de `rmse_pond` en las 36 valid, repaso de ventanas y modelo del test, `diagnostico.json` (cobertura, configs, elegida, `gain`) y excluidas en `params.json`. Corrida local A/pm25-plc2 `n_configs=1`: 172 s totales (~11 s de carga), ~2,2 s por ajuste (73); elegida 200 arboles lr 0,01; ref `rmse_pond` 24.33 (picos 25.51, sesgo 12.46), test 22.64. B excluye PLC II `met_temp_lag24` (0,1 %), `met_rhum_lag24` (0 %) y `met_glob_lag24` (0,4 %). `make test` no existe en host: `docker compose run --rm dev pytest -q` (257 passed). Sigue el Tramo 4 (comparacion).
> El test de integracion achica `lgbm.SPACE` (5-10 arboles) para correr en ~15 s; el circuito no cambia.

## Tramo 4 - Comparación por horas comunes

- [x] 4.1 `src/sinca/train/compare.py` (design 6): cargar `predictions.parquet` y `params.json` de campañas importadas en `data/training/`, calcular las horas comunes (serie, ventana, tramo, `timestamp`) y fallar si el `y_true` difiere en una hora común. Tests: una hora que la persistencia no predice queda fuera de las comunes.
- [x] 4.2 `compare.py`: métricas por campaña, serie y base (todas y comunes): `valid` = media de ventanas con filas, `test` y `ref` sobre todas las filas; fila de promedio de las 6 series; `icap_zona` con `aggregate.icap_rows` sobre las predicciones de cada base. Tests con casos conocidos.
- [x] 4.3 `compare.py`: chequeo de "todas" contra `metricas.parquet` de cada campaña; error que nombra campaña, serie y métrica. Tests: coincide y difiere.
- [x] 4.4 `scripts/compare.py <campaña>... --nombre <n>` (design 6): escribe `data/comparacion/<n>.md` (por serie y modelo, `valid` y `test`, todas y comunes, promedio e `icap_zona`) y `.parquet` largo. Test de estructura con 3 campañas sintéticas.
- [x] 4.5 Correr `make test`.

> Traspaso: Tramo 4 cerrado: `compare.py` arma `todas` y `comunes` (interseccion por serie, ventana, tramo y `timestamp`; falla si difiere el `y_true`), reusa `aggregate` para promedio e `ICAP_zona` y verifica `todas` contra `metricas.parquet`; `scripts/compare.py` escribe `data/comparacion/<n>.md` y `.parquet`.
> `make test` no existe en host: `docker compose run --rm dev pytest -q` (266 passed). Sanity local con persistencia-20261127-2232 y smoke: `ref` promedio 26.62, igual que la regresion. Sigue el Tramo 5 (specs de campanas, build de imagen y paradas `[OPERADOR]`).

## Tramo 5 - Imagen, persistencia y corrida corta en AWS

- [x] 5.1 Crear `campaigns/lightgbm-a.json` y `lightgbm-b.json` (`modelo` `lightgbm_a` / `lightgbm_b`, `params` `{"n_configs": 20, "seed": 0}`, B con `"min_cobertura": 0.5`, 6 series, `ml.m5.large` on-demand, `max_runtime_s` provisorio 14400) y `campaigns/lightgbm-corto.json` (nombre `lgbm-corto`, A, `{"n_configs": 1, "seed": 0}`, `series` `["pm25-plc2"]`, `max_runtime_s` 3600). Commitear todo el código antes del build (el árbol debe estar limpio).
- [x] 5.2 Construir la imagen y anotar el tag impreso:
  ```powershell
  python scripts/campaign.py build
  ```
- [x] 5.3 [OPERADOR] Empujar la imagen. Confirmar al terminar:
  ```powershell
  $repo = terraform -chdir=infra output -raw ecr_train_url
  aws ecr get-login-password --region us-east-1 --profile desareca_dev | docker login --username AWS --password-stdin $repo.Split('/')[0]
  docker tag sinca-train:<sha> "${repo}:<sha>"
  docker push "${repo}:<sha>"
  ```
- [x] 5.4 [OPERADOR] Lanzar la persistencia de nuevo (6 jobs), esperar a que termine sola e importarla. Confirmar y pasar el id impreso:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py start campaigns/persistencia.json --image-tag <sha>
  docker compose run --rm dev python scripts/campaign.py status <campaña>
  docker compose up -d mlflow
  docker compose run --rm dev python scripts/import_run.py <campaña>
  ```
  Verificar 6 `SUCCEEDED`, `metricas.parquet` con `rmse_picos` y `sesgo_picos`, y `rmse_pond` medio en `ref` cercano a 26.62 (la diferencia solo puede venir de datos nuevos en `validated/`).
- [x] 5.5 [OPERADOR] Lanzar la corrida corta y pasar el id impreso. Al terminar, leer el tiempo del job:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py start campaigns/lightgbm-corto.json --image-tag <sha>
  docker compose run --rm dev python scripts/campaign.py status <campaña>
  aws sagemaker describe-training-job --training-job-name sinca-<campaña>-pm25-plc2 --profile desareca_dev --query "[TrainingTimeInSeconds,BillableTimeInSeconds]"
  ```
- [x] 5.6 Fijar en `lightgbm-a.json` y `lightgbm-b.json` el `max_runtime_s` (tiempo de la corrida corta × 10 × 1,5, redondeado hacia arriba) y la instancia. Si el estimado supera unas 3 h por job, pausar y consultar al operador (`ml.m5.xlarge` o recortar). Commitear los specs. Correr `make test`.

> Traspaso: Tramo 5 cerrado: specs `lightgbm-a`/`lightgbm-b`/`lgbm-corto`, imagen `sinca-train:cf89362057ef` (push con `cmd /c` por el pipe de PowerShell), persistencia `persistencia-20261127-2352` importada con `ref` 26.62 y picos iguales al Tramo 1, y corrida corta `lgbm-corto-20261128-0008` en 124 s.
> `max_runtime_s` fijado en 1860 (124 × 10 × 1,5) con `ml.m5.large`: ~31 min por job, sin pasar a xlarge. `make test` no existe en host: `docker compose run --rm dev pytest -q` (266 passed). Sigue el Tramo 6 (lanzar A y B, importar, comparar y `EXPERIMENT-LOG`).

## Tramo 6 - Campañas A y B, comparación y cierre

- [x] 6.1 [OPERADOR] Lanzar A y B (pueden ir a la vez: 12 jobs, cuota de 20). Confirmar y pasar los dos ids impresos:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py start campaigns/lightgbm-a.json --image-tag <sha>
  docker compose run --rm dev python scripts/campaign.py start campaigns/lightgbm-b.json --image-tag <sha>
  docker compose run --rm dev python scripts/campaign.py status <campaña-a>
  docker compose run --rm dev python scripts/campaign.py status <campaña-b>
  ```
  Verificar que cada una termina sola con 6 `SUCCEEDED` (criterio 1).
- [x] 6.2 [OPERADOR] Importar A y B. Confirmar al terminar:
  ```powershell
  docker compose run --rm dev python scripts/import_run.py <campaña-a>
  docker compose run --rm dev python scripts/import_run.py <campaña-b>
  ```
  Verificar `metricas.parquet` con las 6 métricas, `_campana` e `icap_zona` (criterio 2). Verificar que `params.json` de B excluye exactamente: PLC II temp, rhum y glob; Las Encinas rhum y glob; Ñielol glob.
- [x] 6.3 Comparar persistencia, A y B:
  ```powershell
  docker compose run --rm dev python scripts/compare.py <persistencia> <campaña-a> <campaña-b> --nombre baseline
  ```
  El chequeo contra `metricas.parquet` debe pasar.
- [x] 6.4 Escribir la entrada de `EXPERIMENT-LOG.md` (plantilla): tabla resumen del `.md` (todas y comunes, promedio, `icap_zona`), `rmse_pond` de `ref` frente a 26.62 (persistencia) y 28.36 (LightGBM de la referencia, solo informativo), y la conclusión: A frente a B, ambos frente a la persistencia en comunes, picos y sesgo, `icap_zona`, test frente a valid. Anotar como `HALLAZGO:` en las notas lo que afecte features, partición o decisiones (incluidas las configuraciones elegidas en el borde del espacio y el hueco de `blh`), sin recomendaciones de modelado.
- [x] 6.5 Verificar el criterio de cierre (campañas terminadas solas, métricas completas, tabla con conclusión) y anotarlo en el traspaso. Correr `make test`.

> Traspaso: Tramo 6 cerrado y criterio de cierre cumplido: persistencia, A y B terminaron solas en AWS (12 jobs `Completed`), `metricas.parquet` de cada una con las 8 métricas y 0 nulos, y `data/comparacion/baseline.md` con la tabla (todas y comunes) resumida en `EXPERIMENT-LOG.md`.
> Resultado: `rmse_pond` `ref` en comunes 26.62 persistencia, 23.85 A, 23.57 B; B gana por poco y las dos superan a la persistencia en test/ref y en picos de MP2.5, pierden en valid y en el rmse del ICAP de valid/test. `make test`: 266 passed.
> El tope de 1860 s cortó el primer intento; con `ml.m5.2xlarge` y 3600 s quedó resuelto. `HALLAZGO:` campaña `SUCCEEDED` con jobs fallidos, configs elegidas en el borde del espacio y `blh` con 75 % de cobertura.

## Notas de implementación

- Tramo 4: 4.1 a 4.4 quedaron en un solo commit por compartir `compare.py` y su test; el `.md` agrega la columna `ref` (la tabla del spec pide `valid` y `test`).
- Tramo 6: 6.1 cerrado. Primer intento (`lightgbm-a-20261128-0016` / `b-20261128-0018`, `ml.m5.large`, tope 1860 s): las 12 corridas `MaxRuntimeExceeded`, sin archivos por serie en S3. Segundo intento (`lightgbm-a-20261128-1127` / `b-20261128-1128`, `ml.m5.2xlarge`, tope 3600 s): 12 jobs `Completed` en 1352–1479 s.
- Tramo 6: 6.2 cerrado: A y B importadas (3266 filas, 8 métricas, 0 nulos; 20 configs por serie). Excluidas de B son las esperadas: PLC II temp, rhum y glob; Las Encinas rhum y glob; Ñielol glob.
- Tramo 6: las campañas fallidas (`lightgbm-a-20261128-0016` / `b-20261128-0018`) no dejaron artefactos de job en S3 (sin prefijo `_sagemaker/`); solo campaña, partición, resumen y un `metricas.parquet` vacío que subió la importación. Sin uso.
- Tramo 6: `HALLAZGO:` la campaña figura `SUCCEEDED` en Step Functions aunque sus 6 jobs fallen; `campaign.py status` no distingue `MaxRuntimeExceeded` (`TrainingJobStatus` `Stopped`, igual que una corrida buena). `max_runtime_s` 1860 se quedó corto con 2 vCPU; con 8 vCPU el job bajó a ~23–25 min.
- Tramo 6: `HALLAZGO:` las configuraciones elegidas caen en el borde del espacio (valores extremos de `SPACE`): `n_estimators` 200 (A: pm25-enc, pm25-plc2, pm10-nie), `learning_rate` 0.01 (5 de 6 en A), `reg_lambda` 0.0 y `reg_alpha` 1.0 en varias series, `min_child_samples` 20 en B/pm10-enc. Solo se muestrean 20 de 6561 combinaciones y A repite la misma config elegida en pm25-enc y pm25-plc2.
- Tramo 6: `HALLAZGO:` `blh` y `blh_lag24` tienen cobertura ~0,75 en 2024-2025, así que pasan el corte de B y quedan en el modelo con 25 % de filas sin dato. MP2.5 Ñielol es la única serie donde la persistencia gana a A y B en `ref` (29.05 frente a 34.14).

