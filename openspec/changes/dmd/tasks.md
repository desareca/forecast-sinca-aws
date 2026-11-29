## Tramo 1 - Frame multiserie y contrato del run `zona`

- [x] 1.1 `src/sinca/train/zona_frame.py` (design 2): grilla horaria de las 6 series (`value` y `target` desde `data.series_frame`), interpolación lineal de huecos ≤ 4 h con matriz `observado`, huecos > 4 h enteros en NaN. Tests: hueco de 3 h interpolado con máscara y target intacto; hueco de 5 h sin interpolar; hueco en el borde sin interpolar.
- [x] 1.2 `zona_frame.py` (design 3): z-score por ventana con media y desviación de los valores observados del `train` (desviación 0 → 1). Tests: cambiar `valid` no cambia la media ni la desviación; las 37 ventanas salen de `partition.window_ranges`.
- [x] 1.3 `config.py` (design 8): `ZONA`, `ZONE_MODELS` (vacío por ahora), validación de `params` de `dmd` (`pesos`, `seed`, `n_boot`, `boot_seed`; el error nombra el campo), regla `zona` ⇔ modelo multiserie y `series_runs(doc)` que expande `zona` en los 6 slugs. Tests: los tres escenarios de validación del spec y la expansión.
- [x] 1.4 `runner.py` (design 6): extraer `evaluate_predictions` (métricas, filas y predicciones a partir de las predicciones ya hechas); `evaluate` la llama sin cambiar su resultado. Regresión: persistencia sobre `data/` con las 6 series da `rmse_pond` medio 26.62 en `ref` (por serie 23.51, 30.40, 19.24, 29.05, 25.23, 32.31).
- [x] 1.5 Construir el frame multiserie sobre `data/` y anotar en el traspaso: filas, % de horas con estado finito (pares de ajuste) para `h` = 24, 48 y 72, y % de horas con predicción posible bajo la regla estricta (fila `t` observada en las 6 series, retardos interpolados permitidos), para tener claro cuánto pierde el DMD frente a los demás modelos.
- [x] 1.6 Correr `make test`.

> Traspaso: Tramo 1 cerrado: `zona_frame` (interpolación ≤ 4 h con máscara, z-score por ventana), `config` (`zona` ⇔ multiserie, params del DMD, `series_runs`) y `evaluate_predictions`. Regresión exacta: persistencia `ref` 26.62 (23.51/30.40/19.24/29.05/25.23/32.31). Frame sobre `data/`: 51 623 filas (2021-01-01 01:00 a 2026-11-21 23:00), observado 98.24 %, estado finito h=24/48/72 92.39/89.19/86.07 % y estricto 91.15/88.03/84.96 % (en `test`: 95.15/93.00/90.85 y 93.55/91.46/89.31).
> `make test` no existe en host: `docker compose run --rm dev pytest -q` (373 passed). Sigue el Tramo 2 (`dmd.py`).

## Tramo 2 - DMD: ajuste, controles, pesos y rollout

- [x] 2.1 `src/sinca/train/dmd.py` (design 4): estados con retardos (`sliding_window_view` sobre el tramo necesario), pares `(x_t, x_{t+1})` utilizables con `t+1` ≤ fin del train y pesos `w` (máximo de las 6 series en `t+1`, en µg/m³). Tests: el par con MP2.5 de 80 µg/m³ pesa 31; ningún par usa filas de `valid`; un par con la fila `t` interpolada en una serie se usa en el ajuste.
- [x] 2.2 `dmd.py`: una SVD por (ventana, `h`) y `K̃` por `r` y control (`exacto`, `recorte`, `ridge` 1e-4 y 1e-2 con `λ = ε·σ₁²`), `r` con tope en la dimensión del estado; ajuste ponderado escalando por `√w`. Tests: un sistema lineal sintético (con `r` igual al rango, sin ruido) recupera sus autovalores; `recorte` lleva módulo 1.2 a 1 sin cambiar el ángulo; `r` mayor que el estado usa el tope; con `w = 1` el ajuste ponderado es igual al sin pesos.
- [x] 2.3 `dmd.py`: rollout de 24 pasos en el espacio reducido (`Σ K̃^k`, desnormalizado con la media y desviación de la ventana); estado inicial con la regla estricta (fila `t` observada en las 6 series; retardos interpolados permitidos) y sin predicción si no se cumple o hay un hueco > 4 h en el estado. Tests: con `K` identidad la predicción es el valor actual de cada serie; equivale a iterar paso a paso; estado con hueco largo sin predicción; fila `t` interpolada sin predicción; retardo interpolado con predicción.
- [x] 2.4 Correr `make test`.

> Traspaso: Tramo 2 cerrado: `dmd.py` con estados y retardos, pares con pesos, una SVD por `(ventana, h)` compartida por `r` y control, y rollout con la regla estricta de `t` observada. `make test` no existe en host: `docker compose run --rm dev pytest -q` (392 passed). Sigue el Tramo 3 (búsqueda, selección y salidas).

## Tramo 3 - Búsqueda, selección y salidas; train-smoke

- [x] 3.1 `dmd.py` (design 5): las 48 configuraciones en orden fijo sobre las 36 `valid`, `rmse_pond` por serie con `metrics.evaluate`, puntaje = media de las celdas con filas, una sola elegida. Tests con datos sintéticos: la elegida tiene el menor puntaje de las 48 y es la misma para las 6 series; una celda sin filas no entra en la media.
- [x] 3.2 `dmd.py`: repaso de las 36 ventanas (`train` y `valid`) y modelo del test con 2024-2025, sin pares posteriores a 2025-12-31 00:00 (corte de 24 h); predicciones por serie y `(ventana, tramo)`. Tests: el modelo del test no usa pares posteriores al corte.
- [x] 3.3 `zona.py` y `config.ZONE_MODELS` (design 6 y 8): registrar `dmd`, despachar el run `zona` desde `runner.py` y `sagemaker.py`, y escribir las 6 carpetas `<slug>/` (`params.json`, `metrics.json`, `predictions.parquet`) y `zona/params.json` con `configs.json`. Test de integración sintético (espacio reducido) con 6 series: salida completa, 6 métricas en 36 ventanas, `test` y `ref`, mismo formato que LightGBM.
- [x] 3.4 `train-smoke` del DMD: correr `zona` en el contenedor dev sobre `data/` con `n_boot = 0` y salida local; anotar en el traspaso el tiempo por fase (SVD por `h`, búsqueda, repaso, un ajuste de bootstrap), la configuración elegida y el tiempo total del smoke (sin bootstrap).
- [x] 3.5 Correr `make test`.

> Traspaso: Tramo 3 cerrado: búsqueda de las 48 configuraciones con elección única (e7ce327), repaso y modelo del test, y run `zona` que escribe las 6 carpetas y `zona/` (4016409). Smoke sobre `data/`: 109.9 s en total (carga 24 s, SVD 24/48/72 h 4.6/11.7/25.1 s, búsqueda 54.5 s, repaso 22.1 s); elegida `h=72 r=128 ridge-1e-2`, en el borde del espacio (HALLAZGO). Sigue el Tramo 4 (modos, peso por temporada y bootstrap); el smoke no midió bootstrap porque aún no existe (`n_boot=0`). Tests: 399 passed (`docker compose run --rm dev pytest -q`).

## Tramo 4 - Modos, peso por temporada y bootstrap

- [x] 4.1 `src/sinca/train/modos.py` (design 7): filas de modos a partir de autovalores y modos (`ventana`, `familia`, `semilla`, `replica`, `k`, `lambda_re`, `lambda_im`, `modulo`, `periodo_h`, `vida_media_h`, `peso_<slug>`), sin importar `dmd.py`. Tests: `λ = 0.9·e^{iπ/12}` da período 24 y vida media `−ln 2 / ln 0.9`; los pesos por serie suman 1; autovalores con semilla 3 respetan el contrato.
- [x] 4.2 `modos.py`: peso por temporada (`modos_temporada.parquet`) con la energía media de `|b_k|²` en horas GEC y en las demás sobre el `train` de la ventana. Test: amplitud 2 en GEC y 1 fuera da energías 4 y 1.
- [x] 4.3 `zona.py`: escribir `modos.parquet` (37 ventanas, `replica = 0`, `semilla = 0`), `modos_temporada.parquet` y `operadores.npz`. Test de integración: cobertura de las 37 ventanas y 48 entradas en `configs.json` con una sola elegida.
- [x] 4.4 `modos.py` y `zona.py` (design 7): bootstrap de bloques de 168 h con ~100 réplicas (parámetro `n_boot`) en `2023-01`, `2025-01` y `test`, solo con la configuración elegida; semilla en `zona/params.json`. Tests: solo esos 3 ajustes tienen réplicas 1…B, con `h`, `r` y control de la elegida; misma semilla, mismos autovalores.
- [x] 4.5 Corrida local de `zona` con `n_boot = 2` sobre `data/`: verificar los 5 archivos de `zona/` y anotar en el traspaso su tamaño (en especial `operadores.npz`), el tiempo por réplica y el tiempo estimado del job completo (smoke del 3.4 + 300 réplicas), que fija el `max_runtime_s` en 5.3.
- [x] 4.6 Correr `make test`.

> Traspaso: Tramo 4 cerrado: `modos.py` (contrato, energía por temporada, bloques) y `dmd.bootstrap_modes`; `zona/` escribe `modos.parquet`, `modos_temporada.parquet` y `operadores.npz` (21,3 MB). Smoke `n_boot=2` sobre `data/`: 5.504 filas de modos (37×128 + 6 réplicas×128), réplicas 1–2 solo en `2023-01`/`2025-01`/`test`, 0,75 s por réplica; job completo ≈ 335 s → `max_runtime_s` 1.200 en 5.3. Tests: 416 passed (`docker compose run --rm dev pytest -q`). Sigue el Tramo 5 (import multiserie y descartes).

## Tramo 5 - Import multiserie y descartes

- [x] 5.1 `import_run.py` y `compare.py` (design 8): usar `series_runs` para leer las 6 carpetas de `zona` y tomar el estado de las 6 del de `zona` en `resumen.json`. Tests: carga de una campaña `zona` sintética; `compare` con DMD y persistencia deja fuera de las comunes la hora sin estado utilizable.
- [x] 5.2 `import_run.py`, `register`: 6 runs de serie y `_campaña` con `modos.parquet` y `configs.json` como artefactos; `zona` fallida da un run `zona` `FAILED` y `_campaña` con tag `incompleta`; repetir no duplica. Tests con el cliente falso de MLflow.
- [x] 5.3 `campaign.py` (design 8): spec con `series: "zona"` lanza 1 corrida (`validated_snapshot` por serie) y `descartar --run` falla en campañas multiserie. Crear `campaigns/dmd-sin-pesos.json` y `campaigns/dmd-con-pesos.json` (`modelo` `dmd`, `params` `{"pesos": false|true, "seed": 0, "n_boot": 100, "boot_seed": 0}`, `ml.m5.2xlarge`, on-demand, `max_runtime_s` = tiempo estimado del job completo del 3.4 y 4.5 × 3, redondeado hacia arriba; se cobra el tiempo real, no el tope). Tests de los escenarios de `campanas` y `descartes`.
- [x] 5.4 Dashboard sin cambios de código: test que carga una campaña `zona` sintética (con `metricas.parquet` y `resumen.json`) en el selector de Modelos y en sus páginas. Anotar en el traspaso cualquier página que falle, sin corregirla.
- [x] 5.5 Correr `make test`.

> Traspaso: Tramo 5 cerrado: `import_run` y `compare` leen las 6 carpetas vía `series_runs` y toman el estado de `zona`; una `zona` fallida deja un solo run `zona` `FAILED` y `_campaña` con `incompleta`, con `modos.parquet` y `configs.json` como artefactos. `start` con `series: "zona"` lanza 1 corrida y la foto de las 6 series; `descartar --run` falla en multiserie. `campaigns/dmd-sin-pesos.json` y `dmd-con-pesos.json` con `max_runtime_s` 1200. Dashboard sin cambios: las 5 páginas de Modelos cargan la campaña `zona` sintética (ninguna falla). Tests: 432 passed (`docker compose run --rm dev pytest -q`). Sigue el Tramo 6 (clasificación del `ICAP_zona`).

## Tramo 6 - Clasificación del `ICAP_zona` y preparación de la imagen

- [x] 6.1 `aggregate.py` (design 9): `episode_rows` suma `tp`, `fp`, `fn`, `tn`, `accuracy` y `f1` con las `n` del spec. Tests: el caso de 10 días (`tp` 3, `fn` 1, `fp` 2, `tn` 4, `accuracy` 0.7, `recall` 0.75, `precision` 0.6, `f1` 0.667) y `f1` sin denominador.
- [x] 6.2 `compare.py`: el `.md` agrega el bloque de clasificación del `icap_zona` (matriz, `accuracy`, `recall`, `precision`, `f1`) por campaña y base; la consistencia con `metricas.parquet` incluye las métricas nuevas. Tests de estructura con 5 campañas sintéticas y de horas comunes.
- [x] 6.3 Regresión local sin tocar S3: recalcular `aggregate.build` sobre `data/training/` de persistencia (`persistencia-20261127-2352`), A (`lightgbm-a-20261128-1127`) y B (`lightgbm-b-20261128-1128`) y verificar que `recall` y `precision` no cambian y que las métricas nuevas aparecen. Anotar en el traspaso las matrices de las 3 en `test`.
- [x] 6.4 Commitear todo (el árbol debe quedar limpio) y construir la imagen; anotar el tag impreso:
  ```powershell
  python scripts/campaign.py build
  ```
- [x] 6.5 Correr `make test`.

> Traspaso: Tramo 6 cerrado: `episode_rows` escribe `tp`/`fp`/`fn`/`tn` y `accuracy` (`n` = días), `recall`/`precision` (su denominador) y `f1` (`2·tp+fp+fn`); `compare` agrega el bloque de clasificación (8 columnas, fila por campaña y tramo) y el chequeo contra `metricas.parquet` cubre las nuevas. Regresión local sin S3: recall y precision idénticas en las 3; `test` persistencia tp 22 / fp 13 / fn 11 / tn 152 (acc 0.879, f1 0.647), A 35 / 30 / 6 / 175 (0.854, 0.660), B 37 / 30 / 4 / 175 (0.862, 0.685). Imagen `sinca-train:4c8dd69d9be5` (commit 4c8dd69) y 437 passed; sigue el Tramo 7 (OPERADOR salvo 7.5 y 7.6).

## Tramo 7 - Reimport, campañas en AWS y cierre

- [x] 7.1 [OPERADOR] Empujar la imagen. Confirmar al terminar:
  ```powershell
  $repo = terraform -chdir=infra output -raw ecr_train_url
  aws ecr get-login-password --region us-east-1 --profile desareca_dev | docker login --username AWS --password-stdin $repo.Split('/')[0]
  docker tag sinca-train:<sha> "${repo}:<sha>"
  docker push "${repo}:<sha>"
  ```
- [x] 7.2 [OPERADOR] Reimportar persistencia, A y B con las métricas nuevas (sobrescribe `metricas.parquet` en S3, bucket versionado; las predicciones no cambian; los runs de MLflow ya existentes no se actualizan). Confirmar al terminar:
  ```powershell
  docker compose up -d mlflow
  docker compose run --rm dev python scripts/import_run.py persistencia-20261127-2352 --forzar
  docker compose run --rm dev python scripts/import_run.py lightgbm-a-20261128-1127 --forzar
  docker compose run --rm dev python scripts/import_run.py lightgbm-b-20261128-1128 --forzar
  ```
  Verificar que cada `metricas.parquet` trae `tp`, `fp`, `fn`, `tn`, `accuracy` y `f1` en `icap_zona`.
- [x] 7.3 [OPERADOR] Lanzar `dmd-sin-pesos`, leer el tiempo del job y, si cabe en `max_runtime_s`, lanzar `dmd-con-pesos`. Confirmar y pasar los dos ids impresos:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py start campaigns/dmd-sin-pesos.json --image-tag <sha>
  docker compose run --rm dev python scripts/campaign.py status <campaña-sin-pesos>
  aws sagemaker describe-training-job --training-job-name sinca-<campaña-sin-pesos>-zona --profile desareca_dev --query "[TrainingJobStatus,TrainingTimeInSeconds,BillableTimeInSeconds]"
  docker compose run --rm dev python scripts/campaign.py start campaigns/dmd-con-pesos.json --image-tag <sha>
  docker compose run --rm dev python scripts/campaign.py status <campaña-con-pesos>
  ```
  Verificar que cada una termina sola con `estado` `COMPLETA` en `resumen.json` (un `Stopped` por timeout se lee en `TrainingJobStatus`, ver el hallazgo del 006). Si un job corta por timeout, parar y consultar: subir `max_runtime_s` y relanzar es decisión del operador.
- [x] 7.4 [OPERADOR] Importar las dos campañas. Confirmar al terminar:
  ```powershell
  docker compose run --rm dev python scripts/import_run.py <campaña-sin-pesos>
  docker compose run --rm dev python scripts/import_run.py <campaña-con-pesos>
  ```
  Verificar 7 runs por experimento, `icap_zona` con clasificación, `modos.parquet` con las 37 ventanas y réplicas 1…100 solo en `2023-01`, `2025-01` y `test`, y `configs.json` con 48 entradas.
- [x] 7.5 Comparar y registrar. Correr la comparación (el chequeo contra `metricas.parquet` debe pasar) y escribir la entrada de `EXPERIMENT-LOG.md` (plantilla): tabla por horas comunes (persistencia, A, B, DMD sin pesos, DMD con pesos) en `rmse_pond` y clasificación del `ICAP_zona` (matriz, `accuracy`, `recall`, `precision`, `f1`), horas comunes que quedan, configuración elegida (¿en el borde del espacio?), efecto de los pesos y la conclusión. Aclarar que los modos de las dos campañas no se comparan como el mismo sistema (con pesos son los del sistema ponderado) y que el MLflow del baseline no tiene las métricas de clasificación (fuente: `metricas.parquet`). Anotar como `HALLAZGO:` en las notas lo que afecte features, partición, modelado o decisiones (incluidas las horas que pierde el DMD por la regla estricta de `t` observada), sin recomendaciones de modelado.
  ```powershell
  docker compose run --rm dev python scripts/compare.py <persistencia> <campaña-a> <campaña-b> <campaña-sin-pesos> <campaña-con-pesos> --nombre dmd
  ```
- [x] 7.6 Verificar el criterio de cierre (2 campañas `COMPLETA` en AWS y visibles en Modelos sin cambios; `icap_zona` con clasificación en las 5 campañas; modos, configs, peso por temporada y operadores con bootstrap en los 3 ajustes; tabla comparativa con conclusión) y anotarlo en el traspaso. Correr `make test`.

> Traspaso: Tramo 7 cerrado y criterio de cierre cumplido con la imagen `ccca8f5e6331` (corrige `ridge` a `ε·σ₁²` y puntúa la búsqueda en filas comunes): reimport de persistencia, A y B con la clasificación del `icap_zona`; `dmd-sin-pesos-20261129-0125` (379 s) y `dmd-con-pesos-20261129-0127` (380 s) `COMPLETA` y en el selector de Modelos sin tocar código; 37 ventanas, 48 configs, temporada y `operadores.npz` con bootstrap 1…100 en los 3 ajustes. Las campañas `-0044` y `-0055` se descartaron (`ridge sin escalar`).
> DMD sin pesos en horas comunes (145 016): `rmse_pond` 18.67 / 25.84 / 25.69 (valid/test/ref) frente a 18.47 / 25.29 / 26.61 de la persistencia y 19.39 / 23.42 / 23.69 de B; el mejor `rmse` horario del `icap_zona` en valid y test (44.79 / 46.76). Con pesos 21.57 / 25.89 / 27.73; elegidas `h=72 r=128 ridge-1e-4` y `h=72 r=128 ridge-1e-2`.
> `make test` no existe en host: `docker compose run --rm dev pytest -q` (439 passed). Change completo (37/37): sigue `/opsx-archive dmd` y el tag `dmd`.

## Notas de implementación

- `data.series_frame` descarta las filas sin target (huecos futuros), así que su `value` pierde horas reales. `zona_frame` toma `value` de la serie SINCA validada (`data.values_series`) y `target` de `series_frame`; con la recuperación la cobertura observada es 98.24 % y el estado finito h=24 92.39 %, sin ella 91.39 % y 62.42 %.
- Params del DMD sin especificar: defaults `pesos` false, `seed` 0, `n_boot` 100, `boot_seed` 0.
- El run `zona` devuelve una config sin `serie`/`estacion`/`pollutant` (el despacho por serie es del Tramo 3).
- `make test` no existe en el host: se usa `docker compose run --rm dev pytest -q`.
- Corregido del Tramo 2: `basis` devolvía `U` (espacio de los pares) y no `V` (estados), y `operator` iba traspuesto. Con datos reales la búsqueda fallaba por dimensiones y la predicción no reproducía el sistema. Ahora `operator` es el de la convención de columnas del design 4 y una regresión sobre un sistema lineal sintético exige el rollout exacto.
- Los tramos de una ventana se recortan a la grilla (`searchsorted`): `build_features` quita las últimas 24 h del target y el primer dato puede empezar después del borde.
- `sagemaker` no cambió: el despacho del run `zona` está en `runner.run` y el job lo usa tal cual.
- `zona/configs.json` es `{"elegida": {...}, "configs": [{config, puntaje, celdas, elegida}]}`. `zona/` trae por ahora `params.json` y `configs.json`; los modos y `operadores.npz` llegan en el Tramo 4.
- HALLAZGO (corregido al cerrar): en `data/` el control de la búsqueda no movía el puntaje (`recorte` = `exacto`, `ridge-1e-2` difería recién en la 4ª–6ª decimal) porque `operator` usaba `λ = ε` en vez de `ε·σ₁²` (D29). Con el fix `ridge` cambia `K~` y el control sí ordena; además la búsqueda puntúa todas las configuraciones de una ventana en sus filas comunes (`common_rows`) y no en las propias de cada `h`.
- El smoke escribió `data/training/smoke-zona/` (gitignored) con 450 filas de métricas por serie y 25,4–25,8 mil predicciones.
- El bootstrap se orquesta en `dmd.bootstrap_modes` (`modos.py` aporta los bloques y las filas, sin importar `dmd.py`); `zona.py` solo escribe las salidas.
- Tamaños de `zona/` en `smoke-zona-nb2` (`n_boot=2`): `operadores.npz` 21,3 MB, `modos.parquet` 358 KB (5.504 filas), `modos_temporada.parquet` 77 KB (37×128), `configs.json` 8,8 KB. Fases medidas: carga y 37 ventanas 23,4 s, 37 ajustes 21,7 s, modos/temporada/operadores 5,2 s; 0,75 s por réplica (n=6). Job completo estimado 109,9 + 300×0,75 ≈ 335 s.
- El test de integración de `zona` usa 48 configuraciones con solo dos `h` (para cubrir `configs.json` sin 111 SVD) y `n_boot=0`; el bootstrap se prueba aparte con ventanas sintéticas chicas.
- El run `zona` no se registra como run propio en MLflow: se expande a las 6 series y su estado sale de la corrida `zona` de `resumen.json`. El param `series` de `_campaña` cuenta series (6), no corridas.
- 7.5: `compare.py` pasó el chequeo contra `metricas.parquet`; salida en `data/comparacion/dmd.md`. Horas comunes de las 5 campañas: 145 016 filas (78.4 % de las de LightGBM).
- HALLAZGO: la regla estricta de `t` observada cuesta filas y más cuando `h` sube: las dos campañas DMD (`h=72`) predicen 154 080 filas frente a 184 913 de cada LightGBM (−16.7 %), y en la corrida previa con `h=24` eran 168 261; un estado más largo topa más seguido un hueco > 4 h. Comunes de las 5: 145 016 (78.4 %).
- HALLAZGO: los pesos empeoran `rmse_pond` en `valid` (18.60→21.53) y `ref` (25.57→27.63) y dejan `test` casi igual (25.63→25.58); también empeoran el `rmse` horario del `ICAP_zona` (46.2→64.2 en `test`) y el `f1` por día (0.63→0.59). Solo mejoran MP2.5 Ñielol de `ref` (31.49→23.40, el mejor de las cinco bases).
- HALLAZGO: el DMD sin pesos da el mejor `rmse` horario del `ICAP_zona` en `valid` y `test` (44.79/46.76 frente a 48.74/54.14 de la persistencia y 62.86/57.46 de LightGBM B) y empata con la persistencia en la clasificación por día de `test` (20/11/12/148, acc 0.88, f1 0.63).
- HALLAZGO: sin pesos el puntaje es plano en `r ≥ 64` para los tres `h`: de `r=64` a `r=128` cambia ≤ 0.07 con `h=24` y ≤ 0.5 con `h=72`, frente a ~1.2 de `r=16` a `r=64`.
- HALLAZGO: con pesos `exacto` diverge al subir `r` (`r=64`→`r=128`: 55→108 con `h=24`, 32→75 con `h=48`, 33→61 con `h=72`); `recorte` lo amortigua (41→69, 24→62, 25→53) y `ridge-1e-2` es el único estable (21.5–24.0).
- HALLAZGO: con el `ridge` corregido las dos campañas eligen el borde `h=72 r=128` (`ridge-1e-4` sin pesos, `ridge-1e-2` con pesos); el job cuesta 379–380 s en `ml.m5.2xlarge` y el tope de 1200 s sobró.
- Imágenes en ECR: `sinca-train:4c8dd69d9be5` (tramo 6, digest `sha256:6b4c99ed…7beaf7`) y `sinca-train:ccca8f5e6331` (cierre, con el fix de `ridge` y filas comunes). El pipe directo `aws … | docker login` corrompe el token en PowerShell; con `Set-Content -NoNewline -Encoding ascii` a un archivo y `cmd /c docker login < archivo` funciona.
- Cierre: `dmd-sin-pesos-20261129-0044` y `dmd-con-pesos-20261129-0055` se descartaron con motivo `ridge sin escalar` (D24) y se reemplazaron por `-0125` y `-0127`.
- La clasificación de episodios de `valid` se guarda con `ventana = total` (los días agrupados de las 36 ventanas); la de `test` y `ref`, con ventana `test`. La imagen del Tramo 6 es `sinca-train:4c8dd69d9be5`, construida desde el commit `4c8dd69`; el traspaso y este archivo llegan después, así que el `sha` de la imagen no es el HEAD final (7.1 usa `4c8dd69d9be5`).
