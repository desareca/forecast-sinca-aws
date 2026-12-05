Tag al cerrar: `dmd-ampliado`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test` y `docker compose run --rm dev pytest -q -m real` como `make test-real`. Detalle en `design.md` (numeración de las decisiones) y D46 en `decisions.md`. 009, LightGBM y 011 no cambian de resultado: cualquier cambio a código compartido lleva test de regresión. Durante un tramo, correr solo los tests de lo que se tocó y `make test` completo al final del tramo (D45). Los tests nuevos que leen `data/` son `real` (design 13).

## Tramo 1 - Espacio y retardos de meteo

- [ ] 1.1 `dmdc.py` (design 2): `m` (retardos de meteo) como parámetro en `state_dim`, `states_in`, `pairs_in`, `train_pairs`, `predict_range`, `fit_ventana`, `window_fits`, `repass`, `bootstrap_modes` y `model`, con `METEO_DELAYS` = 24 por defecto y `lo = max(h-1, m-1, ini-1)`. Tests: dimensión `6h + 5m` (h = 144, m = 48 → 1104); con `m` = 24 los estados, pares y predicción son idénticos a los anteriores (regresión sobre un frame sintético); la fila sin meteo finita en las `m` horas no entra.
- [ ] 1.2 `dmdc.py` (design 1): `configs(espacio)` con las 27 de siempre (sin `m`) o las 72 (`h`, `m`, `r` ∈ {256, 384, "completo"}, ridge 1e-3/1e-4/1e-5) en orden fijo; `r` completo = `min(dim, rango)`; deduplicación por `(h, m, min(r, dim), ridge)` con `duplicada_de`. Tests: 72 entradas, 66 únicas y 6 con `duplicada_de` (`h` = 24 con `m` = 24 y 48); `base` devuelve las 27 de 011 sin `m` y en el mismo orden.
- [ ] 1.3 `config.py` (design 1): validar `params.espacio` ∈ {`base`, `ampliado`} (defecto `base`) con error que nombre `params.espacio`, antes de leer datos. Tests: ambos valores válidos, `"grande"` rechazado, campaña sin `espacio` igual que antes.
- [ ] 1.4 Guardia de filas (design 10): medir sobre `data/` y anotar la tabla en el traspaso (script desechable, sin código nuevo en `src/`). **Guardia:** si con `h` = 144 y `m` = 48 el % de pares de 2024-2025 es menor que 60, o pares / `dim_estado` es menor que 5 en la peor ventana, parar (caso 2) y consultar.
- [ ] 1.5 Correr `make test`.

> Traspaso:

## Tramo 2 - F1 por config y selección

- [ ] 2.1 `aggregate.py` (design 4): extraer `episode_counts(block) -> (tp, fp, fn, tn)` de `episode_rows`, que la usa sin cambiar su salida. Tests: regresión de `episode_rows` sobre un bloque sintético; conteos conocidos (días de borde, hora de corte local).
- [ ] 2.2 `dmdc.py` (design 3 y 4): la búsqueda `ampliado` por ventana: factorizar una vez por `(h, m)`, ajustar y predecir las configs únicas, liberar la factorización, copiar las duplicadas; filas comunes de la ventana; `rmse_pond` por serie y tp/fp/fn por config con `zone_frame` y `episode_counts`; suma sobre las 36 `valid` y `f1` (nulo si el denominador es 0). Tests con datos sintéticos: el F1 de una config con predicción perfecta es 1; los días son los mismos para todas las configs; las duplicadas repiten puntaje y F1; `base` no calcula F1.
- [ ] 2.3 `dmdc.py` y `zona.py` (design 5): `en_tolerancia`, elección por F1 (empate: menor `puntaje`, luego orden; sin F1: menor `puntaje`) y los campos de `configs.json` (`f1`, `tp`, `fp`, `fn`, `dias`, `en_tolerancia`, `r_efectivo`, `duplicada_de`); `zona/params.json` con `espacio`, `retardos_meteo` y `seleccion`. Tests: los 4 escenarios del spec (gana el F1 dentro del 2 %, empate, sin F1, borde exacto 1,02) y los campos presentes; `base` sin los campos nuevos.
- [ ] 2.4 `dmdc.py` y `zona.py` (design 6): `control_test` con la mejor por `puntaje` y la elegida (ajuste extra de `test` solo si difieren), `rmse_pond` y F1 con `aggregate`, sin predicciones por hora. Tests: mejor = elegida repite el valor; mejor distinta ajusta una vez más; el valor de la elegida es igual al de las métricas de test de la campaña.
- [ ] 2.5 Correr `make test`.

> Traspaso:

## Tramo 3 - Meteo guardada y dashboard

- [ ] 3.1 `zona.py` y `dmdc.py` (design 7): con meteo, escribir `zona/meteo_test.parquet` (z-score de la ventana `test`) y `test_meteo_media`/`test_meteo_desv` en `operadores.npz`. Tests: el parquet es igual a la meteo con que se predijo el test; sin meteo no se escribe; `operadores.npz` trae las dos claves.
- [ ] 3.2 `zona_frame.ventana_data` y `dashboard/calc/dmd_shap.py`, `empuje.py` (design 8): `ventana_data(..., meteo=...)` omite la imputación; `cargar` y `empuje` usan `meteo_test.parquet` si existe y, si no, reimputan como en 011. Tests: con meteo guardada no se llama a `imputar_meteo` (espía); sin ella, el resultado es el de antes.
- [ ] 3.3 `dashboard/calc/dmd_shap.py` (design 8): `retardos_meteo` desde `zona/params.json` (24 si falta) en `state_dim`, estados y `shap_meteo`; grupos de retardo de MP hasta 120–143 h. Tests: grupos para `h` = 24, 48, 72, 96 y 144; suma exacta sintética con `m` = 48.
- [ ] 3.4 Test de integración sintético del job `ampliado` (espacio reducido por parámetro de test, 6 series, meteo y calendario): 6 carpetas, `zona/` con 6 archivos, `configs.json` con 72 entradas y `control_test`, `params.json` con `espacio`, `retardos_meteo` y `seleccion`, y un solo campo `elegida`.
- [ ] 3.5 Correr `make test`.

> Traspaso:

## Tramo 4 - Smoke y campañas

Sin código nuevo en `src/` salvo los JSON: comandos o scripts desechables que no se commitean.

- [ ] 4.1 Smoke (design 11) con `data/` en el contenedor dev: 3 casos (barato: `h` 48, `m` 24, `r` 256; medio: `h` 96, `m` 48, `r` 384; caro: `h` 144, `m` 48, `r` completo), cada uno **1 ventana (2023-01), sin bootstrap ni búsqueda**, tope de 15 min por caso (si un caso lo pasa, parar y consultar). Medir por caso SVD, ajuste ridge, `rollout_regressors` + predicción de `valid`, F1 de la config e imputación de la ventana. Anotar cada tiempo, el tamaño de `K` y `U` del caso caro y el conteo.
- [ ] 4.2 Cota y `max_runtime_s` (design 11): extrapolar por conteo y anotar el resultado: cota × 3, hacia arriba a múltiplo de 600, no menor que 3600. Crear `campaigns/dmda-meteo-sin-pesos.json` y `campaigns/dmda-meteo-cal-sin-pesos.json` (`dmd_entradas`, `zona`, `pesos` false, `espacio` `"ampliado"`, `n_boot` 100, `ml.m5.2xlarge`, on-demand, ese `max_runtime_s`). Test que los valida con `campaign.py` (nombres y largo de D18).
- [ ] 4.3 Commitear todo (el árbol debe quedar limpio) y construir la imagen; anotar el tag impreso:
  ```powershell
  python scripts/campaign.py build
  ```
- [ ] 4.4 Correr `make test`.

> Traspaso:

## Tramo 5 - AWS

- [ ] 5.1 [OPERADOR] Empujar la imagen (`<sha>` = el de 4.3). Confirmar al terminar:
  ```powershell
  $repo = terraform -chdir=infra output -raw ecr_train_url
  aws ecr get-login-password --region us-east-1 --profile desareca_dev | Set-Content -NoNewline -Encoding ascii $env:TEMP\ecr.txt
  cmd /c "docker login --username AWS --password-stdin $($repo.Split('/')[0]) < $env:TEMP\ecr.txt"
  docker tag sinca-train:<sha> "${repo}:<sha>"
  docker push "${repo}:<sha>"
  ```
- [ ] 5.2 [OPERADOR] Lanzar el lote con las 2 campañas (concurrencia 2; si la cuota de `ml.m5.2xlarge` no alcanza, el Retry de D44 espera). El comando vuelve sin esperar; pasar el id del lote impreso:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/dmda-meteo-sin-pesos.json campaigns/dmda-meteo-cal-sin-pesos.json --image-tag <sha> --concurrencia 2
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  ```
- [ ] 5.3 [OPERADOR] Al terminar, leer el tiempo real de cada job y confirmar que cabe en `max_runtime_s`. Anotar ambos tiempos en el traspaso. Un `Stopped` por timeout se lee en `TrainingJobStatus`: parar y consultar; subir `max_runtime_s` y relanzar es decisión del operador:
  ```powershell
  aws sagemaker describe-training-job --training-job-name sinca-<campaña-meteo>-zona --profile desareca_dev --query "[TrainingJobStatus,TrainingTimeInSeconds,BillableTimeInSeconds]"
  aws sagemaker describe-training-job --training-job-name sinca-<campaña-meteo-cal>-zona --profile desareca_dev --query "[TrainingJobStatus,TrainingTimeInSeconds,BillableTimeInSeconds]"
  ```
- [ ] 5.4 [OPERADOR] Importar las 2 campañas (`docker compose up -d mlflow` antes si hace falta) y confirmar. Verificar 7 runs por experimento, `icap_zona` con clasificación, `modos.parquet` con las 37 ventanas, `configs.json` con 72 entradas y `control_test`, `zona/params.json` con `espacio`, `retardos_meteo`, `dim_estado` y `seleccion`, y `meteo_test.parquet`:
  ```powershell
  docker compose run --rm dev python scripts/import_run.py <campaña-meteo>
  docker compose run --rm dev python scripts/import_run.py <campaña-meteo-cal>
  ```

> Traspaso:

## Tramo 6 - Comparación y cierre

- [ ] 6.1 Comparar (design 12, D23, D32) y guardar en `EXPERIMENT-LOG.md` (plantilla). Comparación de las 6 por horas comunes y, aparte, cada nueva contra su homóloga de 011:
  ```powershell
  docker compose run --rm dev python scripts/compare.py persistencia-20261127-2352 lightgbm-b-20261128-1128 dmd-meteo-sin-pesos-20261202-0015 dmd-meteo-cal-sin-pesos-20261202-0002 <campaña-meteo> <campaña-meteo-cal> --nombre dmd-ampliado
  docker compose run --rm dev python scripts/compare.py dmd-meteo-sin-pesos-20261202-0015 <campaña-meteo> --nombre dmd-ampliado-meteo
  docker compose run --rm dev python scripts/compare.py dmd-meteo-cal-sin-pesos-20261202-0002 <campaña-meteo-cal> --nombre dmd-ampliado-meteo-cal
  ```
- [ ] 6.2 Escribir la entrada de `EXPERIMENT-LOG.md`: tabla por horas comunes en `rmse_pond` (valid, test, ref) y clasificación del `ICAP_zona` (matriz, `accuracy`, `recall`, `precision`, `f1`; valid y test); horas comunes que quedan; configuración elegida de cada una (¿en el borde del espacio?, ¿|λ| > 1?); tabla completa (config, `puntaje`, F1, `en_tolerancia`) y `control_test` (la elegida contra la mejor por `rmse_pond`); efecto del espacio y de la selección frente a la homóloga de 011; conclusión. Anotar que los modos con meteo, calendario o `h` distinto no se comparan como el mismo sistema, que el MLflow del baseline no trae la clasificación (fuente: `metricas.parquet`) y los tiempos reales de 5.3. `HALLAZGO:` solo con cifras que afecten features, partición, modelado o decisiones, sin recomendaciones.
- [ ] 6.3 Correr `make test-real` (D45: el change toca el job y el dashboard). Debe incluir la suma exacta del SHAP y contra `predictions.parquet` en las 2 campañas nuevas, la meteo guardada igual a la reimputada y `control_test` igual a `metricas.parquet`.
- [ ] 6.4 Verificar el criterio de cierre y anotarlo en el traspaso: (1) lote y campañas `COMPLETA`, tiempos dentro de `max_runtime_s`; (2) `configs.json` con 72 entradas, `f1` y elegida por la regla, `icap_zona` con clasificación, `retardos_meteo`, `dim_estado` y meteo de test; (3) SHAP de las 2 nuevas sin reimputar y 011 igual; (4) tabla comparativa con conclusión; (5) `make test` y `make test-real` en verde, 011 sin cambios. Correr `make test`.

> Traspaso:

## Notas de implementación

