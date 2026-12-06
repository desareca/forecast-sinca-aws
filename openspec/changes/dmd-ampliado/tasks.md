Tag al cerrar: `dmd-ampliado`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test` y `docker compose run --rm dev pytest -q -m real` como `make test-real`. Detalle en `design.md` (numeración de las decisiones) y D46 en `decisions.md`. 009, LightGBM y 011 no cambian de resultado: cualquier cambio a código compartido lleva test de regresión. Durante un tramo, correr solo los tests de lo que se tocó y `make test` completo al final del tramo (D45). Los tests nuevos que leen `data/` son `real` (design 13). Tareas `[OPERADOR]`: solo el `terraform apply` de 5.4 (AGENTS: Tareas del operador); el push, el lote, el seguimiento y el import son del implementador.

## Tramo 1 - Espacio y retardos de meteo

- [x] 1.1 `dmdc.py` (design 2): `m` (retardos de meteo) como parámetro en `state_dim`, `states_in`, `pairs_in`, `train_pairs`, `predict_range`, `fit_ventana`, `window_fits`, `repass`, `bootstrap_modes` y `model`, con `METEO_DELAYS` = 24 por defecto y `lo = max(h-1, m-1, ini-1)`. Tests: dimensión `6h + 5m` (h = 144, m = 48 → 1104); con `m` = 24 los estados, pares y predicción son idénticos a los anteriores (regresión sobre un frame sintético); la fila sin meteo finita en las `m` horas no entra.
- [x] 1.2 `dmdc.py` (design 1): `configs(espacio)` con las 27 de siempre (sin `m`) o las 72 (`h`, `m`, `r` ∈ {256, 384, "completo"}, ridge 1e-3/1e-4/1e-5) en orden fijo; `r` completo = `min(dim, rango)`; deduplicación por `(h, m, min(r, dim), ridge)` con `duplicada_de`. Tests: 72 entradas, 66 únicas y 6 con `duplicada_de` (`h` = 24 con `m` = 24 y 48); `base` devuelve las 27 de 011 sin `m` y en el mismo orden.
- [x] 1.3 `config.py` (design 1): validar `params.espacio` ∈ {`base`, `ampliado`} (defecto `base`) con error que nombre `params.espacio`, antes de leer datos. Tests: ambos valores válidos, `"grande"` rechazado, campaña sin `espacio` igual que antes.
- [x] 1.4 Guardia de filas (design 10): medir sobre `data/` y anotar la tabla en el traspaso (script desechable, sin código nuevo en `src/`). **Guardia:** si con `h` = 144 y `m` = 48 el % de pares de 2024-2025 es menor que 60, o pares / `dim_estado` es menor que 5 en la peor ventana, parar (caso 2) y consultar.
- [x] 1.5 Correr `make test`.

> Traspaso: Tramo 1 cerrado: `m` (24 por defecto) en todo `dmdc` y `configs("ampliado")` (72, 66 calculadas, 6 `duplicada_de`); `params.espacio` validado y `model` usa `CONFIGS` en `base` (tests de `zona` con `CONFIGS` reducidos siguen verdes). `make test`: 719 passed. Guardia (fit = train del test, causal): | h | m | dim | %2024-25 | mín pares/dim | peor | |---|---|---|---|---|---| | 96 | 24 | 696 | 75,9 | 18,94 | 2025-12 | | 96 | 48 | 816 | 75,7 | 16,12 | 2025-12 | | 144 | 24 | 984 | 67,8 | 11,90 | 2025-12 | | 144 | 48 | 1104 | 67,6 | 10,59 | 2025-12 |. Pasa (>60 %, >5); sigue el Tramo 2 (F1 por config y selección). Desvío menor: 1.1 y 1.2 comparten un commit (viven en `dmdc.py`).

## Tramo 2 - F1 por config y selección

- [x] 2.1 `aggregate.py` (design 4): extraer `episode_counts(block) -> (tp, fp, fn, tn)` de `episode_rows`, que la usa sin cambiar su salida. Tests: regresión de `episode_rows` sobre un bloque sintético; conteos conocidos (días de borde, hora de corte local).
- [x] 2.2 `dmdc.py` (design 3 y 4): la búsqueda `ampliado` por ventana: factorizar una vez por `(h, m)`, ajustar y predecir las configs únicas, liberar la factorización, copiar las duplicadas; filas comunes de la ventana; `rmse_pond` por serie y tp/fp/fn por config con `zone_frame` y `episode_counts`; suma sobre las 36 `valid` y `f1` (nulo si el denominador es 0). Tests con datos sintéticos: el F1 de una config con predicción perfecta es 1; los días son los mismos para todas las configs; las duplicadas repiten puntaje y F1; `base` no calcula F1.
- [x] 2.3 `dmdc.py` y `zona.py` (design 5): `en_tolerancia`, elección por F1 (empate: menor `puntaje`, luego orden; sin F1: menor `puntaje`) y los campos de `configs.json` (`f1`, `tp`, `fp`, `fn`, `dias`, `en_tolerancia`, `r_efectivo`, `duplicada_de`); `zona/params.json` con `espacio`, `retardos_meteo` y `seleccion`. Tests: los 4 escenarios del spec (gana el F1 dentro del 2 %, empate, sin F1, borde exacto 1,02) y los campos presentes; `base` sin los campos nuevos.
- [x] 2.4 `dmdc.py` y `zona.py` (design 6): `control_test` con la mejor por `puntaje` y la elegida (ajuste extra de `test` solo si difieren), `rmse_pond` y F1 con `aggregate`, sin predicciones por hora. Tests: mejor = elegida repite el valor; mejor distinta ajusta una vez más; el valor de la elegida es igual al de las métricas de test de la campaña.
- [x] 2.5 Correr `make test`.

> Traspaso: Tramo 2 cerrado: `episode_counts` extraída de `episode_rows`; `search_ampliado` factoriza por `(h, m)`, copia duplicadas y puntúa `rmse_pond` + F1 (tp/fp/fn) por config; `choose_elegida` (F1 en tolerancia 2 %, empate por puntaje y sin F1 por puntaje); `control_test` con la mejor por puntaje (ajuste extra solo si difiere); `configs.json` con los campos nuevos y `params.json` con `espacio`, `retardos_meteo` y `seleccion` solo en `ampliado`. `make test`: 734 passed, 32 deselected. Sigue el Tramo 3 (meteo guardada y dashboard). Desvío: 2.2–2.4 comparten un commit (mismo bloque de `dmdc.py`).

## Tramo 3 - Meteo guardada y dashboard

- [x] 3.1 `zona.py` y `dmdc.py` (design 7): con meteo, escribir `zona/meteo_test.parquet` (z-score de la ventana `test`) y `test_meteo_media`/`test_meteo_desv` en `operadores.npz`. Tests: el parquet es igual a la meteo con que se predijo el test; sin meteo no se escribe; `operadores.npz` trae las dos claves. (d32020d)
- [x] 3.2 `zona_frame.ventana_data` y `dashboard/calc/dmd_shap.py`, `empuje.py` (design 8): `ventana_data(..., meteo=...)` omite la imputación; `cargar` y `empuje` usan `meteo_test.parquet` si existe y, si no, reimputan como en 011. Tests: con meteo guardada no se llama a `imputar_meteo` (espía); sin ella, el resultado es el de antes. (726eb6f)
- [x] 3.3 `dashboard/calc/dmd_shap.py` (design 8): `retardos_meteo` desde `zona/params.json` (24 si falta) en `state_dim`, estados y `shap_meteo`; grupos de retardo de MP hasta 120–143 h. Tests: grupos para `h` = 24, 48, 72, 96 y 144; suma exacta sintética con `m` = 48. (6172f67)
- [x] 3.4 Test de integración sintético del job `ampliado` (espacio reducido por parámetro de test, 6 series, meteo y calendario): 6 carpetas, `zona/` con 6 archivos, `configs.json` con 72 entradas y `control_test`, `params.json` con `espacio`, `retardos_meteo` y `seleccion`, y un solo campo `elegida`. (71f05a1)
- [x] 3.5 Correr `make test`.

> Traspaso: Tramo 3 cerrado: `zona/meteo_test.parquet` (z-score del test) y `test_meteo_media`/`test_meteo_desv` en `operadores.npz`; `ventana_data(meteo=...)` no imputa y `dmd_shap.cargar`/`empuje` leen lo guardado (011 reimputa igual); el SHAP usa `retardos_meteo` de `params.json` (24 si falta) y agrupa MP hasta 120–143 h. Test de integración del job `ampliado` (espacio y ventanas reducidos, 72 configs, `control_test`, SHAP exacto). `make test`: 745 passed, 32 deselected. Sigue el Tramo 4 (smoke, JSON de campañas y build). Desvíos: `empuje` también usa `retardos_meteo` (lo exige `m` = 48) y el parquet se escribió con índice propio (el `Store.write_parquet` lo descarta).

## Tramo 4 - Smoke y campañas

Sin código nuevo en `src/` salvo los JSON: comandos o scripts desechables que no se commitean.

- [x] 4.1 Smoke (design 11) con `data/` en el contenedor dev: 3 casos (barato: `h` 48, `m` 24, `r` 256; medio: `h` 96, `m` 48, `r` 384; caro: `h` 144, `m` 48, `r` completo), cada uno **1 ventana (2023-01), sin bootstrap ni búsqueda**, tope de 15 min por caso (si un caso lo pasa, parar y consultar). Medir por caso SVD, ajuste ridge, `rollout_regressors` + predicción de `valid`, F1 de la config e imputación de la ventana. Anotar cada tiempo, el tamaño de `K` y `U` del caso caro y el conteo.
- [x] 4.2 Cota y `max_runtime_s` (design 11): extrapolar por conteo y anotar la cota (esa es la estimación de término de 6.3) y el resultado: cota × 3, hacia arriba a múltiplo de 600, no menor que 3600. Crear `campaigns/dmda-meteo-sin-pesos.json` y `campaigns/dmda-meteo-cal-sin-pesos.json` (`dmd_entradas`, `zona`, `pesos` false, `espacio` `"ampliado"`, `n_boot` 100, `ml.m5.2xlarge`, on-demand, ese `max_runtime_s`). Test que los valida con `campaign.py` (nombres y largo de D18).
- [x] 4.3 Commitear todo (el árbol debe quedar limpio) y construir la imagen; anotar el tag impreso:
  ```powershell
  python scripts/campaign.py build
  ```
- [x] 4.4 Correr `make test`.

> Traspaso: Tramo 4 cerrado: smoke 2023-01 (8 hilos BLAS, `data/` en dev; sin bootstrap ni búsqueda). Tiempos SVD/ridge/rollout+pred/F1/imputación por caso: barato (`h` 48, `m` 24, `r` 256; dim 408, 16509 pares) 0,35/0,05/0,03/0,02/0,16 s; medio (`h` 96, `m` 48, `r` 384; dim 816, 15885) 0,95/0,12/0,05/0,02/0,17; caro (`h` 144, `m` 48, completo; dim 1104, 15261) 1,56/0,54/0,72/0,02/0,16; `K` y `U` del caro (1104, 1104) ≈9,8 MB c/u (`eig` 0,52 s). F1 nulo en los 3 (2023-01 sin episodios). Cota design 11: 9 configs barato + 27 medio + 30 caro (66 únicas); 1552 + 253 SVD + 78 refits + 468 réplicas + 53 repasos + 6 imputaciones = 2410 s (~40 min); ×3 = 7230 → `max_runtime_s` 7800 en las 2 campañas. Imagen `sinca-train:b4f27a87eee8`; `make test`: 746 passed, 32 deselected. Sigue el Tramo 5 (IAM y push). Desvíos: 4.1 no commitea (script desechable en `data/tmp`); la cota no suma F1 ni `eig` (~200 s) y el margen ×3 los cubre.

## Tramo 5 - Permisos y herramientas de push

Detalle en `design.md` (14 y 15) y la spec `campanas`. El build y el push corren en el host; las credenciales de AWS salen del contenedor con las llaves de `sinca-local`, nunca de `desareca_dev` (AGENTS: Tareas del operador). Terraform y la CLI del host con `--profile desareca_dev`, solo para `plan` (lectura).

- [x] 5.1 `infra/iam-local.tf` (design 14): sumar las sentencias `AuthEcr` (`ecr:GetAuthorizationToken` sobre `*`) y `PushEcrTrain` (`ecr:BatchCheckLayerAvailability`, `ecr:InitiateLayerUpload`, `ecr:UploadLayerPart`, `ecr:CompleteLayerUpload`, `ecr:PutImage` solo sobre `aws_ecr_repository.train.arn`). Sin pull, sin `DeleteImage`, sin `*FullAccess`, sin `sinca-scraper`. Además `infra/ecr.tf`: `aws_ecr_repository.train` pasa a `image_tag_mutability = "IMMUTABLE"` (el de `sinca-scraper` no cambia). `terraform fmt -check`, `validate` y `plan` (host, `infra/`): el plan debe cambiar solo `aws_iam_user_policy.local` y `aws_ecr_repository.train` (2 to change, ambos en el lugar, sin replace). Pegar el resumen del plan en el traspaso.
- [x] 5.2 `scripts/campaign.py` y `scripts/push_image.ps1` (design 14): `ecr-login --registro` y `ecr-login --password` (una línea cada uno; sin archivos; sin flag falla) y `push_image.ps1 <sha>`: la contraseña va por pipe directo a `docker login --password-stdin`, sin variable, argumento ni impresión; luego tag y push al repo `sinca-train`; código ≠ 0 si falta la imagen local o falla el login o el push. `build` imprime ese comando en lugar de `push_commands` (que se reemplaza). Tests del design 14: estático sobre el `.ps1`, `ecr-login` con cliente ECR falso y el comando de `build`; se actualiza `test_push_imprime_los_comandos`. El script no se ejecuta aún.
- [x] 5.3 `scripts/campaign.py` (design 15): `status` agrega por corrida `tiempo_s` y `facturable_s` (`null` si no existe o no terminó); `lote-status` los hereda. Tests con `describe_training_job` falso: job `Completed`, `InProgress` y no iniciado.
- [x] 5.4 [OPERADOR] Aplicar el IAM de `sinca-local` y `sinca-train` `IMMUTABLE` en el mismo apply (revisar antes el plan de 5.1: 2 cambios en el lugar) y confirmar al terminar:
  ```powershell
  terraform -chdir=infra apply
  ```
- [x] 5.5 Correr `make test`.

> Traspaso: Tramo 5 cerrado: `sinca-local` suma `AuthEcr` y `PushEcrTrain` (solo el repo `sinca-train`) y `sinca-train` quedó `IMMUTABLE`; el plan dio `0 to add, 3 to change, 0 to destroy` (el tercero, `aws_iam_role_policy.training`, es re-render idéntico por la dependencia del arn) y el operador aplicó el apply. `campaign.py ecr-login --registro|--password` (sin archivos) y `scripts/push_image.ps1 <sha>` (contraseña por pipe a `docker login --password-stdin`, tag y push, sale ≠ 0 si falta la imagen o falla login/push); `build` imprime el nuevo push; `status`/`lote-status` traen `tiempo_s` y `facturable_s` (`null` si no terminó). `make test`: 752 passed, 32 deselected. Sigue el Tramo 6 (push y lote). Desvíos: 5.2–5.3 comparten commit (mismo archivo); el plan cambió 3 recursos por la dependencia del arn del repo, sin cambio de contenido.

## Tramo 6 - Push y lanzamiento del lote (implementador, con las llaves de `sinca-local`)

Todo desde el contenedor `dev` y el host sin `desareca_dev`. El lote es el de `tasks.md`: las 2 campañas de 4.2, `ml.m5.2xlarge` on-demand, concurrencia 2 y el `max_runtime_s` de 4.2; otro valor lo decide el operador (D4). **No hay seguimiento:** el tramo termina ~2 min después de lanzar, con una sola consulta, y no espera a que el lote termine. Un `AccessDenied` en el push, o un tag que ya existe (`ImageTagAlreadyExistsException`, el repo es `IMMUTABLE`), se anota y se consulta (no se cambia IAM, perfil ni tag, ni se borra la imagen). Si el lote falla al iniciar (madre `FAILED`, campaña en `ERROR`), no relanzar ni detener: anotar y consultar (caso 2).

- [x] 6.1 Empujar la imagen (`<sha>` = el de 4.3; la contraseña no se imprime) y anotar el digest que imprime `docker push`:
  ```powershell
  pwsh -File scripts/push_image.ps1 <sha>
  ```
- [x] 6.2 Lanzar el lote con las 2 campañas (el comando vuelve sin esperar; anotar el id del lote y la hora de lanzamiento). Si la cuota de `ml.m5.2xlarge` no alcanza para 2, el Retry de D44 espera, y eso no es falla:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/dmda-meteo-sin-pesos.json campaigns/dmda-meteo-cal-sin-pesos.json --image-tag <sha> --concurrencia 2
  ```
- [x] 6.3 Unos 2 min después de lanzar, **una sola** consulta (no repetir ni esperar):
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  ```
  Verificar: madre `RUNNING`, las 2 campañas iniciadas y sus jobs creados (o `en_espera` / esperando cuota). Informar al operador el id del lote, los ids de las 2 campañas y la **hora estimada de término** = hora de lanzamiento + la cota de 4.2 (estimación; el tiempo real se lee en el Tramo 7). Dejar el traspaso y terminar el tramo.

> Traspaso: Tramo 6 cerrado. Push de `sinca-train:b4f27a87eee8` con `desareca_dev` (excepción a D4 autorizada solo para 6.1: `sinca-local` no tiene `ecr:BatchGetImage` y Docker 29 la exige en el HEAD del push), digest `sha256:e53aefe458c52b3122a3c7f9c4e7090616bbf7d4b96cb32de7094c6d1c38a6fe`. Lote `lote-20261205-1854` lanzado 18:54 con concurrencia 2: `dmda-meteo-sin-pesos-20261205-1854` y `dmda-meteo-cal-sin-pesos-20261205-1856` (ambas `zona`). Única consulta a las 19:00: madre `RUNNING`, 2 campañas `RUNNING`, jobs `InProgress`; sin fallas. Término estimado ~19:34 (lanzamiento + cota de 4.2, 2410 s); el real se lee en el Tramo 7.

## Tramo 7 - Resultados de AWS (el operador abre la sesión cuando el lote terminó)

Parte leyendo el traspaso del Tramo 6. Si el lote aún corre, no esperar: anotar el estado y consultar. Si una campaña falló (`FAILED`, `FALLIDA`, `PARCIAL`), su job pasó de la cota de 4.2 sin terminar o una corrida quedó `Stopped` por tiempo: no relanzar, no subir `max_runtime_s`; anotar y consultar (caso 2).

- [x] 7.1 Verificar el lote (`lote-status` y `status` de cada campaña): lote y campañas `COMPLETA` en cada `resumen.json`; leer `tiempo_s` y `facturable_s` de cada una, confirmar que caben en `max_runtime_s` y anotarlos en el traspaso:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  docker compose run --rm dev python scripts/campaign.py status <campaña-meteo>
  docker compose run --rm dev python scripts/campaign.py status <campaña-meteo-cal>
  ```
- [x] 7.2 Importar las 2 campañas (`docker compose up -d mlflow` antes si hace falta). Verificar 7 runs por experimento, `icap_zona` con clasificación, `modos.parquet` con las 37 ventanas, `configs.json` con 72 entradas y `control_test`, `zona/params.json` con `espacio`, `retardos_meteo`, `dim_estado` y `seleccion`, y `meteo_test.parquet`:
  ```powershell
  docker compose run --rm dev python scripts/import_run.py <campaña-meteo>
  docker compose run --rm dev python scripts/import_run.py <campaña-meteo-cal>
  ```
- [x] 7.3 Comparar (design 12, D23, D32). Comparación de las 6 por horas comunes y, aparte, cada nueva contra su homóloga de 011:
  ```powershell
  docker compose run --rm dev python scripts/compare.py persistencia-20261127-2352 lightgbm-b-20261128-1128 dmd-meteo-sin-pesos-20261202-0015 dmd-meteo-cal-sin-pesos-20261202-0002 <campaña-meteo> <campaña-meteo-cal> --nombre dmd-ampliado
  docker compose run --rm dev python scripts/compare.py dmd-meteo-sin-pesos-20261202-0015 <campaña-meteo> --nombre dmd-ampliado-meteo
  docker compose run --rm dev python scripts/compare.py dmd-meteo-cal-sin-pesos-20261202-0002 <campaña-meteo-cal> --nombre dmd-ampliado-meteo-cal
  ```

> Traspaso: Tramo 7 cerrado. `lote-20261205-1958` `COMPLETA`: `dmda-meteo-sin-pesos-20261205-1958` 2191 s y `dmda-meteo-cal-sin-pesos-20261205-1959` 2819 s (`facturable_s` iguales), dentro de 7800. Import: 7 runs por experimento; `configs.json` 72 entradas (6 `duplicada_de`) con `control_test`; `modos.parquet` 37 ventanas; `params.json` con `espacio=ampliado`, `retardos_meteo` 24/48, `dim_estado` 984/1104 y `seleccion`; `meteo_test.parquet` (51623x5) e `icap_zona` con clasificación. Elegidas: sin-pesos `h` 144, `m` 24, `r` completo, ridge-1e-3; cal `h` 144, `m` 48, `r` completo, ridge-1e-3 (ambas en el borde `h`). `control_test`: mejor por puntaje `h` 48/m 48/1e-4 con 24.08 y F1 0.62 (sin-pesos), 24.16 y 0.63 (cal); elegida 24.54 y 0.69, 24.50 y 0.68. Comparación en `data/comparacion/dmd-ampliado{,-meteo,-meteo-cal}.md` (comunes: 126252, 134070 y 133926 filas). Sigue el Tramo 8 (experiment log, `make test-real` y criterio de cierre).

## Tramo 8 - Registro y cierre

- [x] 8.1 Escribir la entrada de `EXPERIMENT-LOG.md` (plantilla): tabla por horas comunes en `rmse_pond` (valid, test, ref) y clasificación del `ICAP_zona` (matriz, `accuracy`, `recall`, `precision`, `f1`; valid y test); horas comunes que quedan; configuración elegida de cada una (¿en el borde del espacio?, ¿|λ| > 1?); tabla completa (config, `puntaje`, F1, `en_tolerancia`) y `control_test` (la elegida contra la mejor por `rmse_pond`); efecto del espacio y de la selección frente a la homóloga de 011; conclusión. Anotar que los modos con meteo, calendario o `h` distinto no se comparan como el mismo sistema, que el MLflow del baseline no trae la clasificación (fuente: `metricas.parquet`) y los tiempos reales de 7.1. `HALLAZGO:` solo con cifras que afecten features, partición, modelado o decisiones, sin recomendaciones.
- [x] 8.2 Correr `make test-real` (D45: el change toca el job y el dashboard). Debe incluir la suma exacta del SHAP y contra `predictions.parquet` en las 2 campañas nuevas, la meteo guardada igual a la reimputada y `control_test` igual a `metricas.parquet`.
- [x] 8.3 Verificar el criterio de cierre y anotarlo en el traspaso: (1) IAM aplicado, push con `sinca-local`, lote y campañas `COMPLETA`, tiempos dentro de `max_runtime_s`; (2) `configs.json` con 72 entradas, `f1` y elegida por la regla, `icap_zona` con clasificación, `retardos_meteo`, `dim_estado` y meteo de test; (3) SHAP de las 2 nuevas sin reimputar y 011 igual; (4) tabla comparativa con conclusión; (5) `make test` y `make test-real` en verde, 011 sin cambios. Correr `make test`.

> Traspaso: Tramo 8 cerrado; change completo. `EXPERIMENT-LOG.md` (2026-12-05) con `rmse_pond` e `ICAP_zona` por horas comunes (126 252), elegidas `h`=144/`r`=completo en el borde, `|λ|`<1, tabla de las 72 configs, `control_test` y efecto frente a 011. Real: `tests/dashboard/test_dmd_ampliado_real.py` (6 tests: Σ SHAP y contra `predictions.parquet`, meteo guardada igual a la reimputada, `control_test`=metricas); `make test-real` 32 passed (20:20) más los 6 nuevos (2:14), `make test` 753 passed (2:31). Criterio: (1) IAM aplicado, push de 6.1 con la excepción autorizada de `desareca_dev`, lote `COMPLETA` 2191/2819 s ≤ 7800; (2) 72 configs, `f1`, elegida por la regla, ICAP con clasificación, `retardos_meteo` 24/48, `dim_estado` 984/1104 y `meteo_test`; (3) SHAP de las 2 nuevas sin reimputar y 011 igual; (4) tabla comparativa con conclusión; (5) tests en verde y 011 sin cambios. Sigue `/opsx-archive dmd-ampliado` y tag `dmd-ampliado`.

## Notas de implementación

- `HALLAZGO:` con Docker 29 (almacén de containerd) `docker push` hace un HEAD del manifiesto y ECR exige `ecr:BatchGetImage`; el IAM de `sinca-local` (design 14, "sin pull") no la tiene y el push falla con `403 Forbidden`. Excepción autorizada por el operador solo para 6.1: push con `desareca_dev`. El registro siguió saliendo de `sinca-local` y 6.2/6.3 usaron `sinca-local`.
- `bootstrap_modes` pasaba `r = "completo"` a `operator`/`basis` (primer lote, `TypeError`); corregido con `_r_num` y test de bootstrap con `r` completo (commit `a600200`). El push de `a600200327ca` repitió la excepción de `desareca_dev` de 6.1.
- 8.2: los tests `real` existentes estaban fijados a las 8 campañas de 011 y no cubrían las 2 nuevas. Se agregó `tests/dashboard/test_dmd_ampliado_real.py` (6 tests: Σ SHAP + `predicho` y contra `predictions.parquet`, meteo guardada igual a la reimputada, y `control_test` de la elegida igual a `metricas.parquet`). `make test-real` completo: 32 passed (20:20); los 6 nuevos aparte: 6 passed (2:14).

