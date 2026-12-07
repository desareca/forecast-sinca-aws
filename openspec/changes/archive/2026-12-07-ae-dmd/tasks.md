Tag al cerrar: `ae-dmd`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test` y `docker compose run --rm dev pytest -q -m real` como `make test-real`. Detalle en `design.md` (numeración de las decisiones), D47 y D48 en `decisions.md`. 009, 011, `dmd-ampliado` y LightGBM no cambian de resultado: cualquier cambio a código compartido (`dmdc`, `zona`, `config`) lleva test de regresión. Durante un tramo, correr solo los tests de lo que se tocó y `make test` completo al final del tramo (D45). Los tests nuevos que leen `data/` son `real` (design 17). Tareas `[OPERADOR]`: solo el `terraform apply` de 1.3 (AGENTS: Tareas del operador); el build, el push, el lote, el seguimiento y el import son del implementador.

**Pase automático (primer change con él).** Cada tramo termina con `make test` en verde y su `> Traspaso:`, y se pasa al siguiente con `siguiente_tramo` si se cumplen las condiciones de AGENTS. Cada tramo dice abajo cómo termina: **pase** o **parada**. Paradas previstas: Tramo 1 (`[OPERADOR]`), Tramo 7 (solo si el tiempo de un caso, la curva de pérdida o la cota se salen de lo previsto), Tramo 8 (lote lanzado, caso 5: sin pase) y Tramo 9 (lo abre el operador con el lote terminado). Cualquier otra duda es el caso 2 (anotar en `## Notas de implementación` y consultar).

## Tramo 1 - IAM para el push con `sinca-local`

Fin del tramo: **parada `[OPERADOR]`** en 1.3 (no hay pase). El operador confirma y abre `/opsx-apply ae-dmd`: la sesión nueva sigue en 1.4, cierra el tramo y hace el pase.

- [x] 1.1 `infra/iam-local.tf` (design 14 de `dmd-ampliado`, D48): sumar `ecr:BatchGetImage` a la sentencia `PushEcrTrain`, solo sobre `aws_ecr_repository.train.arn`. Sin `GetDownloadUrlForLayer`, sin `DeleteImage`, sin `*FullAccess`, sin otros repos.
- [x] 1.2 `terraform fmt -check`, `validate` y `plan` (host, `-chdir=infra`, `--profile desareca_dev`, solo lectura): el plan debe cambiar solo `aws_iam_user_policy.local` (1 to change, en el lugar, sin replace). Pegar el resumen del plan en el traspaso. Test estático (`make test`) de que la sentencia no contiene `ecr:DeleteImage`, `ecr:GetDownloadUrlForLayer` ni `ecr:*`.
- [x] 1.3 [OPERADOR] Revisar el plan de 1.2 y aplicar; confirmar al terminar:
  ```powershell
  terraform -chdir=infra apply
  ```
- [x] 1.4 Verificar con las llaves de `sinca-local` (contenedor `dev`, solo lectura; no sube nada) que `BatchGetImage` funciona sobre un tag existente de `sinca-train` (por ejemplo `b4f27a87eee8`):
  ```powershell
  docker compose run --rm dev python -c "import boto3; r = boto3.client('ecr', region_name='us-east-1').batch_get_image(repositoryName='sinca-train', imageIds=[{'imageTag': 'b4f27a87eee8'}]); print(len(r['images']), r['failures'])"
  ```
  Esperado: `1 []`. Si da `AccessDenied` u otro fallo, no tocar IAM ni usar `desareca_dev`: anotar y consultar (caso 2).
- [x] 1.5 Correr `make test`.

> Traspaso: Tramo 1 cerrado: `sinca-local` suma `ecr:BatchGetImage` solo en `PushEcrTrain` (sin `DeleteImage`, `GetDownloadUrlForLayer` ni `ecr:*`, con test estático), el operador aplicó el plan (`0 to add, 1 to change, 0 to destroy`, solo `aws_iam_user_policy.local`) y `BatchGetImage` sobre el tag `b4f27a87eee8` devolvió `1 []`. `make test`: 754 passed, 38 deselected. Sigue el Tramo 2 (`torch` y validación de params). Sin desvíos.

## Tramo 2 - `torch` y validación de params

Fin del tramo: **pase** al Tramo 3.

- [x] 2.1 `pyproject.toml` (design 11): sumar `torch>=2.4,<3` al extra `train`. `docker/train.Dockerfile` y `docker/dev.Dockerfile`: instalar antes `torch` desde `https://download.pytorch.org/whl/cpu` y luego el extra (para que pip no baje la rueda con CUDA). Reconstruir `dev` (`docker compose build dev`) y verificar `torch.__version__`, `torch.cuda.is_available()` falso y que `pip list` no trae paquetes `nvidia-*`. Anotar en el traspaso la versión de `torch` y el tamaño de la imagen `dev`.
- [x] 2.2 `config.py` (design 1): registrar `ae_dmd` en `ZONE_MODELS` sin importar `torch` al cargar el módulo (módulo `aedmd.py` con un `model` provisorio que lanza `NotImplementedError`), y `_ae_params`: `entradas` (con `meteo` obligatoria), `encoder`, `beta` (obligatorios), `h`, `m`, `epocas`, `semillas`, `seed`, `paso_ventanas`, `pasos_entrenamiento` con sus defectos y rangos; el error nombra `params.<campo>` y se lanza antes de leer datos. Tests: config válida con los defectos de la spec; `encoder = "gru"`, `beta = 2`, `entradas = ["calendario"]`, `m = 36`, `pasos_entrenamiento = 25`, un campo obligatorio ausente; `ae_dmd` con el run `pm25-enc` rechazado mencionando `run`; importar `sinca.train.config` no importa `torch` (`sys.modules`).
- [x] 2.3 Correr `make test`.

> Traspaso: Tramo 2 cerrado: `torch` 2.15.0+cpu en `dev` y `train` (`cuda` falso, sin paquetes `nvidia-*`; imagen `dev` 3 GB); `ae_dmd` registrado con `_ae_params` (meteo obligatoria, encoder, beta, defaults y rangos, sin importar `torch`) y el test estático de config. `make test`: 766 passed, 38 deselected. Sigue el Tramo 3 (redes, ridge y entrenamiento). Sin desvíos.

## Tramo 3 - Redes, ridge latente y entrenamiento de una ventana

Fin del tramo: **pase** al Tramo 4.

- [x] 3.1 `aedmd.py` (design 2 y 3): `build_net(encoder, h, m, d)` con el encoder MLP y el Conv1D y el decoder común (importan `torch` dentro de la función), y el reordenamiento del estado a `(canales, tiempo)` para el Conv1D según `dmd.states_in`. Tests: formas con `h` = 144, `m` = 24 y `m` = 48 (984 y 1104 entradas → `d` → 864 salidas); el reordenamiento no pierde ni repite valores y respeta el orden MP/meteo.
- [x] 3.2 `aedmd.py` (design 4): `ridge_latente(Z0, C, Z1, epsilon)` con `λ = ε·σ₁²(Z0)` (devuelve `A` y, con control, `B`) y `rollout_latente(z, A, B, c, pasos)`. Tests: recupera una `A` y una `B` conocidas sin ruido (1e-6); sin calendario no hay `B`; el rollout coincide con las potencias de `A` y la suma con `B c`.
- [x] 3.3 `aedmd.py` (design 5): `fit_ae(pares, ventana, config, beta, epocas, seed, pasos)` con `L_rec` y `L_pred` (filas con target finito, `t + 24` dentro del train, pasos repartidos hasta 24), `A` y `B` recalculadas al inicio de cada época con β = 1, ridge final con el encoder final, y el historial `{rec, pred}` por época. Tests sintéticos chicos: β = 0 baja `L_rec` y no calcula `L_pred`; β = 1 baja `L_pred`; misma semilla da el mismo resultado (1e-6); el historial tiene `epocas` valores; con `pasos_entrenamiento` = 24 usa los 24 pasos.
- [x] 3.4 Correr `make test`.

> Traspaso: Tramo 3 cerrado: `aedmd.py` con `build_net` (MLP y Conv1D, decoder común; `torch` dentro de la función), `_canales` (reordenamiento MP/meteo, verificado contra `dmdc.states_in`), `ridge_latente`, `rollout_latente` y `fit_ae` (`L_rec`, `L_pred` con β, ridge final); 16 tests nuevos. `config` de `fit_ae` = dict `{encoder, h, m, d, ridge}`; `fit_ae` devuelve `(net, A, B, historial)`. Commit único de 3.1 a 3.3 (`49cb1f2`), no uno por tarea. `make test`: 782 passed, 38 deselected. Sigue el Tramo 4 (predicción y ensamble). Sin desvíos.

## Tramo 4 - Predicción, reconstrucción y ensamble

Fin del tramo: **pase** al Tramo 5.

- [x] 4.1 `aedmd.py` (design 6): `predict_range_ae(ventana, modelo, A, B, h, m, ini, fin)` con 24 pasos latentes, decodificación del instante de cada paso y la máscara de `dmdc.predict` (NaN con estado no finito o fila `t` interpolada). Tests: sin fuga (cambiar datos posteriores a `t` no cambia la predicción en `t`); NaN con fila interpolada; mismas posiciones válidas que `dmdc.predict_range` con el mismo estado.
- [x] 4.2 `aedmd.py` (design 6 y 7): `ajustar_semillas(ventana, config, params)` que entrena las `semillas` y devuelve la predicción y la reconstrucción medias, los historiales, `rmse_rec` (z-score del bloque, sobre `valid`) y `lambda_max`. Tests: el ensamble es la media exacta de las 3 semillas; la reconstrucción del instante `t` y el `rmse_rec` de un caso conocido; `lambda_max` igual al mayor `|λ|` de `A`.
- [x] 4.3 Correr `make test`.

> Traspaso: Tramo 4 cerrado: `aedmd.py` con `predict_range_ae` (24 pasos latentes, decodifica el instante `t+k`, promedia; máscara de `dmd.state_mask`, NaN igual que `dmdc.predict_range`), `_reconstruccion` (instante `t` en µg/m³ y `rmse_rec` z-score con la misma máscara) y `ajustar_semillas(ventana, config, params, tramo="valid")` (promedio de semillas, `historiales` por semilla, `lambda_max` medio). `tramo` = parámetro extra para reusar en `test` (6.1) y en el reajuste (5.3). 6 tests nuevos (sin fuga, NaN por fila interpolada, mismas NaN que `dmdc`, reconstrucción conocida, ensamble y `lambda_max`). Commit único de 4.1 a 4.3. `make test`: 788 passed, 38 deselected. Sigue el Tramo 5 (búsqueda y control). Sin desvíos.

## Tramo 5 - Búsqueda, selección y control de test

Fin del tramo: **pase** al Tramo 6.

- [x] 5.1 `aedmd.py` (design 7): `CONFIGS` (12: `d` × ridge, orden fijo) y `ventanas_busqueda(paso)` (`windows()[::paso]`). Tests: 12 entradas sin duplicadas; con `paso` = 3 son 12 ventanas, de `2023-01` a `2025-10`, con abril, julio y octubre de cada año.
- [x] 5.2 `aedmd.py` (design 7): `search_ae(ventanas, configs, params)`: por ventana de búsqueda y config, las 3 semillas, `valid` ensamblado, filas comunes de las 12, `puntaje`, F1/tp/fp/fn/días (con `dmdc._icap_counts`), `rmse_rec`, `lambda_max`, `choose_elegida` y `selection_summary` (más `ventanas`). Tests con espacio reducido: los 4 escenarios de la spec (gana el F1 dentro del 2 %, empate, sin F1, borde exacto 1,02); campos presentes; todas las configs puntúan los mismos días.
- [x] 5.3 `aedmd.py` (design 8): reajuste de la elegida en las 37 ventanas (3 semillas; predicciones de `train`, `valid` y `test` por `(ventana, tramo)`) y `control_test` (mejor por `puntaje` frente a la elegida, ajuste extra de `test` solo si difieren; `rmse_pond` y F1 con `dmdc._tramo_metrics`). Tests: mejor = elegida repite sin ajustar; mejor distinta ajusta una vez.
- [x] 5.4 Correr `make test`.

> Traspaso: Tramo 5 cerrado: edmd.py con CONFIGS (12: d {16,32,64,128} x ridge {1e-2,1e-3,1e-4}), entanas_busqueda(paso) (partition.windows()[::paso]), search_ae (3 semillas por config y ventana, alid ensamblado, filas comunes, puntaje, F1 con dmdc._icap_counts, mse_rec, lambda_max; elige con dmdc.choose_elegida y seleccion + entanas), epass_ae (una vez por ventana: 	rain/alid/	est y reconstruccion+historiales del 	est) y control_test_ae (reajusta la mejor solo si difiere). Los 4 escenarios de seleccion se prueban sobre dmdc.choose_elegida, que es la funcion que usa edmd. Commit unico de 5.1 a 5.3 (como tramos 3 y 4). make test: 799 passed, 38 deselected. Sigue el Tramo 6 (model, zona y campanas). Sin desvios.

## Tramo 6 - Job, salidas y campañas

Fin del tramo: **pase** al Tramo 7.

- [x] 6.1 `aedmd.model(frame, params)` (design 9): une 5.2 y 5.3 y devuelve `(predicciones, diagnostic)` con `configs`, `elegida`, `control_test`, `extra` (`entradas`, `dim_estado`, `meteo`, `control`, `imputacion`, `retardos_meteo`, `ae`, `seleccion`), `reconstruccion` (test, 6 columnas, µg/m³) y `entrenamiento` (curvas del ajuste de test de la elegida, por semilla). Sin `modos`, `temporada` ni `operadores`. Reemplaza el `model` provisorio de 2.2.
- [x] 6.2 `zona.py` (design 9): escribir `zona/reconstruccion.parquet` y `zona/entrenamiento.json` si vienen en `diagnostic`; el resto no cambia. Test de integración sintético (espacio y ventanas reducidos, 6 series, meteo y calendario): 6 carpetas, `zona/` con `params.json`, `configs.json` (con `control_test`), `reconstruccion.parquet` y `entrenamiento.json`, sin `modos.parquet` ni `operadores.npz`; `params.json` con `ae`, `retardos_meteo`, `dim_estado` y `seleccion`. Regresión: el test de integración de `dmd_entradas` no cambia.
- [x] 6.3 Dashboard sin código nuevo (design 10): test sintético de que `listar` incluye una campaña `ae_dmd` y `listar_dmd` la deja fuera (con `modos.parquet` y con `operadores.npz`); y que `import_run` acepta la salida sintética de 6.2 sin `modos.parquet`.
- [x] 6.4 Crear los 6 JSON de `campaigns/` (design 12, en este orden): `aedmd-meteo-mlp-b1`, `aedmd-meteo-conv-b1`, `aedmd-cal-mlp-b1`, `aedmd-cal-conv-b1`, `aedmd-meteo-mlp-b0`, `aedmd-meteo-conv-b0` (`ae_dmd`, `zona`, `max_runtime_s` 21600, provisorio). Test que los valida con `campaign.py` (nombres y largo de D18, params de 2.2).
- [x] 6.5 Correr `make test`.

> Traspaso: Tramo 6 cerrado: `aedmd.model` (`search_ae`, `repass_ae`, `control_test_ae`; `extra` con `ae`, `retardos_meteo`, `dim_estado`, `seleccion`; `reconstruccion` y `entrenamiento`); `zona.run` escribe `reconstruccion.parquet` y `entrenamiento.json`; 6 JSON en `campaigns/aedmd-*` (`max_runtime_s` 21600, provisorio). Tests nuevos: integración `ae_dmd` (6 carpetas, `zona/` sin modos), `import_run` sin `modos.parquet`, `listar`/`listar_dmd` y validación de las 6 campañas. `make test`: 809 passed, 38 deselected. Sigue el Tramo 7 (prueba corta en `sinca-train:smoke`). Sin desvíos.

## Tramo 7 - Prueba corta y cota (imagen en local, sin AWS)

Fin del tramo: **pase** al Tramo 8 si 7.2 y 7.3 no encuentran nada fuera de lo previsto. **Parada (caso 2, sin pase)** si: (a) un caso pasa de 15 min; (b) la curva de pérdida sigue bajando en algún caso (regla de 7.2); o (c) la cota de alguna campaña pasa de 6 h (7.3). En cualquiera, el implementador deja en `## Notas de implementación` la tabla pedida y espera la decisión del operador (por ejemplo, más épocas o menos ventanas); no cambia épocas, ventanas, pasos ni instancia por su cuenta. Sin código nuevo en `src/`: los scripts son desechables y no se commitean (viven en `data/tmp`).

- [x] 7.1 Construir la imagen local y correr los 4 casos (design 13 y D48): {MLP, Conv1D} × β {0, 1}, `m` = 24, `d` = 128, ridge 1e-3, 1 semilla, 20 épocas, en 2 ventanas (`2023-01` y `2025-07`), con `data/` montado y `--cpus 8` (dentro de `sinca-train:smoke`, no en `dev`). Tope de 15 min por caso. Por caso anotar: entrenamiento por ventana, predicción de `valid`, predicción del repaso de una ventana (`train`, `valid`, `test`), `rmse_rec`, F1 de `valid` (puede ser nulo) y la curva `L_rec`/`L_pred` por época:
  ```powershell
  docker build -f docker/train.Dockerfile --build-arg GIT_SHA=smoke -t sinca-train:smoke .
  docker run --rm --cpus 8 -v "${PWD}/data:/app/data" --entrypoint python sinca-train:smoke data/tmp/smoke_ae.py
  ```
- [x] 7.2 (decisión del operador: 20 épocas; la curva sigue bajando, se acepta) Revisar la curva de pérdida (D48): por caso y ventana, tabla con la pérdida total en las épocas 1, 5, 10, 15 y 20 y el cambio relativo entre la media de las épocas 15–17 y la de las 18–20. Si en algún caso la media de las 18–20 es más de 1 % menor, **parar** (b) y consultar antes del push; si no, seguir.
- [x] 7.3 (decisión del operador: se acepta cota > 6 h y `max_runtime_s` = 36000 en los 6 JSON; cota 20 ép.: β1 5,9 h (mlp) y 7,7 h (conv), β0 1,7 y 2,6 h; suma 31,4 h) Cota y `max_runtime_s` (design 13): por campaña, 432·`t_ent` + 432·`t_pred_valid` + 111·`t_ent` + 111·`t_pred_repaso` + 3·`t_ent`, con los tiempos medios del caso de su encoder y β (las campañas con calendario usan el caso β = 1 de su encoder; el calendario suma una `B` chica que no cambia el orden de magnitud). Anotar la cota de cada una y la suma (la estimación del lote de 8.4, con concurrencia 2). Si alguna pasa de 6 h, **parar** (c). Si no: `max_runtime_s` = cota × 3, a múltiplo de 600, no menor que 3600, en los 6 JSON; commitear.
- [x] 7.4 Anotar en el traspaso: la tabla de tiempos por caso, la tabla de la curva, la cota por campaña y el `max_runtime_s` elegido. Correr `make test`.

> Traspaso: Tramo 7 cerrado con decisiones del operador: 20 épocas (curva aceptada), cota > 6 h aceptada, `max_runtime_s` = 36000 en los 6 JSON, 2023-01 reemplazada por 2023-02 en la búsqueda (`REEMPLAZO_BUSQUEDA`). Tiempos, curvas, cota y comparación con `dmda-meteo-sin-pesos` (55,11) en `## Notas de implementación`. `make test`: 808 passed + fix de `test_zona` (sin reemplazo en datos sintéticos), en verde. Sigue el Tramo 8 (build, push y lote).

## Tramo 8 - Build, push y lanzamiento del lote (implementador, con las llaves de `sinca-local`)

Fin del tramo: **parada por lote lanzado (caso 5, sin pase)**: verifica que partió, informa la hora estimada de término y se detiene, sin seguimiento. Todo desde el contenedor `dev` y el host sin `desareca_dev`. El lote es el de este `tasks.md`: las 6 campañas de 6.4 en ese orden, `ml.m5.2xlarge` on-demand, concurrencia 2 y el `max_runtime_s` de 7.3; otro valor lo decide el operador (D4). Un `AccessDenied` en el push o un tag que ya existe (`ImageTagAlreadyExistsException`, el repo es `IMMUTABLE`) se anota y se consulta (no se cambia IAM, perfil ni tag, ni se borra la imagen). Si el lote falla al iniciar (madre `FAILED`, campaña en `ERROR`), no relanzar ni detener: anotar y consultar (caso 2).

- [x] 8.1 Con el árbol limpio (commitear lo pendiente), construir la imagen y anotar el tag impreso:
  ```powershell
  python scripts/campaign.py build
  ```
- [x] 8.2 Empujar la imagen (`<sha>` = el de 8.1; la contraseña no se imprime) y anotar el digest que imprime `docker push`:
  ```powershell
  pwsh -File scripts/push_image.ps1 <sha>
  ```
- [x] 8.3 Lanzar el lote con las 6 campañas (el comando vuelve sin esperar; anotar el id del lote y la hora de lanzamiento). Si la cuota de `ml.m5.2xlarge` no alcanza para 2, el Retry de D44 espera, y eso no es falla:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/aedmd-meteo-mlp-b1.json campaigns/aedmd-meteo-conv-b1.json campaigns/aedmd-cal-mlp-b1.json campaigns/aedmd-cal-conv-b1.json campaigns/aedmd-meteo-mlp-b0.json campaigns/aedmd-meteo-conv-b0.json --image-tag <sha> --concurrencia 2
  ```
- [x] 8.4 Unos 2 min después de lanzar, **una sola** consulta (no repetir ni esperar):
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  ```
  Verificar: madre `RUNNING`, 2 campañas iniciadas con sus jobs creados y las otras 4 `en_espera`. Informar el id del lote, los ids de las 6 campañas y la **hora estimada de término** = lanzamiento + (suma de las cotas de 7.3) / 2 (estimación; el tiempo real se lee en el Tramo 9). Dejar el traspaso y terminar el tramo.

> Traspaso: Tramo 8 cerrado (parada caso 5, sin pase). 8.1 imagen `sinca-train:e09b5522bca7` (build con torch 2.15.0+cpu). 8.2 push a ECR, digest `sha256:568dee641fa9d5b2d38e2cd18d154ca3cdaecb53c91e4678ab2cf7d31fbafd85`. 8.3 lote `lote-20261206-0142` (ejecución `sinca-lote:lote-20261206-0142`), concurrencia 2, lanzado 01:51 (hora local, UTC-3). Ids: `aedmd-meteo-mlp-b1-20261206-0142`, `aedmd-meteo-conv-b1-20261206-0143`, `aedmd-cal-mlp-b1-20261206-0145`, `aedmd-cal-conv-b1-20261206-0146`, `aedmd-meteo-mlp-b0-20261206-0147`, `aedmd-meteo-conv-b0-20261206-0149`. 8.4 (una consulta, ~2 min): madre `RUNNING`; `meteo-mlp-b1` y `meteo-conv-b1` `RUNNING` (zona InProgress); las 4 restantes `en_espera`. Hora estimada de término ≈ 17:30 (UTC-3) = lanzamiento + 31,4 h / 2. Sigue el Tramo 9 cuando el operador lo abra con el lote terminado. **Duplicado:** el operador eligió opción 1 (detener 0142). No se pudo: `sinca-local` no tiene `states:StopExecution` ni `states:ListExecutions` (AccessDenied), así que no detuve nada. Estado de 0142 al cierre: sin cambios, `RUNNING` (`sinca-aedmd-meteo-mlp-b1-20261206-0142-zona` InProgress). No detuve su training job: detener solo el job dejaría que el lote lance las 4 campañas en cola. Falta que el operador detenga la madre `lote-20261206-0142` y sus hijas (IAM `states:StopExecution` a `sinca-local`, o consola). Imagen de 0141 verificada: `image_tag` = `e09b5522bca7` (igual al push). Lote 0141: `creado` 01:50:57 (hora local, en `lote.json`; la nota previa decía 01:41:45). **Resuelto (orden del operador):** 0141 y 0142 detenidos por el operador (`ABORTED`, 0 jobs InProgress). Descartadas (D24, `descartes.json`, sin borrar) las 8 campañas abortadas: `aedmd-meteo-mlp-b1-…-0141`, `-0142`, `aedmd-meteo-conv-b1-…-0143`, `aedmd-cal-mlp-b1-…-0144`, `-0145`, `aedmd-cal-conv-b1-…-0146`, `aedmd-meteo-mlp-b0-…-0147`, `aedmd-meteo-conv-b0-…-0149`; motivo: lote duplicado. Relanzado **lote-20261206-0207** (02:17 local), imagen `e09b5522bca7`, concurrencia 2, 6 campañas: `aedmd-meteo-mlp-b1-20261206-0207` (RUNNING), `aedmd-meteo-conv-b1-20261206-0209` (RUNNING), `aedmd-cal-mlp-b1-20261206-0210`, `aedmd-cal-conv-b1-20261206-0212`, `aedmd-meteo-mlp-b0-20261206-0213`, `aedmd-meteo-conv-b0-20261206-0215` (en_espera). Verificado a los 90 s. Término estimado ≈ 17:59 (UTC-3) = 02:17 + 31,4 h / 2 (cota superior). Parada caso 5: sin pase.

## Tramo 9 - Resultados de AWS (el operador abre la sesión cuando el lote terminó)

Fin del tramo: **pase** al Tramo 10. Parte leyendo el traspaso del Tramo 8. Si el lote aún corre, no esperar: anotar el estado y consultar. Si una campaña falló (`FAILED`, `FALLIDA`, `PARCIAL`), su job pasó de la cota de 7.3 sin terminar o una corrida quedó `Stopped` por tiempo: no relanzar, no subir `max_runtime_s`; anotar y consultar (caso 2).

- [x] 9.1 Verificar el lote (`lote-status` y `status` de cada campaña): lote y campañas `COMPLETA`; leer `tiempo_s` y `facturable_s` de cada una, confirmar que caben en `max_runtime_s` y anotarlos en el traspaso:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  docker compose run --rm dev python scripts/campaign.py status <campaña>
  ```
- [x] 9.2 Importar las 6 campañas (`docker compose up -d mlflow` antes si hace falta). Verificar por campaña: 7 runs por experimento, `icap_zona` con clasificación, `configs.json` con 12 entradas y `control_test`, `zona/params.json` con `ae`, `retardos_meteo`, `dim_estado` y `seleccion`, `reconstruccion.parquet` y `entrenamiento.json`, y sin `modos.parquet`:
  ```powershell
  docker compose run --rm dev python scripts/import_run.py <campaña>
  ```
- [x] 9.3 Comparar (design 16, D23, D32), en 3 corridas: (a) las 10 campañas por horas comunes (`persistencia-20261127-2352`, `lightgbm-b-20261128-1128`, `dmda-meteo-sin-pesos-20261205-1958`, `dmda-meteo-cal-sin-pesos-20261205-1959` y las 6 nuevas, `--nombre ae-dmd`); (b) las 4 de meteo (`--nombre ae-dmd-forma`); (c) cada AE frente a su homólogo (`--nombre ae-dmd-meteo-mlp-b1`, etc.; `aedmd-meteo-*` contra `dmda-meteo-sin-pesos`, `aedmd-cal-*` contra `dmda-meteo-cal-sin-pesos`):
  ```powershell
  docker compose run --rm dev python scripts/compare.py <campañas> --nombre <nombre>
  ```
- [x] 9.4 Resumir en el traspaso las horas comunes que quedan y, por campaña, la elegida (`d`, ridge), `rmse_rec`, `lambda_max` y el `rmse_pond` de test; la curva de pérdida del ajuste de test (épocas 1, 10 y 20).

> Traspaso: Tramo 9 cerrado. Lote `lote-20261206-0207` SUCCEEDED, 6 campañas COMPLETA; `tiempo_s` = meteo-mlp-b1 15773, meteo-conv-b1 26271, cal-mlp-b1 17671, cal-conv-b1 29509, meteo-mlp-b0 4762, meteo-conv-b0 9292 (todas < 36000). Import: 6 OK, 7 runs c/u y `reconstruccion`, `entrenamiento`, `configs` (12, `control_test`), `params` (`ae`, `retardos_meteo`, `dim_estado`, `seleccion`) sin `modos`; 3 imports dieron timeout de lectura S3 y pasaron al reintentar. Comparación (horas comunes: `ae-dmd` 126252, `ae-dmd-forma` 134070; `rmse_pond` valid/test/ref): dmda-meteo 18,41/24,72/24,20; dmda-cal 18,30/24,68/24,14; AE meteo-mlp-b1 18,95/27,73/26,34; meteo-conv-b1 19,35/27,68/23,60; cal-mlp-b1 19,35/27,22/24,97; cal-conv-b1 20,07/28,12/23,64; meteo-mlp-b0 19,62/26,19/25,81; meteo-conv-b0 19,04/26,41/26,28. Elegida (d, ridge), `rmse_rec`, λ máx (todas < 1): meteo-mlp-b1 16/1e-3, 0,61, 0,998; meteo-conv-b1 16/1e-2, 0,67, 0,998; cal-mlp-b1 64/1e-3, 0,59, 0,998; cal-conv-b1 128/1e-2, 0,67, 0,999; meteo-mlp-b0 64/1e-3, 0,46, 0,999; meteo-conv-b0 128/1e-3, 0,44, 1,000 (aprox.). Curva `rec` (semilla 0) épocas 1/10/20: 0,80/0,36/0,29 (meteo-mlp-b1), 0,79/0,33/0,28 (meteo-conv-b1), 0,81/0,34/0,26 (cal-mlp-b1), 0,81/0,33/0,25 (cal-conv-b1), 0,71/0,23/0,18 (meteo-mlp-b0), 0,79/0,22/0,17 (meteo-conv-b0). Lectura: el AE queda algo peor que dmda en valid (18,95–20,07 frente a 18,41) y peor en test y ref. `make test`: 809 passed, 38 deselected. Sigue el Tramo 10 (registro y cierre, parada de cierre). Sin desvíos.

## Tramo 10 - Registro y cierre

Fin del tramo: **parada de cierre** (caso 6: el último tramo no pasa; `/opsx-archive`, tag y push solo con la orden del operador).

- [x] 10.1 Escribir la entrada de `EXPERIMENT-LOG.md` (plantilla): tabla por horas comunes en `rmse_pond` (valid, test, ref) y clasificación del `ICAP_zona` (matriz, `accuracy`, `recall`, `precision`, `f1`; valid y test); horas comunes que quedan; por campaña la elegida, `rmse_rec`, `lambda_max` (¿alguna `|λ|` > 1?) y la curva de pérdida; la forma secuencial frente a la conjunta por encoder (3b), MLP frente a Conv1D y cada AE frente a su DMDc homólogo (3c); tabla completa de las 12 configs de cada campaña (`d`, ridge, `puntaje`, F1, `rmse_rec`, `en_tolerancia`) y `control_test`; tiempos reales y la cota de 7.3. Anotar que el `puntaje` se midió en 12 de las 36 `valid`, que el espacio latente no se compara con los modos del DMDc y que el MLflow del baseline no trae la clasificación (fuente: `metricas.parquet`). `HALLAZGO:` solo con cifras que afecten features, partición, modelado o decisiones, sin recomendaciones.
- [x] 10.2 Tests `real` nuevos (design 17) en `tests/dashboard/test_ae_dmd_real.py` y correr `make test-real` (D45: el change toca el job): las 6 campañas cargan en Modelos y no figuran en DMD; `control_test` de la elegida igual a `metricas.parquet`; `reconstruccion.parquet` cubre el test; `configs.json` con 12 entradas; las campañas de 011 y `dmd-ampliado` siguen cargando en DMD.
- [x] 10.3 Verificar el criterio de cierre y anotarlo en el traspaso: (1) IAM aplicado, push con `sinca-local`, lote de 6 `COMPLETA`, tiempos dentro de `max_runtime_s`; (2) `configs.json` con 12 entradas y `control_test`, elegida por la regla, `ae`, `reconstruccion.parquet`, `entrenamiento.json` e `icap_zona` con clasificación; (3) las 6 en Modelos y fuera de DMD, 011 y `dmd-ampliado` iguales; (4) tabla comparativa con conclusión; (5) `make test` y `make test-real` en verde. Correr `make test`.

> Traspaso: Tramo 10 cerrado (parada de cierre, sin pase). 10.2: `tests/dashboard/test_ae_dmd_real.py` (6 campañas en Modelos y fuera de DMD, `control_test` = `metricas.parquet`, `reconstruccion.parquet` cubre el test, 12 configs, 011 y `dmd-ampliado` siguen en DMD); `docker compose run --rm dev pytest -q -m real`: 58 passed. 10.3: criterio verificado: (1) IAM aplicado y push con `sinca-local`, lote `lote-20261206-0207` con las 6 `COMPLETA` y tiempos < 36000 s; (2) `configs.json` de 12 con `control_test`, elegida por la regla, `ae`, `reconstruccion.parquet`, `entrenamiento.json` e `icap_zona` con clasificación; (3) las 6 en Modelos y fuera de DMD, 011 y `dmd-ampliado` iguales; (4) tabla comparativa con conclusión en `EXPERIMENT-LOG.md`; (5) `make test` 809 passed y `make test-real` 58 passed. Pendiente con orden del operador: `/opsx-archive` y tag `ae-dmd`; push a main con 2 commits.

## Notas de implementación

- Tramo 10 `HALLAZGO:` `reconstruccion.parquet` se guarda sin `timestamp` (el `Store.write_parquet` usa `index=False`); lleva 6 columnas y una fila por hora de la grilla de `test`, alineadas por posición. `dashboard-ae-dmd` deberá alinearlas por posición con la ventana de `test` o el arquitecto decide cómo guardar la fecha.

- Tramo 8: imagen sinca-train:e09b5522bca7 (sin push de git); digest ECR sha256:568dee641fa9d5b2d38e2cd18d154ca3cdaecb53c91e4678ab2cf7d31fbafd85. Lote lote-20261206-0141 lanzado 01:41:45 (hora local), concurrencia 2, 6 campañas (ids edmd-meteo-mlp-b1-20261206-0141, edmd-meteo-conv-b1-20261206-0143, edmd-cal-mlp-b1-20261206-0144, edmd-cal-conv-b1-20261206-0146, edmd-meteo-mlp-b0-20261206-0147, edmd-meteo-conv-b0-20261206-0149). Estimado de término: ~17:25 local (suma de cotas 20 ép. 31,4 h / 2 = 15,7 h; cota superior). Falta 8.4 (una consulta de lote-status, ~2 min después): pendiente, el operador lo pidió detenerse al lanzar.
- **Tramo 7 — PARADA (caso 2, sin pase): 7.2 dispara (b).** Smoke en `sinca-train:smoke` (`data/tmp/smoke_ae.py`, desechable, `m`=24, `d`=128, ridge 1e-3, 1 semilla, 20 épocas, `pasos_entrenamiento`=6, `h`=144, entradas `meteo`). Todos los casos corren bajo los 15 min.
- Tiempos (entrenamiento / predicción valid / repaso, s; 2023-01 · 2025-07):
  - mlp β0: ent 16,1 · 10,4; valid 0,14 · 0,10; repaso 2,4 · 2,2. Caso total 64 s.
  - mlp β1: ent 44,4 · 38,6; valid 0,13 · 0,08; repaso 2,1 · 1,9. Caso total 118 s.
  - conv β0: ent 18,6 · 16,2; valid 0,15 · 0,15; repaso 2,2 · 2,4. Caso total 73 s.
  - conv β1: ent 61,6 · 50,8; valid 0,14 · 0,14; repaso 2,2 · 2,1. Caso total 147 s.
- Curva de pérdida total (rec, o rec+pred en β1), época 1 / 5 / 10 / 15 / 20 y cambio medio 18–20 vs 15–17:
  - conv β0 2023-01: 0,650 / 0,242 / 0,175 / 0,149 / 0,135; −5,77 %.
  - conv β0 2025-07: 0,731 / 0,274 / 0,201 / 0,167 / 0,150; −6,77 %.
  - conv β1 2023-01: 1,452 / 0,722 / 0,495 / 0,382 / 0,326; −9,52 %.
  - conv β1 2025-07: 1,632 / 0,839 / 0,536 / 0,419 / 0,357; −9,27 %.
  - mlp β0 2023-01 (rec): 0,626 / 0,247 / 0,177 / 0,159 / 0,143; −6,16 %.
  - mlp β0 2025-07 (rec): 0,708 / 0,279 / 0,207 / 0,176 / 0,158; −5,85 %.
  - mlp β1 2023-01 (rec+pred): 1,355 / 0,693 / 0,495 / 0,387 / 0,347; −7,7 %.
  - mlp β1 2025-07: no calculado a mano (la regla ya se disparó); la curva sigue bajando.
- Todas las curvas siguen cayendo más de 1 % entre 15–17 y 18–20: no hay convergencia. Las épocas no se cambian sin decisión del operador.
- Anomalía: `rmse_rec` = NaN en 2023-01 (mlp y conv β0/β1); en 2025-07 sale ~0,86–1,32. Revisar antes de la cota (la reconstrucción usa `test` si existe, si no `valid`).
- Cota (7.3) no calculada: parada previa. Pendiente de decisión del operador: más épocas, menos ventanas, u otra cosa.
- Decisión del operador: 20 épocas; `max_runtime_s` = 36000 (10 h) en los 6 JSON (no cota × 3); cota > 6 h aceptada.
- Decisión del operador: en `ventanas_busqueda`, 2023-01 se reemplaza por 2023-02 (2023-01 tiene 0 estados en valid; 2023-02 tiene 507 filas). `rmse_rec` NaN en 2023-01 es correcto (sin filas válidas), no bug.
- Antes del push, comparación de referencia (valid 2025-07, `_campana`, `rmse_pond`): `dmda-meteo-sin-pesos` = 55,11. Smoke 20 épocas (1 semilla, 2025-07): MLP β0 53,19; MLP β1 67,28; Conv β0 56,17; Conv β1 68,38. Smoke sin reemplazo de la búsqueda; comparar con cuidado (1 semilla, sin horas comunes).

