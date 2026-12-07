Tag al cerrar: `ae-dmd-gec`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test` y `docker compose run --rm dev pytest -q -m real` como `make test-real`. Detalle en `design.md` (numeración de las decisiones), D49 y D50 en `decisions.md`. `ae-dmd` sin `busqueda`, 009, 011, `dmd-ampliado` y LightGBM no cambian de resultado: cualquier cambio a código compartido (`aedmd`, `zona`, `config`) lleva test de regresión. Durante un tramo, correr solo los tests de lo que se tocó y `make test` completo al final del tramo (D45). Los tests nuevos que leen `data/` son `real` (design 15). **No hay tareas `[OPERADOR]`** (sin infraestructura nueva); el build, el push, el lote, el seguimiento y el import son del implementador (D4).

**Pase automático.** Cada tramo termina con `make test` en verde y su `> Traspaso:`, y se pasa al siguiente con `siguiente_tramo` si se cumplen las condiciones de AGENTS. Cada tramo dice abajo cómo termina: **pase** o **parada**. Paradas previstas: Tramo 5 (solo si el chequeo da > 2 % o una cota pasa de 10 h), Tramo 6 (lote lanzado, caso 5; o lote `RUNNING`, caso 2), Tramo 7 (lo abre el operador con el lote terminado) y Tramo 8 (cierre). Cualquier otra duda es el caso 2 (anotar en `## Notas de implementación` y consultar).

## Tramo 1 - Params y entrenamiento con parada

Fin del tramo: **pase** al Tramo 2.

- [x] 1.1 `config.py` (design 1): `beta` número en [0, 1]; `busqueda` (ausente o `"gec"`) con `epocas_min`, `epocas_max`, `mejora_min`, `paciencia_lr`, `paciencia_parada`, `lr`, `tolerancia` y sus defectos; con `"gec"`, rechazar `epocas`, `paso_ventanas` y `entradas` ≠ `["meteo"]`. Error con `params.<campo>` antes de leer datos. Tests: β 0,5 válido y 1,5 inválido; config GEC con defectos; `epocas` con GEC; sin `busqueda` los defectos de `ae-dmd`; importar `config` no importa `torch`.
- [x] 1.2 `aedmd.py` (design 6): `fit_ae` suma `lr_baja_en` (defecto `None`; con valor, el lr se divide por 2 una vez desde la época `lr_baja_en + 1`) y el `lr` pasa a parámetro (1e-3 por defecto). Sin cambiar el resultado con los defectos. Tests: regresión (misma semilla, pesos e historial iguales a los de antes, 1e-6); la bajada única en la época esperada.
- [x] 1.3 `aedmd.py` (design 3): `fit_ae_es(pares, ventana, config, ridges, beta, seed, pasos, parada)` con las reglas de la parada (época 1 mejora; borde 0,5 %; lr a 3; para a 5; mín. 15 y máx. 60; el contador no se reinicia con la bajada; pesos de la mejor época en CPU), `A` por ridge al final de cada época con una sola SVD, valor vigilado = el menor de los 3, ridge 1e-4 en la pérdida con β > 0. Devuelve red restaurada, `mejor_epoca`, `epocas`, `baja_lr`, curvas (`rec`, `pred`, `lr`, `rmse_pond` por ridge) y `A` por ridge de la mejor época. Sin filas evaluables en valid: `ValueError` (el llamador usa el modo fijo).
- [x] 1.4 Tests de 1.3 con series de valid armadas a mano (se inyecta la evaluación): borde 0,5 % (19,90 sí, 19,91 no); baja el lr a 3 y para a 5; mínimo 15 (mejor época 1); máximo 60; el menor de los 3 ridges; pesos restaurados = los de la mejor época; determinismo por semilla; β = 0 y β = 0,5 sobre datos sintéticos chicos.
- [x] 1.5 Correr `make test`.

> Traspaso: Tramo 1 hecho: `config` valida `beta` en [0, 1] y `busqueda: "gec"` con sus defectos y rechazos; `fit_ae` suma `lr` y `lr_baja_en` (resultado igual con los defectos, regresión 1e-6); `fit_ae_es` con la parada (borde 0,5 %, lr a 3, para a 5, mín. 15/máx. 60, menor de los 3 ridges, pesos de la mejor época) y sus tests. `make test` en verde (830). Sigue Tramo 2: espacio GEC, `ventanas_gec`, `search_ae_gec` y selección al 5 %. Sin desvíos.

## Tramo 2 - Búsqueda GEC y selección

Fin del tramo: **pase** al Tramo 3.

- [x] 2.1 `aedmd.py` (design 2): `D_GEC`, `RIDGES_GEC`, `CONFIGS_GEC` (9, orden d, ridge) y `ventanas_gec()` (las 18 de mes 04–09 de `partition.windows()`), constantes que los tests reemplazan. Tests: 9 sin duplicadas y en orden; 18 ventanas de `2023-04` a `2025-09`.
- [x] 2.2 `aedmd.py` (design 4): `search_ae_gec(ventanas, configs, params)`: por ventana, d y semilla un `fit_ae_es`; pesos de la mejor época y `A` por ridge en RAM; por config y ventana, valid = media de semillas (cada una con su mejor época); filas comunes de las 9, `puntaje`, F1/tp/fp/fn/días, `rmse_rec`, `lambda_max`, `mejor_epoca_mediana`; `choose_elegida` con 0,05 y `selection_summary` (con `tolerancia` y ventanas). Devuelve también los pesos y las curvas.
- [x] 2.3 Tests con espacio y ventanas reducidos: gana el F1 dentro del 5 % (borde 1,05 incluido); fuera del 5 %; empate; sin F1; todas las configs puntúan los mismos días; ensamble = media de las semillas con su mejor época; los 3 ridges de un d comparten pesos y mejor época; campos de `configs.json` presentes.
- [x] 2.4 Correr `make test`.

> Traspaso: Tramo 2 hecho: `D_GEC`/`RIDGES_GEC`/`CONFIGS_GEC` (9) y `ventanas_gec()` (18, 2023-04 a 2025-09); `search_ae_gec` con una red por (ventana, d, semilla), A por ridge, ensamble de semillas, filas comunes de las 9, `puntaje`/F1/`rmse_rec`/`lambda_max`/`mejor_epoca_mediana` y seleccion al 5 % con la `tolerancia` del param; devuelve pesos y curvas. Tests con espacio y ventanas reducidos. `make test` en verde (840). Sigue Tramo 3: reajuste, test, control y salidas.

## Tramo 3 - Reajuste, test y salidas

Fin del tramo: **pase** al Tramo 4.

- [x] 3.1 `aedmd.py` (design 5 y 6): `repass_ae_gec`: las 18 GEC reutilizan los pesos de la búsqueda; las otras valid con filas corren `fit_ae_es` (3 semillas, vigila el menor de los 3 ridges); predicciones de `train` y `valid` con los pesos de la mejor época y la `A` del ridge elegido; las 105 mejores épocas, `E` (mediana, .5 hacia arriba) y `E_lr` (mediana de la primera bajada entre las corridas donde hubo); luego 2023-01 y `test` en modo fijo (`fit_ae` con `E` y `lr_baja_en = E_lr` si `E_lr < E`; ensamble de 3 semillas; reconstrucción y curvas de test). Tests: no reentrena las GEC; 35 × 3 = 105; mediana y redondeo; ventana sin valid en modo fijo y fuera de las épocas; lr de 1e-3 / 5e-4 en la época esperada; sin bajada si `E_lr ≥ E`.
- [x] 3.2 `aedmd.py` (design 7): `control_test` de GEC: misma d repite la red y cambia solo `A`; otra d entrena 3 semillas con la mediana de sus 54 mejores épocas GEC y su `E_lr`. Tests de los dos casos.
- [x] 3.3 `aedmd.model` y `zona.py` (design 8): con `busqueda = "gec"` usa 2.2, 3.1 y 3.2; escribe `curvas.json`; `params.json` `ae` con `busqueda`, `tolerancia`, `epocas_test`, `epoca_baja_lr` y `mejores_epocas`; sin `epocas` ni `paso_ventanas`. Sin `busqueda` el resultado de `ae-dmd` no cambia (test de regresión del test de integración existente). Test de integración sintético (espacio y ventanas reducidos): 6 carpetas, `zona/` con `params.json`, `configs.json` con `control_test`, `reconstruccion.parquet`, `entrenamiento.json` y `curvas.json`, sin `modos.parquet`.
- [x] 3.4 Tests de que `import_run` acepta la salida sintética de 3.3 (con `curvas.json`) y de que `listar` incluye la campaña y `listar_dmd` la deja fuera.
- [x] 3.5 Correr `make test`.

> Traspaso: Tramo 3 hecho: `repass_ae_gec` (GEC reutiliza pesos, otras valid con `fit_ae_es`, 105 mejores épocas, `E`/`E_lr`, 2023-01 y test en modo fijo), `control_test_gec` (misma d solo cambia A; otra d con su mediana y `E_lr`), `model` despacha a `_model_gec` y `zona/curvas.json` con busqueda/reajuste/test y `params.ae` de GEC. Tests unitarios e integración sintética (8 ventanas) e import/listar. `make test` en verde (849). Sigue Tramo 4: registro GEC y campañas. Sin desvíos.

## Tramo 4 - Registro GEC y campañas

Fin del tramo: **pase** al Tramo 5.

- [x] 4.1 `src/sinca/train/gec.py` y `scripts/split_gec.py` (design 9): horas comunes (`compare.common_keys`), partición por `timestamp` de la fila `t` en hora local con `GEC_START`/`GEC_END`, `rmse_pond` y `rmse` por tramo y zona, F1 del `ICAP_zona` con tp/fp/fn/tn/días; salida `data/comparacion/<nombre>-gec.md` y `.parquet`. Tests sintéticos: corte 15–16 de septiembre; horas comunes; F1 nulo con denominador cero; `metricas.parquet` intacto; `valid` con ventanas juntas.
- [x] 4.2 Crear los 4 JSON de `campaigns/` (design 11, en este orden): `aedmdg-conv-b05`, `aedmdg-mlp-b05`, `aedmdg-conv-b0`, `aedmdg-mlp-b0` (`ae_dmd`, `zona`, `entradas` `["meteo"]`, `busqueda` `"gec"`, `h` 144, `m` 24, `ml.m5.2xlarge` on-demand, `max_runtime_s` 36000 provisorio). Test que los valida con `campaign.py` (nombres y largo de D18, params de 1.1).
- [x] 4.3 Correr `make test`.

> Traspaso: Tramo 4 hecho: `gec.py` (zona por hora local, horas comunes, `rmse_pond`/`rmse` media de las 6 series con valid junto, F1 del `ICAP_zona` por día y nulo sin denominador) y `split_gec.py` (1+ campañas, md/parquet, `metricas.parquet` intacto) con 7 tests; los 4 JSON `aedmdg-*` con `busqueda: "gec"` y su test de validación. `make test` en verde (861). Sigue Tramo 5: imagen smoke, 4 casos de tiempos, chequeo de la red compartida (2 %) y cota / `max_runtime_s`. Sin desvíos.

## Tramo 5 - Prueba corta, chequeo y cota (imagen en local, sin AWS)

Fin del tramo: **pase** al Tramo 6 si 5.2 y 5.3 no encuentran nada fuera de lo previsto. **Parada (caso 2, sin pase)** si: (a) el chequeo de 5.2 da una diferencia > 2 % en algún ridge; o (b) la cota medida de alguna campaña pasa de 10 h. En cualquiera, el implementador deja la tabla en `## Notas de implementación` y espera la decisión del operador; no cambia nada por su cuenta. Sin código nuevo en `src/`: los scripts son desechables y no se commitean (viven en `data/tmp`).

- [x] 5.1 Construir la imagen local y correr los 4 casos de tiempos (design 10a): {MLP, Conv1D} × β {0, 0,5}, d = 256, 1 semilla, parada completa, `m` = 24, ventanas 2023-04 y 2025-07, `data/` montado y `--cpus 8`. Por caso anotar: segundos por entrenamiento (con la evaluación por ridge), épocas corridas, mejor época, `baja_lr`, predicción del repaso:
  ```powershell
  docker build -f docker/train.Dockerfile --build-arg GIT_SHA=smoke -t sinca-train:smoke .
  docker run --rm --cpus 8 -v "${PWD}/data:/app/data" --entrypoint python sinca-train:smoke data/tmp/smoke_gec.py
  ```
- [x] 5.2 Chequeo de la red compartida (design 10b): β = 0,5, d = 128, MLP y Conv1D, las mismas 2 ventanas, 1 semilla; red compartida frente a una red por ridge (1e-3, 1e-4, 1e-5). Tabla con el `rmse_pond` de valid de cada ridge, la diferencia relativa `|compartida − propia| / propia`, y las épocas de cada una. Si alguna pasa de 2 %: **parada (a)**.
- [x] 5.3 Cota y `max_runtime_s` (design 10c): por campaña, (162 + 54 + 3 + 3)·`t_ent` + 111·`t_pred_repaso` con los tiempos y épocas medidas del caso de su encoder y β (d = 256), y el peor caso con 60 épocas. Anotar ambas y la suma de las medidas (estimación del lote con concurrencia 2). Si alguna medida pasa de 10 h: **parada (b)**. Si no: `max_runtime_s` = cota medida × 3, a múltiplo de 600, mínimo 3600, en los 4 JSON; commitear.
- [x] 5.4 Anotar en el traspaso la tabla de tiempos, el chequeo, la cota por campaña y el `max_runtime_s`. Correr `make test`.

> Traspaso: Tramo 5 hecho: imagen smoke y 4 casos de tiempos (15–21 ép.; 19,7–72,6 s por ajuste; repaso 2,1–2,5 s); chequeo de la red compartida con 5 ridges > 2 % (máx. 25,2 %), aceptado por el operador (la compartida sale igual o mejor en 4 de 5); cota medida 1,37–4,17 h y `max_runtime_s` 15 000 / 26 400 / 39 600 / 45 600. `make test` en verde (861). Sigue Tramo 6: build, push, revisión de lotes y lanzamiento. Desvío: el test de las 4 campañas fijaba 36000; ahora valida el valor medido.

## Tramo 6 - Build, push y lanzamiento del lote (implementador, con las llaves de `sinca-local`)

Fin del tramo: **parada por lote lanzado (caso 5, sin pase)**: verifica que partió, informa la hora estimada de término y se detiene, sin seguimiento. Si 6.3 encuentra un lote `RUNNING`: **parada (caso 2)**, no lanza. Todo desde el contenedor `dev` y el host sin `desareca_dev`. El lote es el de este `tasks.md`: las 4 campañas de 4.2 en ese orden, `ml.m5.2xlarge` on-demand, concurrencia 2 y el `max_runtime_s` de 5.3; otro valor lo decide el operador (D4). Un `AccessDenied` en el push o un tag que ya existe (`ImageTagAlreadyExistsException`, el repo es `IMMUTABLE`) se anota y se consulta (no se cambia IAM, perfil ni tag, ni se borra la imagen). Si el lote falla al iniciar, no relanzar ni detener: anotar y consultar.

- [x] 6.1 Con el árbol limpio (commitear lo pendiente), construir la imagen y anotar el tag impreso:
  ```powershell
  python scripts/campaign.py build
  ```
- [x] 6.2 Empujar la imagen (`<sha>` = el de 6.1; la contraseña no se imprime) y anotar el digest:
  ```powershell
  pwsh -File scripts/push_image.ps1 <sha>
  ```
- [x] 6.3 **Antes de lanzar:** verificar que no haya ningún lote `sinca-lote` `RUNNING` (`sinca-local` no tiene `ListExecutions`): listar los `lotes/*/lote.json` de `s3://sinca-data` y, de los que no tienen `lotes/<lote>/resumen.json`, correr `lote-status <lote>`. Si alguno está `RUNNING`, o no se puede descartar, **parada (caso 2)** con el id y la consulta al operador. Anotar los lotes revisados.
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  ```
- [x] 6.4 Lanzar el lote con las 4 campañas (el comando vuelve sin esperar; anotar el id del lote y la hora de lanzamiento). Si la cuota de `ml.m5.2xlarge` no alcanza para 2, el Retry de D44 espera, y eso no es falla:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/aedmdg-conv-b05.json campaigns/aedmdg-mlp-b05.json campaigns/aedmdg-conv-b0.json campaigns/aedmdg-mlp-b0.json --image-tag <sha> --concurrencia 2
  ```
- [x] 6.5 Unos 2 min después de lanzar, **una sola** consulta (no repetir ni esperar):
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  ```
  Verificar: madre `RUNNING`, 2 campañas iniciadas con sus jobs creados y las otras 2 `en_espera`. Informar el id del lote, los ids de las 4 campañas y la **hora estimada de término** = lanzamiento + (suma de las cotas medidas de 5.3) / 2. Dejar el traspaso y terminar el tramo.

> Traspaso: Tramo 6 hecho: imagen `sinca-train:c27f0ecb9d1d` empujada a ECR (digest `sha256:1914…3260`); los 8 lotes de S3 revisados sin ninguno `RUNNING` (1 `FAILED`, 2 `ABORTED`, el resto con `resumen.json`); lote `lote-20261207-0237` lanzado a las 02:37:44 con concurrencia 2 (`conv-b05-…-0237`, `mlp-b05-…-0239`, `conv-b0-…-0240`, `mlp-b0-…-0242`) y una sola consulta a las 02:45: `RUNNING`, `conv-b05` y `mlp-b05` `InProgress`, `conv-b0` y `mlp-b0` `en_espera`. Término estimado ≈ 08:25 (lanzamiento + 11,6 h / 2). Parada por lote lanzado (caso 5): sin seguimiento; el Tramo 7 lo abre el operador cuando el lote termine.

## Tramo 7 - Resultados de AWS (el operador abre la sesión cuando el lote terminó)

Fin del tramo: **pase** al Tramo 8. Parte leyendo el traspaso del Tramo 6. Si el lote aún corre, no esperar: anotar el estado y consultar. Si una campaña falló (`FAILED`, `FALLIDA`, `PARCIAL`), pasó de su cota sin terminar o una corrida quedó `Stopped` por tiempo: no relanzar ni subir `max_runtime_s`; anotar y consultar (caso 2).

- [x] 7.1 Verificar el lote (`lote-status` y `status` de cada campaña): lote y campañas `COMPLETA`; anotar `tiempo_s` y `facturable_s` de cada una y confirmar que caben en `max_runtime_s`.
- [x] 7.2 Importar las 4 campañas (`docker compose up -d mlflow` antes si hace falta). Verificar por campaña: 7 runs por experimento, `icap_zona` con clasificación, `configs.json` con 9 entradas y `control_test`, `zona/params.json` con `ae` (con `busqueda`, `epocas_test`, `epoca_baja_lr`, `mejores_epocas` con `n` = 105), `curvas.json`, `reconstruccion.parquet` y `entrenamiento.json`, sin `modos.parquet`:
  ```powershell
  docker compose run --rm dev python scripts/import_run.py <campaña>
  ```
- [x] 7.3 Comparar (design 13, D23, D32) en dos corridas: (a) las 4 nuevas + `persistencia-20261127-2352`, `lightgbm-b-20261128-1128`, `dmda-meteo-sin-pesos-20261205-1958`, `aedmd-meteo-mlp-b0-20261206-0213`, `aedmd-meteo-mlp-b1-20261206-0207`, `aedmd-meteo-conv-b0-20261206-0215` y `aedmd-meteo-conv-b1-20261206-0209` (`--nombre ae-dmd-gec`); (b) solo las 4 nuevas (`--nombre ae-dmd-gec-solas`):
  ```powershell
  docker compose run --rm dev python scripts/compare.py <campañas> --nombre <nombre>
  ```
- [x] 7.4 Partir en GEC y fuera de GEC (design 9) con las mismas dos listas:
  ```powershell
  docker compose run --rm dev python scripts/split_gec.py <campañas> --nombre <nombre>
  ```
- [x] 7.5 Resumir en el traspaso: las horas comunes que quedan; por campaña la elegida (d, ridge), `rmse_rec`, `lambda_max`, `E`, `E_lr`, mínimo, mediana y máximo de las mejores épocas, y el `rmse_pond` de test; y los tiempos reales frente a la cota. Correr `make test`.

> Traspaso: Tramo 7 hecho: `lote-20261207-0237` `COMPLETA` y las 4 `COMPLETA` (tiempo = facturable): conv-b05 13 459 s / 45 600, mlp-b05 8 795 / 39 600, conv-b0 7 259 / 26 400, mlp-b0 3 649 / 15 000 (3,74 / 2,44 / 2,02 / 1,01 h). Importadas las 4: 7 runs, `icap_zona` con clasificación, `configs.json` de 9 con `control_test`, `ae` con `busqueda`, `E`/`E_lr` y 105 mejores épocas, `curvas.json` (162 búsqueda, 111 reajuste, 2 test), `reconstruccion.parquet` (7 800 filas), sin `modos.parquet`.
> Elegida (d/ridge), `rmse_rec`, `lambda_max`, `E`, `E_lr`, épocas mín/mediana/máx y `rmse_pond` de test (todas; 126 396 horas comunes): conv-b05 128/1e-4, 0,865, 0,9993, 7, 6, 1/7/25, 26,87; mlp-b05 256/1e-4, 0,833, 0,9992, 9, 6, 1/9/24, 26,43; conv-b0 128/1e-4, 0,758, 0,9996, 8, 6, 1/8/22, 26,24; mlp-b0 64/1e-3, 0,784, 0,9977, 5, 5, 1/5/22, 27,65. Todas elegidas dentro del 5 %. Comparaciones y cortes GEC en `data/comparacion/ae-dmd-gec{,-gec,-solas,-solas-gec}.{md,parquet}`. `make test` en verde (861). Sigue Tramo 8: `EXPERIMENT-LOG`, tests `real` y cierre.

## Tramo 8 - Registro y cierre

Fin del tramo: **parada de cierre** (caso 6: el último tramo no pasa; `/opsx-archive`, tag y push solo con la orden del operador).

- [x] 8.1 Escribir la entrada de `EXPERIMENT-LOG.md` (plantilla): hipótesis y qué se probó; tabla por horas comunes de `rmse_pond` en test y ref y de `rmse_pond`, `rmse` y F1 en GEC y fuera de GEC (valid, test, ref) para las 4 nuevas y las referencias; clasificación del `ICAP_zona` (matriz, `accuracy`, `recall`, `precision`, `f1`; test); la tabla de las 9 configs de cada campaña (`d`, ridge, `puntaje`, F1, `rmse_rec`, `en_tolerancia`, `mejor_epoca_mediana`) y `control_test`; mejores épocas (mín., mediana, máx.), `E` y `E_lr`; el resultado del chequeo de la red compartida; tiempos reales y la cota de 5.3. **Regla de lectura:** la comparación contra las campañas anteriores se concluye con **test** (ref como apoyo); el `rmse_pond` de **valid** solo se compara entre las 4 nuevas, porque la parada vio ese mes (anotarlo en la entrada). Anotar que el `puntaje` es optimista por la misma razón, que el espacio latente no se compara con los modos del DMDc y que el MLflow del baseline no trae la clasificación (fuente: `metricas.parquet`). `HALLAZGO:` solo con cifras que afecten features, partición, modelado o decisiones, sin recomendaciones.
- [x] 8.2 Tests `real` nuevos (design 15) en `tests/dashboard/test_ae_dmd_gec_real.py` y correr `make test-real` (D45: el change toca el job): las 4 cargan en Modelos y no en DMD; `configs.json` con 9; `control_test` de la elegida igual a `metricas.parquet`; `curvas.json` cubre las 18 ventanas GEC y las 35 del reajuste; `reconstruccion.parquet` cubre el test; las campañas de `ae-dmd`, `dmd-ampliado` y 011 siguen cargando como antes.
- [x] 8.3 Verificar el criterio de cierre y anotarlo en el traspaso: (1) lote de 4 `COMPLETA`, tiempos dentro de `max_runtime_s`; (2) `configs.json` de 9 con `control_test`, la elegida por la regla del 5 %, curvas por ventana y semilla, `params.json` con las épocas del test, `reconstruccion.parquet` e `icap_zona` con clasificación; (3) las 4 en Modelos y fuera de DMD, las anteriores iguales; (4) `EXPERIMENT-LOG` con GEC / fuera de GEC y la regla de lectura; (5) `make test` y `make test-real` en verde. Correr `make test`.

> Traspaso: Tramo 8 hecho: entrada de `EXPERIMENT-LOG` del 2026-12-07 (test/ref, GEC/fuera, clasificación, 9 configs, `control_test`, épocas/E/E_lr, red compartida y tiempos); tests `real` en `tests/dashboard/test_ae_dmd_gec_real.py` (18) y `pytest -m real` en verde (76). Criterio verificado: (1) lote y 4 campañas `COMPLETA`, 3 649–13 459 s dentro de `max_runtime_s` 15 000–45 600; (2) `configs.json` de 9 con `control_test` y elegida por el 5 % (las 9 en tolerancia), `curvas.json` 162 búsqueda / 111 reajuste / 2 test, `params.ae` con `E` 5–9, `E_lr` 5–6 y 105 mejores épocas, `reconstruccion.parquet` e `icap_zona` con clasificación; (3) las 4 en Modelos y fuera de DMD, las anteriores iguales; (4) `EXPERIMENT-LOG` con GEC/fuera y regla de lectura; (5) `make test` 861 y `make test-real` 76 en verde. Change completo: parada de cierre; `/opsx-archive`, tag y push solo con la orden del operador.

## Notas de implementación

**Tramo 5, 5.1 (tiempos, d = 256, 1 semilla, `--cpus 8`, ventanas 2023-04 y 2025-07).** Imagen `sinca-train:smoke` reconstruida con el código del tramo 4. Segundos por ajuste (con la evaluación por ridge), épocas y mejor época:

| caso | 2023-04 | 2025-07 | t_pred repaso |
|---|---|---|---|
| mlp β 0 | 19,70 s · 15 ép · mejor 8 · baja_lr 6, 11 | 22,53 s · 15 ép · mejor 2 · baja_lr 5 | 2,09 / 2,25 s |
| mlp β 0,5 | 67,78 s · 19 ép · mejor 14 · baja_lr 5, 17 | 48,58 s · 15 ép · mejor 1 · baja_lr 4 | 2,21 / 2,18 s |
| conv1d β 0 | 42,12 s · 21 ép · mejor 16 · baja_lr 6, 19 | 32,99 s · 17 ép · mejor 12 · baja_lr 5, 15 | 2,34 / 2,43 s |
| conv1d β 0,5 | 72,62 s · 15 ép · mejor 4 · baja_lr 7 | 60,17 s · 15 ép · mejor 2 · baja_lr 5 | 2,43 / 2,45 s |

**5.2 (chequeo de la red compartida, β = 0,5, d = 128, 1 semilla).** `rmse_pond` de valid en la mejor época; compartida frente a una red propia por ridge:

| encoder | ventana | ridge | compartida | propia | dif. rel. | épocas | mejor ép. (comp/propia) |
|---|---|---|---|---|---|---|---|
| mlp | 2023-04 | 1e-3 | 10,437 | 10,584 | 1,38 % | 15/15 | 1/2 |
| mlp | 2023-04 | 1e-4 | 10,291 | 10,291 | 0,00 % | 15/15 | 1/1 |
| mlp | 2023-04 | 1e-5 | 10,313 | 10,263 | 0,49 % | 15/15 | 1/1 |
| mlp | 2025-07 | 1e-3 | 35,872 | 38,269 | **6,27 %** | 15/15 | 3/3 |
| mlp | 2025-07 | 1e-4 | 34,150 | 34,150 | 0,00 % | 15/15 | 3/3 |
| mlp | 2025-07 | 1e-5 | 34,345 | 45,074 | **23,80 %** | 15/15 | 3/3 |
| conv1d | 2023-04 | 1e-3 | 10,866 | 10,721 | 1,35 % | 15/15 | 4/1 |
| conv1d | 2023-04 | 1e-4 | 10,651 | 10,651 | 0,00 % | 15/15 | 4/4 |
| conv1d | 2023-04 | 1e-5 | 10,712 | 10,376 | **3,24 %** | 15/15 | 4/4 |
| conv1d | 2025-07 | 1e-3 | 38,498 | 51,458 | **25,19 %** | 15/15 | 1/3 |
| conv1d | 2025-07 | 1e-4 | 36,938 | 36,938 | 0,00 % | 15/15 | 1/1 |
| conv1d | 2025-07 | 1e-5 | 36,966 | 39,997 | **7,58 %** | 15/15 | 1/1 |

En 2025-07 las diferencias pasan de 2 % en 1e-3 y 1e-5 de los dos encoders; en 2023-04 solo conv1d 1e-5 (3,24 %). El ridge 1e-4 que usa la pérdida coincide siempre con su red propia (0,00 %). **Es la parada (a) del tramo 5.** No se tocó nada (ni los JSON ni `src/`). Sin `make test`: no hubo cambios de código.

**5.3 (cota informativa, sin escribir `max_runtime_s`).** Cota medida = 222·`t_ent` + 111·`t_pred` con la media de las 2 ventanas de su caso; peor caso con 60 épocas:

| campaña | t_ent medio (ép.) | cota medida | peor caso 60 ép. | cota × 3 |
|---|---|---|---|---|
| `mlp-b0` | 21,12 s (15) | 1,37 h | 5,28 h | 15 000 s |
| `conv-b0` | 37,55 s (19) | 2,39 h | 7,39 h | 26 400 s |
| `mlp-b05` | 58,18 s (17) | 3,66 h | 12,73 h | 39 600 s |
| `conv-b05` | 66,40 s (15) | 4,17 h | 16,45 h | 45 600 s |

Ninguna cota medida pasa de 10 h. Suma de las 4 medidas ≈ 11,6 h; con concurrencia 2, ≈ 5,8 h de lote. El peor caso sí pasa de 10 h en `mlp-b05` (12,73 h) y `conv-b05` (16,45 h).

**Consulta al operador:** el chequeo de 5.2 dio diferencias > 2 % en 5 de 12 ridges (hasta 25 %). **Decisión del operador (opción 1): se acepta.** La red compartida sale igual o mejor que la propia en 4 de los 5 casos > 2 % (mlp 2025-07 1e-3 y 1e-5, conv1d 2025-07 1e-3 y 1e-5); solo conv1d 2023-04 1e-5 queda 3,24 % peor (10,71 frente a 10,38).

**5.3 (hecho).** `max_runtime_s` = cota medida × 3, a múltiplo de 600: `mlp-b0` 15 000, `conv-b0` 26 400, `mlp-b05` 39 600, `conv-b05` 45 600 (el mínimo del archivo es 3600; todas lo superan).

