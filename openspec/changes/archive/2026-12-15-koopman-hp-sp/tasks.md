Tag al cierre: `koopman-hp-sp`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test` y `docker compose run --rm dev pytest -q -m real` como `make test-real`. Detalle en `design.md` (numeración de los puntos) y en D61 de `decisions.md`. `koopman`, `ae_dmd`, `bc`, DMD, DMDc, LightGBM y el dashboard no cambian de resultado: todo cambio a código compartido (`config`, `koopman_hp`, `campaigns`) lleva test de regresión. Durante un tramo, correr solo los tests de lo que se tocó y `make test` completo al final (D45). Un commit por tarea. El build, el push, el lote y el import son del implementador (D4); las paradas `[OPERADOR]` son consultas.

**Pase automático.** Cada tramo termina con `make test` en verde y su `> Traspaso:`, y pasa al siguiente con `siguiente_tramo` si se cumplen las condiciones de AGENTS. Cada tramo dice cómo termina: **pase** o **parada**. Paradas previstas: Tramo 4 (lote lanzado, caso 5) y Tramo 7 (cierre). El Tramo 5 lo abre el operador cuando el lote terminó y pasa al 6 con el pase normal; **parada (caso 2)** solo si una campaña queda `FAILED` o se pasa de su `max_runtime_s` (pasarse de la cota estimada se anota y sigue). **Parada (caso 2)** en el Tramo 6 si la regla de D61 no se cumple. Cualquier otra duda es el caso 2 (anotar en `## Notas de implementación` y consultar).

## Tramo 1 — Params y pérdida sin pesos

Fin del tramo: **pase** al Tramo 2.

- [x] 1.1 `config.py` (design 1): `ponderar`, `factores_w_lin`, `params_r` y `semillas_busqueda` con sus defaults; listas vacías, repetidas o no numéricas rechazadas con `params.<campo>`; `semillas_busqueda` rechazado con `fase = "reajuste"`; `_koopman_hp_elegida` acepta cualquier factor positivo. Tests: los escenarios de "Params del modelo `koopman_hp`"; importar `config` no importa `torch`. (3e21d65)
- [x] 1.2 `koopman_hp.combos(factores, params_r)` y `combo_id` (design 2): con los defaults da los 6 de hoy y los mismos ids (`x1_sigmoide`); factor 0,2 da `x0.2_sigmoide`. Tests de producto y de id; `FACTORES_W_LIN` y `PARAMS_R` siguen existiendo como defaults. (df8d13c)
- [x] 1.3 `perdida_pred(..., ponderar=True)` y `_tensores_fit` (design 3): con `ponderar = false`, `pesos` = 1. Tests: igual a `koopman.perdida_pred` con todos los `w` en 1; con `ponderar = true` sigue igual que hoy (mismo valor con valores a mano). (791178c)
- [x] 1.4 Correr `make test`.

> Traspaso: Tramo 1 completo: `config` valida `ponderar`, `factores_w_lin`, `params_r` y `semillas_busqueda` con sus defaults y rechazos; `combos`/`combo_id` (enteros sin decimal, ×0,2 como `x0.2_sigmoide`); `perdida_pred` y `_tensores_fit` con `w = 1` si `ponderar = false`. `make test` verde (1401). Sigue Tramo 2 (búsqueda con semillas, salidas y cota).

## Tramo 2 — Búsqueda con semillas, salidas y cota

Fin del tramo: **pase** al Tramo 3.

- [x] 2.1 `search_hp(..., semillas)` (design 4): acumula predicciones por semilla, ensambla con la media y calcula puntaje, F1 y conteos sobre el ensamble; `configs.json` suma `semillas` y `por_semilla`. Tests: con 2 combos, 2 semillas y 4 ventanas + test hay 8 precalentados y los entrenamientos esperados; el ensamble es la media (10, 12, 14 → 12); una fila sin todas las semillas queda fuera; el test no decide. (05835aa)
- [x] 2.2 `hp_predicciones` con las 3 semillas y la fila del ensamble (`semilla = -1`) y `@pre` una vez por ventana y semilla (design 5). Tests: una búsqueda sintética con 2 semillas y 2 combos trae las filas por semilla y la del ensamble; `verificar_salidas` sigue sin cambios. (f2ffceb)
- [x] 2.3 `cota_horas_hp(tiempos, fase, n_combos, n_semillas)` (design 6): con los defaults da la fórmula de D60; con 3 combos y 3 semillas da `39·pre + 117·(60·ent + 4·corte) + 39·v`. Tests con tiempos conocidos a mano. (08fe088)
- [x] 2.4 Correr `make test`.

> Traspaso: Tramo 2 completo: `search_hp` con semillas y ensamble (configs con `semillas` y `por_semilla`; `w_lin_factor` float), `_filas_busqueda` con filas por semilla y ensamble (`semilla = -1`) y `@pre` por ventana y semilla, `cota_horas_hp` con `n_combos`/`n_semillas`. `make test` verde (1406). Sigue Tramo 3 (modelo, campañas y regresión).

## Tramo 3 — Modelo, campañas y regresión

Fin del tramo: **pase** al Tramo 4.

- [x] 3.1 `model`/`_config_hp` (design 1 y 5): los params nuevos llegan al `extra` de `params.json`; las métricas de cada serie son las del ensamble. Test de integración sintético de `zona.run` con `fase = "busqueda"`: 6 carpetas con sus predicciones, `configs.json` con las filas de (combo, corte), `hp_*` y `verificacion.json` sin faltantes. (110d6d0)
- [x] 3.2 `campaigns/khp-mlp-sp.json` y `campaigns/khp-mlp-aug-sp.json` (design 7) con `max_runtime_s` = cota × 3 a múltiplo de 600 (informar la cifra de antes de crearlos) y test que los valida con `campaign.py` (3 combos, 3 semillas, `ponderar false`, sin `elegida`). (292f98f)
- [x] 3.3 Test de regresión (design 12): una búsqueda sintética con 1 semilla, 6 combos y los defaults nuevos explícitos da las mismas filas que sin ellos; `koopman`, `ae_dmd` y `bc` siguen verdes; `koopman_hp` con `params` de `khp-mlp` valida igual que antes. (eb5c509)
- [x] 3.4 Correr `make test`.

> Traspaso: Tramo 3 completo: `model`/`_config_hp` pasan `ponderar`, `factores_w_lin`, `params_r` y `semillas_busqueda` al `extra` de `params.json`, y las métricas de serie salen del ensamble; campañas `khp-mlp-sp` (cota ≈ 6,4 h, `max_runtime_s` 69 600) y `khp-mlp-aug-sp` (cota ≈ 6,7 h, 72 600); regresión con defaults nuevos y `khp-mlp` en verde. `make test` verde (1411). Sigue Tramo 4 (smoke local, imagen y lote; termina en parada caso 5).

## Tramo 4 — Smoke local, push y lote (implementador, con las llaves de `sinca-local`)

Fin del tramo: **parada por lote lanzado (caso 5, sin pase)**: verifica que partió, informa la hora estimada de término y se detiene. Si el smoke falla (error, NaN, `verificar_salidas` con faltantes), **parada (caso 2)** antes del push. Si `lote` se niega por un lote `RUNNING` (D54) o hay `AccessDenied`, **parada (caso 2)**; no usa `--forzar`.

- [x] 4.1 Smoke local (design 8): 2 casos (aumentado sí/no), 1 ventana (2023-07), 3 épocas, cortes reducidos, 2 combos (×0,2 y ×5) y 2 semillas, con script desechable en `data/tmp`. Sin inf/NaN, `verificar_salidas` sin faltantes; anotar s/época y que el ensamble sale de la media. (ok: 2 casos, 173/187 s, ≈6,2/6,7 s/época, 4 filas en `configs.json`, semillas -1/0/1, ensamble = media dif 0, JSON sin inf/NaN, `verificacion.json` `{\"faltan\": [], \"vacios\": []}`)
  ```powershell
  docker build -f docker/train.Dockerfile --build-arg GIT_SHA=smoke -t sinca-train:smoke .
  docker run --rm --cpus 8 -v "${PWD}/data:/app/data" --entrypoint python sinca-train:smoke data/tmp/smoke_khp_sp.py
  ```
- [x] 4.2 Cota por campaña con los tiempos reales de `koopman-hp` (`cota_horas_hp` con 3 combos y 3 semillas) y `max_runtime_s` (cota × 3, múltiplo de 600, mínimo 3600); informar cota, gasto esperado (~13 h de jobs, ~6 USD) y máximo (Σ `max_runtime_s` × ~0,46 USD/h). (cota mlp 6,37 h (15288 s × 117/78) y mlp-aug 6,69 h (16068 s × 117/78); `max_runtime_s` 69 600 y 72 600 como en los JSON; esperado ≈ 13,1 h ≈ 6,0 USD; máximo 141 600 s = 39,3 h ≈ 18,1 USD)
- [x] 4.3 Con el árbol limpio, construir la imagen, anotar el tag y empujarla (la contraseña no se imprime); anotar el digest: (tag `93bea5fec752`, digest `sha256:6a0a8be493c4a8af9b5d02c3f8034ec75e95a265c12173bbacea86c66f93393a`)
  ```powershell
  python scripts/campaign.py build
  pwsh -File scripts/push_image.ps1 <sha>
  ```
- [x] 4.4 Lanzar el lote (anotar id y hora) y, unos 2 min después, **una sola** consulta: (lote `lote-20261214-2035` lanzado 14-12 20:35, concurrencia 2; `khp-mlp-sp-20261214-2035` y `khp-mlp-aug-sp-20261214-2036` RUNNING con job `zona` InProgress; término estimado 15-12 ≈ 03:07, Σ cotas 13,06 h / 2)
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/khp-mlp-sp.json campaigns/khp-mlp-aug-sp.json --image-tag <sha> --concurrencia 2
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  ```
  Verificar la madre `RUNNING` y una campaña con su job creado. Informar ids y la hora estimada de término = lanzamiento + (Σ cotas) / 2. Dejar el traspaso y terminar.

> Traspaso: Tramo 4 cerrado con parada por lote lanzado (caso 5). Smoke 4.1 ok: 2 casos, ≈6,2/6,7 s/época, sin inf/NaN en JSON, `verificar_salidas` sin faltantes, ensamble = media. Imagen `93bea5fec752` (digest `sha256:6a0a8be4…9393a`) empujada; lote `lote-20261214-2035` a las 20:35, `khp-mlp-sp-20261214-2035` y `khp-mlp-aug-sp-20261214-2036` RUNNING, término ≈ 15-12 03:07 (máximo ≈ 18,1 USD, esperado ≈ 6,0 USD). Sigue Tramo 5 cuando el operador abra la sesión con el lote terminado.

## Tramo 5 — Resultados e import (el operador abre la sesión cuando el lote terminó)
Fin del tramo: **pase** al Tramo 6. **Parada (caso 2)** solo si una campaña queda `FAILED` o se pasa de su `max_runtime_s`: no relanzar ni subir el tope; anotar y consultar. Pasarse de la cota estimada (la del 4.2) se anota y el tramo sigue.

- [x] 5.1 Verificar el lote (`lote-status` y `status`); anotar `tiempo_s` y `facturable_s` frente a `max_runtime_s` y a la cota. (lote COMPLETA; mlp `tiempo_s`/`facturable_s` 22896 ≤ cota 22932 y max 69600; mlp-aug 24256 > cota 24102 (+0,6 %) y ≤ max 72600)
- [x] 5.2 Importar las 2 (`docker compose up -d mlflow` si hace falta) y verificar por campaña: `configs.json` con 12 filas, `por_semilla` con 3, los archivos `hp_*` y `verificacion.json` sin faltantes; `hp_predicciones` con `semilla = -1` y las 3 semillas. (ok: importadas las 2; 2874 filas en `metricas.parquet`; `configs.json` 12 filas y `por_semilla` 3; `verificacion.json` `{\"faltan\": [], \"vacios\": []}`; `hp_predicciones` con semillas -1/0/1/2)
  ```powershell
  docker compose run --rm dev python scripts/import_run.py <campaña>
  ```
- [x] 5.3 Informar por campaña el corte elegido (ensamble de 3 semillas) con su `rmse_pond` y F1, y las métricas de test (solo descripción; el corte elegido y el test no deciden). Correr `make test`. (mlp: corte 45 ×5, `rmse_pond` 18,893, F1 0,795 (tp35/fp13/fn5), test 27,554 / 0,586; mlp-aug: corte 60 ×5, `rmse_pond` 19,344, F1 0,837 (tp36/fp10/fn4), test 27,941 / 0,615; `pytest -q` 1411 passed)

> Traspaso: Tramo 5 completo: lote `lote-20261214-2035` COMPLETA; mlp 22 896 s (≤ cota 22 932) y mlp-aug 24 256 s (+0,6 % sobre cota 24 102, ≤ max 72 600); importadas las 2 a MLflow con `configs.json` de 12 filas, `por_semilla` 3, `verificacion.json` sin faltantes y `hp_predicciones` con semillas -1/0/1/2. Corte elegido: mlp corte 45 ×5 (`rmse_pond` 18,893, F1 0,795; test 27,554 / 0,586) y mlp-aug corte 60 ×5 (`rmse_pond` 19,344, F1 0,837; test 27,941 / 0,615). `pytest -q` verde (1411). Sigue Tramo 6 (análisis y regla).

## Tramo 6 — Análisis y regla

Fin del tramo: **pase** al Tramo 7 si la regla de D61 se cumple. **Parada (caso 2)** si no se cumple: dejar las tablas en `## Notas de implementación`, anotar la lectura y consultar; el implementador no lanza nada más.

- [x] 6.1 `src/sinca/train/hp_sp_analisis.py` (design 9): funciones puras de métricas por corte y semilla, filas comunes de un par, lectura de la regla por corte y factor, media y rango entre semillas. Tests sintéticos con valores a mano (fp, sesgo de picos, regla en 3 de 4 y en 2 de 4, sesgo de picos 0, empate de `rmse_pond`). (9 tests en `tests/train/test_hp_sp_analisis.py`) (2ad45b8)
- [x] 6.2 `scripts/analisis_koopman_hp_sp.py` (design 9 y 10): lee `data/training/` de `khp-mlp-sp`, `khp-mlp-aug-sp`, `khp-mlp` y `khp-mlp-aug` y escribe `data/comparacion/koopman-hp-sp-*.md` con el análisis 1 (pareado semilla 0, ×1 y ×5, 4 cortes, días de búsqueda) y el 2 (aumentado y `w_lin` con 3 semillas: media y rango). (escribe `koopman-hp-sp-pareado.md` y `koopman-hp-sp-semisillas.md`) (fadb51d)
- [x] 6.3 Correr el análisis, anotar en el traspaso la lectura de la regla por factor (fp y sesgo de picos en los 4 cortes), el sesgo medio, el corte elegido de cada campaña y las cifras del análisis 2. Correr `make test`.

> Traspaso: Tramo 6 completo: análisis en `data/comparacion/koopman-hp-sp-pareado.md` y `koopman-hp-sp-semisillas.md`; regla D61 **se confirma** (×1 4/4: fp 14/12/14/12 y sesgo_picos -32,44/-34,31/-33,30/-34,68; ×5 4/4: fp 10/11/16/16 y sesgo_picos -35,61/-32,50/-31,96/-28,51). Sesgo medio sin pesos entre -3,03 y +1,99 (×1 -0,60 a +0,19; ×5 -3,03 a +1,99) frente a 12,4–23,1 con pesos; corte elegido: mlp corte 45 ×5 (`rmse_pond` 18,89, F1 0,795, sesgo 2,09, sesgo_picos -27,46; test 27,55/0,586) y mlp-aug corte 60 ×5 (`rmse_pond` 19,34, F1 0,837, sesgo 0,36, sesgo_picos -32,55; test 27,94/0,615). Análisis 2 (3 semillas, media [rango]): `rmse_pond` 19,70–21,13 y F1 0,656–0,790; mejor `rmse_pond` medio aug ×0,2 c30 19,70 [2,23] y sin aug ×5 c45 19,99 [1,66]; sesgo_picos medio -34,35 a -27,46. `pytest -q` verde (1420 passed). Sigue Tramo 7 (registro, `real` y cierre).

## Tramo 7 — Registro y cierre

Fin del tramo: **parada de cierre** (caso 6: `/opsx-archive`, tag y push solo con la orden del operador).

- [x] 7.1 Escribir la entrada de `EXPERIMENT-LOG.md`: hipótesis, campañas y params, cotas y tiempos reales, la tabla pareada del análisis 1, la del análisis 2 y la lectura de la regla. `HALLAZGO:` solo con cifras, sin recomendaciones.
- [x] 7.2 Tests `real` nuevos (design 12) y correr `make test-real` (D45: el change toca el job). (8 tests en `tests/dashboard/test_koopman_hp_sp_real.py`; `pytest -q -m real` 147 passed, 1420 deselected)
- [x] 7.3 Verificar el criterio de cierre de `proposal.md` y anotarlo en el traspaso. Correr `make test`.

> Traspaso: Tramo 7 completo. `EXPERIMENT-LOG.md` con hipótesis, campañas/params, cotas y tiempos, análisis 1 y 2, lectura de la regla D61 (se confirma) y hallazgos; `real` nuevos en `tests/dashboard/test_koopman_hp_sp_real.py` (8 tests); criterio de cierre de `proposal.md` verificado: (1) regresión y `L_pred` sin pesos = media de `e²`, (2) smoke sin inf/NaN ni faltantes, (3) 2 campañas `COMPLETA` dentro de `max_runtime_s` (22 896 s ≤ 69 600; 24 256 s ≤ 72 600), (4) importadas con `configs.json` 12 filas, `por_semilla` 3, `verificacion.json` sin faltantes, (5) `data/comparacion/koopman-hp-sp-*.md` con análisis y regla, (6) `pytest -q` 1420 passed y `pytest -q -m real` 147 passed. Change cerrado; queda la parada de cierre (caso 6): archivar con `/opsx-archive`, tag `koopman-hp-sp` y push solo con orden del operador.

## Notas de implementación
