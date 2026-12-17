Tag al cierre: `koopman-hp-lin`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test` y `docker compose run --rm dev pytest -q -m real` como `make test-real`. Detalle en `design.md` (numeración de los puntos) y en D63 de `decisions.md`. `koopman`, `ae_dmd`, `bc`, DMD, DMDc, LightGBM y el dashboard no cambian de resultado: todo cambio a código compartido (`config`, `koopman_hp`, `campaigns`) lleva test de regresión. Durante un tramo, correr solo los tests de lo que se tocó y `make test` completo al final (D45). Un commit por tarea. El build, el push, la campaña y el import son del implementador (D4); las paradas `[OPERADOR]` son consultas. Sin `terraform apply`.

**Pase automático.** Cada tramo termina con `make test` en verde y su `> Traspaso:`, y pasa al siguiente con `siguiente_tramo` si se cumplen las condiciones de AGENTS. Cada tramo dice cómo termina: **pase** o **parada**. Paradas previstas: Tramo 4 (campaña lanzada, caso 5) y Tramo 7 (cierre). El Tramo 5 lo abre el operador cuando la campaña terminó y pasa al 6 con el pase normal; **parada (caso 2)** solo si la campaña queda `FAILED` o se pasa de su `max_runtime_s` (pasarse de la cota estimada se anota y sigue). **Parada (caso 2)** en el Tramo 6 si la regla de D63 no da mejora. Cualquier otra duda es el caso 2 (anotar en `## Notas de implementación` y consultar).

## Tramo 1 - Params y pérdida centrada

Fin del tramo: **pase** al Tramo 2.

- [x] 1.1 `config.py` (design 1): `l_lin` y `redes_busqueda` con sus defaults y rechazos con `params.<campo>`; `redes_busqueda` rechazado con `fase = "reajuste"` y con semillas fuera de `semillas_busqueda`; importar `config` no importa `torch`. Tests: los escenarios de "Params del modelo `koopman_hp`".
- [x] 1.2 `perdida_lin_centrada` (design 2), sin tocar `perdida_lin`. Tests de "Pérdida `L_lin` centrada": predicción exacta = 0, escala y desplazamiento, ruido puro ≈ 8/7, latente constante finito, gradientes, valor a mano de 2 filas con d = 1.
- [x] 1.3 `fit_hp` con `l_lin` (design 3): con `"centrada"` arma `z8` y suma `eps_lin` al historial; con `"z2"` nada cambia. Tests: historial finito con `eps_lin`; regresión: un `fit_hp` sintético sin `l_lin` y con `"z2"` da el mismo historial.
- [x] 1.4 `medir_w_lin_hp` con la misma pérdida (design 4). Tests: con `"z2"` igual a `koopman.medir_w_lin`; con `"centrada"` finito y positivo sobre pares sintéticos.
- [x] 1.5 Correr `make test`.

> Traspaso: Tramo 1 hecho: `l_lin` y `redes_busqueda` validados en `config.py`; `perdida_lin_centrada`, `fit_hp` y `medir_w_lin_hp` con `centrada`; `make test` verde (1461 passed). Sigue Tramo 2. Sin desvíos; las notas del Tramo 6 siguen en `## Notas de implementación`.

## Tramo 2 - Redes de la búsqueda y plomería

Fin del tramo: **pase** al Tramo 3.

- [x] 2.1 `search_hp(..., redes=None)` y `nombre_red_busqueda` (design 6): `ajustar_hp` con `con_redes` solo en las (ventana, semilla) pedidas; serializa con `serializar_red` en cada corte y no acumula copias. Tests: búsqueda sintética con 2 combos, cortes (1, 2) y `redes_busqueda` guarda 8 archivos con el nombre nuevo; sin él, ninguno; una red cargada reproduce la predicción de su corte (1e-5).
- [x] 2.2 `verificar_salidas` con `redes_esperadas` en la búsqueda (design 6). Tests: faltan redes, redes completas y búsqueda sin redes pedidas (igual que antes).
- [x] 2.3 `model` y `_config_hp`: `l_lin` y `redes_busqueda` llegan a `config` y al `extra` de `params.json`; `diagnostico["redes"]` de la búsqueda llega a `zona/redes/` y a `verificar_salidas` con el conteo esperado. Test de integración sintético de `zona.run` con `fase = "busqueda"`, `l_lin = "centrada"` y `redes_busqueda`: carpetas, `configs.json`, redes y `verificacion.json` sin faltantes.
- [x] 2.4 Test de regresión (design 11): una búsqueda sintética con 1 semilla, 6 combos y los defaults nuevos explícitos (`l_lin = "z2"`, sin `redes_busqueda`) da las mismas filas que sin ellos; `koopman`, `ae_dmd` y `bc` siguen verdes.
- [x] 2.5 Correr `make test`.

> Traspaso: Tramo 2 hecho: `search_hp` guarda redes con `nombre_red_busqueda`, `verificar_salidas` acepta `redes_esperadas` en búsqueda, `l_lin` y `redes_busqueda` llegan a config, params.json y `zona/redes/`; regresión de defaults y `make test` verde (1467 passed). Sigue Tramo 3 (medir `w_lin_base`, smoke, cota y campaña). Sin desvíos.

## Tramo 3 - `w_lin_base`, smoke y campaña

Fin del tramo: **pase** al Tramo 4. **Parada (caso 2)** si `w_lin_base` no es finito o es ≤ 0, si el smoke da inf/NaN o `verificar_salidas` con faltantes, o si una red pesa más de 8 MB.

- [x] 3.1 Medir `w_lin_base` en local (design 5): script desechable en `data/tmp` (no se commitea), con la imagen de desarrollo. Anotar aquí los 4 valores, la mediana y la comparación con 0,854: (valores: 2023-07 0,4476; 2024-01 0,4682; 2024-10 0,5091; 2025-04 0,4477; mediana: 0,4580; 0,54 × 0,854)
  ```powershell
  docker compose run --rm dev python data/tmp/medir_w_lin_lc.py
  ```
- [x] 3.2 Smoke local (design 8): 1 caso, 1 ventana (2023-07) + test, 3 épocas, cortes (1, 2), 2 combos, 2 semillas, `l_lin = "centrada"` y `redes_busqueda = {ventanas: ["2023-07", "test"], semillas: [0]}`. Esperadas 8 redes (2 ventanas × 2 combos × 2 cortes). Anotar s/época, el peso real por red y el conteo de redes. (resultado: 177,1 s, 6,33 s/época; 8 redes de 5,00 MB; 4 filas en `configs.json`; 16 épocas de historial con `eps_lin` finito; `verificacion.json` sin faltantes; predicciones por serie sin NaN/inf)
  ```powershell
  docker build -f docker/train.Dockerfile --build-arg GIT_SHA=smoke -t sinca-train:smoke .
  docker run --rm --cpus 8 -v "${PWD}/data:/app/data" --entrypoint python sinca-train:smoke data/tmp/smoke_khp_lc.py
  ```
- [x] 3.3 Cota con los tiempos reales de `khp-mlp-sp` (`cota_horas_hp` con 3 combos y 3 semillas) y `max_runtime_s` = cota × 3, múltiplo de 600, mínimo 3600. Informar cota, gasto esperado (~6,4 h, ~3 USD) y máximo (`max_runtime_s` × ~0,46 USD/h) antes de crear el JSON: (cota: 6,37 h (22 932 s, la de `khp-mlp-sp`); `max_runtime_s`: 69 600; esperado ~ 6,4 h ~ 3,0 USD; máximo 8,9 USD)
- [x] 3.4 `campaigns/khp-mlp-lc.json` (design 7) con el `w_lin_base` de 3.1 y `max_runtime_s` de 3.3. Test que lo valida con `campaign.py` (3 combos, 3 semillas, `ponderar false`, `l_lin centrada`, sin `elegida`, nombre ≤ 40 caracteres con fecha).
- [x] 3.5 Correr `make test`.

> Traspaso: Tramo 3 hecho: `w_lin_base` 0,4580 (mediana de 0,4476/0,4682/0,5091/0,4477); smoke ok (177,1 s, 6,33 s/época, 8 redes de 5,00 MB, `eps_lin` finito, sin faltantes); cota 6,37 h y `max_runtime_s` 69 600; `campaigns/khp-mlp-lc.json` creado y validado; `make test` verde (1468). Sigue Tramo 4 (imagen y lanzamiento).

## Tramo 4 - Imagen y lanzamiento (implementador, con las llaves de `sinca-local`)

Fin del tramo: **parada por campaña lanzada (caso 5, sin pase)**: verifica que partió, informa la hora estimada de término y se detiene. Si `start` se niega o hay `AccessDenied`, **parada (caso 2)**; no usa `--forzar`.

- [x] 4.1 Con el árbol limpio, construir la imagen, anotar el tag y empujarla (la contraseña no se imprime); anotar el digest: (tag f6e881965cfe, digest sha256:0ae67bc6722b56a06d7c58b56e0391faa6d1d689d02913722d0e856b418988f3)
  ```powershell
  python scripts/campaign.py build
  pwsh -File scripts/push_image.ps1 <sha>
  ```
- [x] 4.2 Lanzar la campaña (anotar nombre y hora) y, unos 2 min después, **una sola** consulta: (campaña khp-mlp-lc-20261215-2228, lanzada 2026-12-15 22:28; término estimado ≈ 2026-12-16 04:50)
  ```powershell
  docker compose run --rm dev python scripts/campaign.py start campaigns/khp-mlp-lc.json --image-tag <sha>
  docker compose run --rm dev python scripts/campaign.py status <campaña>
  ```
  Verificar la ejecución `RUNNING` y el job `zona` creado. Informar el nombre y la hora estimada de término. Dejar el traspaso y terminar.

> Traspaso: Tramo 4 hecho: imagen `f6e881965cfe` (digest `sha256:0ae67bc6722b56a06d7c58b56e0391faa6d1d689d02913722d0e856b418988f3`) empujada; campaña `khp-mlp-lc-20261215-2228` lanzada 2026-12-15 22:28, `RUNNING` con job `zona` `InProgress` a los 2 min; término estimado ≈ 2026-12-16 04:50 (cota 6,37 h). Parada por campaña lanzada (caso 5): el operador abre Tramo 5 cuando termine.

## Tramo 5 - Resultados e import (`[OPERADOR]` abre la sesión cuando la campaña terminó)

Fin del tramo: **pase** al Tramo 6. **Parada (caso 2)** solo si la campaña quedó `FAILED` o se pasó de su `max_runtime_s`: no relanzar ni subir el tope; anotar y consultar. Pasarse de la cota estimada se anota y el tramo sigue.

- [x] 5.1 Verificar la campaña (`status`); anotar `tiempo_s` y `facturable_s` frente a `max_runtime_s` y a la cota. (SUCCEEDED; tiempo_s = facturable_s = 24 356 s; 35,0 % de `max_runtime_s` 69 600; 6,2 % sobre la cota de 22 932 s)
- [x] 5.2 Importar (`docker compose up -d mlflow` si hace falta) y verificar: `configs.json` con 12 filas y `por_semilla` con 3, los archivos `hp_*`, `verificacion.json` sin faltantes, 60 `.pt` en `zona/redes/` y `hp_predicciones` con `semilla = -1` y las 3 semillas. (importado con `--con-redes`: 12 filas, `por_semilla` 3, 5 `hp_*`, `verificacion.json` `faltan []`/`vacios []`, 60 `.pt` = 314,7 MB, semillas -1/0/1/2)
  ```powershell
  docker compose run --rm dev python scripts/import_run.py <campaña>
  ```
- [x] 5.3 Informar el corte elegido (ensamble de 3 semillas) con su `rmse_pond` y F1, y las métricas de test (solo descripción). Anotar `eps_lin` frente a `den_lin` en las últimas épocas (si `eps_lin` pasa de ~20 % de `den_lin`, `HALLAZGO:` con cifras). Correr `make test`. (elegida ×5 sigmoide c15: valid `rmse_pond` 19,20, F1 0,783; test `rmse_pond` 25,51, F1 0,627; `eps_lin`/`den_lin` última época máx 0,11 %; `make test` verde, 1468 passed)

> Traspaso: Tramo 5 hecho: campaña `SUCCEEDED` en 24 356 s (facturable igual; 35 % de 69 600 y 6,2 % sobre la cota), importada con `--con-redes` (12 filas, `por_semilla` 3, 60 redes de 314,7 MB, `verificacion.json` sin faltantes, semillas -1/0/1/2). Elegida ×5 sigmoide c15: valid `rmse_pond` 19,20 y F1 0,783; test 25,51 y 0,627; `eps_lin`/`den_lin` último ~0,11 %; `make test` verde (1468). Sigue Tramo 6 (análisis y regla).

## Tramo 6 - Análisis y regla

Fin del tramo: **pase** al Tramo 7 si la regla de D63 da mejora. **Parada (caso 2)** si no: dejar las tablas en `## Notas de implementación`, anotar la lectura y consultar; el implementador no lanza nada más.

- [x] 6.1 `src/sinca/train/hp_lin_analisis.py` (design 10): funciones puras de `M_rho` por semilla, ρ de (factor, corte) como mediana de 3 semillas, lectura de (a1), (a2), (b) y (c) y pareado por factor y corte, reutilizando `hp_sp_analisis` y `rho_dmdc`. Tests con valores a mano (ρ por k, mediana entre ventanas y de 3 semillas con 1,03 / 1,09 / 0,98 → 1,03; bordes: ρ = 1 en (a1), (a2) con 3 de 4 y con 2 de 4 cortes, F1 −0,03, `rmse_pond` +2 %).
- [x] 6.2 `scripts/analisis_koopman_hp_lin.py` (design 10): lee `data/training/` de `khp-mlp-lc` y `khp-mlp-sp` y escribe `data/comparacion/koopman-hp-lin-*.md` con la regla (elegida de cada campaña), el pareado y, solo informados, ρ de `@ridge` y F1 y `rmse_pond` de `@ridge` y `@pre` de las dos campañas. Control: la elegida de `khp-mlp-sp` debe dar ρ = 1,03 con la mediana de 3 semillas; si no, parada (caso 2).
- [x] 6.3 Correr el análisis y anotar en el traspaso: ρ (mediana de 3 semillas), F1 y `rmse_pond` de las dos elegidas, el veredicto de (a1), (a2), (b) y (c), y lo informado (test, GEC / fuera, sesgo de picos, `@ridge` y `@pre`, pareado por factor y corte). Correr `make test`.

> Traspaso: Tramo 6 hecho: control sp ρ 1,031 ok; elegida lc x5 c15 ρ 0,3447, F1 0,7826, rmse_pond 19,20; elegida sp x5 c45 ρ 1,031, F1 0,7955, rmse_pond 18,89; veredicto D63: (a1) sí (ρ<1), (a2) sí (4/4 cortes del factor x5), (b) sí (F1 −0,013), (c) sí (rmse +1,6 %) → hay mejora. Informados: test lc F1 0,6269/rmse 25,51 vs sp 0,5862/27,55; GEC lc 0,809/31,46 vs sp 0,8046/31,27, fuera lc 0/6,938 vs sp 0/6,515; sesgo_picos valid lc −29,85 vs sp −27,46; @ridge lc ρ 0,1945 F1 0,7727 rmse 19,82 vs sp ρ 0,7897 F1 0,625 rmse 23,33; @pre ambos F1 0,7727 rmse 18,59; pareado por factor y corte en `data/comparacion/koopman-hp-lin-pareado.md` y regla en `...-regla.md`. `make test` verde (1481 passed). Sigue Tramo 7 (registro, real y cierre).

## Tramo 7 - Registro y cierre

Fin del tramo: **parada de cierre** (caso 6: `/opsx-archive`, tag y push solo con la orden del `[OPERADOR]`).

- [x] 7.1 Escribir la entrada de `EXPERIMENT-LOG.md`: hipótesis, campaña y params, `w_lin_base` medido, cota y tiempo real, la regla con sus cifras y el pareado. `HALLAZGO:` solo con cifras, sin recomendaciones.
- [x] 7.2 Tests `real` nuevos (design 11) y correr `make test-real` (D45: el change toca el job).
- [x] 7.3 Verificar el criterio de cierre de `proposal.md` y anotarlo en el traspaso. Correr `make test`.

> Traspaso: Tramo 7 hecho: entrada en `EXPERIMENT-LOG.md` con D63, cifras y pareado; tests `real` de `khp-mlp-lc` (6) y `make test-real` verde (154 passed); criterio de cierre de `proposal.md` verificado 1-6 (regresión con `z2`; `w_lin_base` 0,4580 y smoke sin faltantes; `khp-mlp-lc` `COMPLETA` en 24 356 s dentro de 69 600; import con 12 filas, `por_semilla` 3, 60 redes y `verificacion.json` sin faltantes; `data/comparacion/koopman-hp-lin-*.md` con regla y pareado; `make test` 1481 passed y `make test-real` 154 passed). Sin tareas pendientes: parada de cierre (caso 6); `/opsx-archive`, tag `koopman-hp-lin` y push solo con orden del operador.

## Notas de implementación

- Tramo 6 (indicación del operador): `@pre` no tiene `semilla = -1` en `hp_predicciones`; calcular su ensamble como media de las semillas 0, 1 y 2.
- Tramo 6 (indicación del operador): `rho_dmdc.leer_referencia` filtra semilla 0 y la elegida; leer `hp_linealidad` con las 3 semillas y los 4 cortes en `hp_lin_analisis`, sin cambiar `leer_referencia`.
