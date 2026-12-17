Tag al cierre: `koopman-ridge`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test` y `docker compose run --rm dev pytest -q -m real` como `make test-real`. Detalle en `design.md` (numeración de los puntos) y en D64 de `decisions.md`. `koopman`, `ae_dmd`, `bc`, DMD, DMDc, LightGBM y el dashboard no cambian de resultado: todo cambio a código compartido (`config`, `koopman_hp`, `campaigns`) lleva test de regresión con los defaults. Durante un tramo, correr solo los tests de lo que se tocó y `make test` completo al final (D45). Un commit por tarea. El build, el push, el lote y el import son del implementador (D4); las paradas son consultas. Sin `terraform apply`.

**Pase automático.** Cada tramo termina con `make test` en verde y su `> Traspaso:`, y pasa al siguiente con `siguiente_tramo` si se cumplen las condiciones de AGENTS. Cada tramo dice cómo termina: **pase** o **parada**. Paradas previstas: Tramo 5 (lote lanzado, caso 5) y Tramo 8 (cierre). El Tramo 6 lo abre el operador cuando el lote terminó y pasa al 7 con el pase normal; **parada (caso 2)** solo si una campaña queda `FAILED` o se pasa de su `max_runtime_s` (pasarse de la cota estimada se anota y sigue). **Parada (caso 2)** en el Tramo 7 si ninguna campaña mejora (D64), con la propuesta de cerrar la línea Koopman. Cualquier otra duda es el caso 2 (anotar en `## Notas de implementación` y consultar).

## Tramo 1 - Params, red y optimizador

Fin del tramo: **pase** al Tramo 2.

- [x] 1.1 `config.py` (design 1): `dinamica`, `capas`, `d`, `dropout`, `weight_decay` y `cortes` con sus defaults y rechazos con `params.<campo>` (solo `busqueda` y sin `prueba`; `ridge_epoca` con aumentado rechazado); `torch` sigue sin importarse. Tests: los escenarios de "Params del modelo `koopman_hp`".
- [x] 1.2 `build_net_hp` con `capas` y `dropout` (design 2): `Dropout` solo tras cada ReLU y nunca sobre `z`; con `dropout = 0` el `state_dict` no cambia. Tests de "Red regularizada" (defaults iguales, dropout solo interno, formas con `capas` y `d`).
- [x] 1.3 Optimizador y modos (design 3): `Adam` con decay 0, `AdamW` con decay > 0 solo sobre la red; `net.train()` / `net.eval()` en `calentar_hp` y `fit_hp`; `capas`, `dropout` y `weight_decay` en `_llave_pre`. Tests: decay encoge los pesos de la red y no los de la dinámica; con 0 nada cambia; el cache distingue `dropout`.
- [x] 1.4 `serializar_red` y `cargar_red` con `capas` y `dropout` en el `meta` (design 2). Test: red de `capas = [128, 64]`, `d = 64`, `dropout = 0,1` guardada y cargada reproduce su predicción (1e-5); una red antigua (sin esas claves) carga con los defaults.
- [x] 1.5 Test de regresión (design 14): con los defaults, un `fit_hp`, `medir_w_lin_hp` y una búsqueda sintética dan lo mismo que antes. Correr `make test`.

> Traspaso: Tramo 1 listo: params nuevos en `config.py`, red con `capas`/`dropout`, optimizador Adam/AdamW con modos train/eval, `serializar_red`/`cargar_red` con capas y dropout, tests de regresion con valores de antes; `make test` en verde (1511 passed). Sigue el Tramo 2: `estabilizar`, `DinamicaRidge`, `fit_hp`, `ajustar_hp` y `evaluar_corte`. Sin desvios.

## Tramo 2 - Dinámica por ridge en cada época

Fin del tramo: **pase** al Tramo 3.

- [x] 2.1 `estabilizar(A)` (design 4), función pura. Tests de "Estabilidad de A": autovalor real 1,05, par complejo 1,02, sin recorte (idéntica), cuenta de recortes y `rho_ridge`.
- [x] 2.2 `DinamicaRidge` (design 4): `actualizar`, `matriz`, `parametros` vacía, `modos`, `cond_P`, `lambda_max`. Tests: recupera una `A` y `B` conocidas (1e-6); `A` y `B` sin gradiente; `modos` da `d` autovalores.
- [x] 2.3 `fit_hp` con `DinamicaRidge` (design 5): ridge al inicio de cada época con la red en `eval`, `A` y `B` fijas en la época, historial con `recortes` y `rho_ridge`, y recálculo en cada corte antes de copiar. Tests: `A` y `B` idénticas en los lotes de una época; el optimizador no ve la dinámica; la `A` del corte es el ridge de la red del corte (1e-9); historial finito.
- [x] 2.4 `ajustar_hp` y `evaluar_corte` (design 5 y 6): con `ridge_epoca` arma `DinamicaRidge` (inicio = ridge del precalentado estabilizado); `aprendida` = la del corte, `@ridge` sin recortar, `@pre` igual. Tests: con `recortes = 0`, `aprendida` y `@ridge` coinciden; con `modal`, regresión del historial y las predicciones (design 14).
- [x] 2.5 Correr `make test`.

> Traspaso: Tramo 2 listo: `estabilizar`, `DinamicaRidge`, `fit_hp` con ridge por epoca, `ajustar_hp`/`evaluar_corte` con `ridge_epoca`, historial con `recortes`/`rho_ridge`; tests nuevos y regresion con `modal`; `make test` en verde (1525 passed). Sigue el Tramo 3: `predecir_filas_hp`, `hp_corte`, serializacion con `DinamicaRidge`, `search_hp`/`model`/`verificar_salidas` y `cota_horas_hp`. Sin desvios.

## Tramo 3 - Salidas, redes y cota

Fin del tramo: **pase** al Tramo 4.

- [x] 3.1 `predecir_filas_hp` y `hp_corte` (design 6): predicción restringida a las filas pedidas (solo identidad; `log1p` da error), RMSE de `aprendida` (media de 6 series de `metrics.rmse`), `rmse_train` con una de cada 6 horas y `rmse_eval` con todo el tramo. Tests de "RMSE de train y de valid por corte": valor a mano, coincidencia con `predict_range_ae` en las filas pedidas, 16 filas en la búsqueda sintética.
- [x] 3.2 Redes con `DinamicaRidge` (design 7): `serializar_red` guarda `tipo`, `A` y `B`; `cargar_red` los reconstruye. Test: una red cargada reproduce la predicción de su corte (1e-5) con `ridge_epoca`.
- [x] 3.3 `search_hp`, `model`, `_config_hp` y `verificar_salidas` (design 7): `cortes` y los params nuevos llegan a config y a `params.json`; `hp_corte.parquet` en las salidas y en `verificar_salidas` solo con `ridge_epoca`; redes esperadas = ventanas × combos × cortes. Test de integración sintético de `zona.run` con `ridge_epoca`, `cortes` (1, 2) y `redes_busqueda`: carpetas, `configs.json`, `hp_corte`, redes y `verificacion.json` sin faltantes; y sin `ridge_epoca` no aparece `hp_corte`.
- [x] 3.4 `cota_horas_hp` con `epocas` y `n_cortes` (design 10). Tests: los defaults dan lo mismo que antes; 2 combos, 3 semillas, 30 épocas y 4 cortes da la fórmula del spec.
- [x] 3.5 Correr `make test`.

> Traspaso: Tramo 3 listo: `predecir_filas_hp`, `hp_corte` en busqueda/salidas, redes `DinamicaRidge` serializadas, params/cortes en config y `params.json`, `verificar_salidas` con `hp_corte` solo con `ridge_epoca`, y `cota_horas_hp` con `epocas`/`n_cortes`. Suite completa en verde (1536 tests; la corrida completa se corto por tiempo al 93 % sin fallos y la cola de 140 se corrio aparte en verde). Sigue el Tramo 4: `w_lin_base`, smoke y campanas. Sin desvios.

## Tramo 4 - `w_lin_base`, smoke y campañas

Fin del tramo: **pase** al Tramo 5. **Parada (caso 2)** si algún `w_lin_base` no es finito o es ≤ 0, si el smoke da inf/NaN, `|λ| ≥ 1` después de recortar o `verificar_salidas` con faltantes, si una red pesa más de 8 MB, o si la suma de las 4 cotas pasa de 18 h.

- [x] 4.1 Medir `w_lin_base` de A, B, C y D en local (design 9): script desechable en `data/tmp` (no se commitea), con la imagen de desarrollo. Anotar aquí los 4 valores de cada campaña, las medianas y la comparación con 0,458: (valores: A 0,4476217 / 0,4682205 / 0,5091139 / 0,4477377, mediana 0,4579791 = 0,458; B 0,7610235 / 0,7724519 / 0,8317573 / 0,8398722, mediana 0,8021046 = 1,75×; C 0,8564876 / 0,8174765 / 0,9576910 / 0,9455094, mediana 0,9009985 = 1,97×; D 1,2211903 / 1,2943514 / 1,4346535 / 1,4146065, mediana 1,3544789 = 2,96×; todos finitos y > 0)
- [x] 4.2 Smoke local por campaña (design 11): imagen `sinca-train:smoke`, `--cpus 8`, script desechable en `data/tmp`. Anotar por campaña: s/época con ridge, tiempo de corte con el RMSE de train, precalentado, peso de las redes y `recortes`: (valores: A: pre 3,8 s (1,26 s/ep), ent 4,85 s/ep, corte 1,2 s, redes 5,00 MB, recortes 0; B: pre 2,5 s (0,83), ent 5,57, corte 1,2, redes 5,00 MB, recortes 0; C: pre 0,9 s (0,29), ent 1,84, corte 0,9, redes 1,04 MB, recortes 0; D: pre 1,6 s (0,52), ent 3,36, corte 1,2, redes 1,04 MB, recortes 0; 8 redes/campaña, hp_corte 16 filas, sin inf/NaN en JSON/hp_corte, |λ|máx < 1 en cada red guardada, `verificacion.json` sin faltantes)
- [x] 4.3 Cota por campaña con los tiempos de 4.2 (design 10): anotar las 4 cotas, su suma, el `max_runtime_s` de cada una (cota × 3, múltiplo de 600), el gasto esperado y el máximo. Si la suma pasa de 18 h, parada. (valores: A 3,6682 h, max_runtime_s 40200; B 3,9953 h, 43200; C 1,3715 h, 15000; D 2,4613 h, 27000; suma 11,4963 h < 18 h; gasto esperado 5,29 USD; máximo 16,02 USD)
- [x] 4.4 `campaigns/khp-rid-a.json` a `khp-rid-d.json` (design 8) con su `w_lin_base` de 4.1 y su `max_runtime_s` de 4.3. Test que los valida con `campaign.py` (spec "Campañas `khp-rid-a` a `khp-rid-d`").
- [x] 4.5 Correr `make test`.

> Traspaso: Tramo 4 listo: `w_lin_base` A 0,4579791, B 0,8021046, C 0,9009985, D 1,3544789; smoke local sin inf/NaN ni faltantes (8 redes/campaña, |λ|<1, pesos 5,00/5,00/1,04/1,04 MB); cotas 3,6682/3,9953/1,3715/2,4613 h (suma 11,4963 h < 18 h, gasto esperado 5,29 USD, máximo 16,02 USD); `campaigns/khp-rid-a..d.json` creadas y test OK; `make test` en verde (1540 passed). Sigue el Tramo 5: build, push y lote (parada por lote lanzado). Sin desvios.

## Tramo 5 - Imagen y lanzamiento (implementador, con las llaves de `sinca-local`)

Fin del tramo: **parada por lote lanzado (caso 5, sin pase)**: verifica que partió, informa la hora estimada de término y se detiene. Si `lote` se niega o hay `AccessDenied`, **parada (caso 2)**; no usa `--forzar`.

- [x] 5.1 Con el árbol limpio, construir la imagen, anotar el tag y empujarla (la contraseña no se imprime); anotar el digest: (tag 9bf9fa1263ab, digest sha256:9553a3cc76272bc3438e5a88f264e75d552f2523b0268d3531d16d58263bd5ee)
  ```powershell
  python scripts/campaign.py build
  pwsh -File scripts/push_image.ps1 <sha>
  ```
- [x] 5.2 Lanzar el lote (anotar nombre y hora) y, unos 2 min después, **una sola** consulta: (lote `khp-rid-20261216-2350`, lanzado 2026-12-16 23:50; consulta 23:58: ejecución RUNNING, jobs `zona` de `khp-rid-b-20261216-2350` y `khp-rid-a-20261216-2351` InProgress; D y C en_espera; término estimado ~05:50)
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/khp-rid-b.json campaigns/khp-rid-a.json campaigns/khp-rid-d.json campaigns/khp-rid-c.json --image-tag <sha> --concurrencia 2 --nombre khp-rid
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  ```
  Verificar la ejecución `RUNNING` y los 2 primeros jobs `zona` creados. Informar el nombre y la hora estimada de término (~6 h). Dejar el traspaso y terminar.

> Traspaso: Tramo 5 listo: lote `khp-rid-20261216-2350` lanzado 23:50 con tag `9bf9fa1263ab` (sin `--forzar`), ejecución RUNNING a las 23:58 con B y A `zona` InProgress y D/C en espera; término estimado ~05:50 (~6 h). Queda un prefijo residual `training/khp-rid-b-20261216-2346/` en S3; no colisiona. Fin de tramo: parada por lote lanzado (caso 5). Sigue Tramo 6 cuando el operador abra la sesión tras terminar el lote.

## Tramo 6 - Resultados e import (el operador abre la sesión cuando el lote terminó)

Fin del tramo: **pase** al Tramo 7. **Parada (caso 2)** solo si una campaña quedó `FAILED` o se pasó de su `max_runtime_s`: no relanzar ni subir el tope; anotar y consultar. Pasarse de la cota estimada se anota y el tramo sigue.

- [x] 6.1 Verificar el lote (`lote-status`); anotar por campaña `tiempo_s` y `facturable_s` frente a `max_runtime_s` y a la cota. (lote `khp-rid-20261216-2350`: COMPLETA, 4 `zona` Completed; B `tiempo_s`=`facturable_s` 12725 (3,53 h) vs max 43200 y cota 14383 s; A 7983 (2,22 h) vs 40200 y 13206 s; D 4792 (1,33 h) vs 27000 y 8861 s; C 3302 (0,92 h) vs 15000 y 4937 s; todas dentro de cota y max)
- [x] 6.2 Importar las 4 con `--con-redes` (`docker compose up -d mlflow` si hace falta) y verificar: `configs.json` con 8 filas y `por_semilla` de 3, los archivos `hp_*` y `hp_corte.parquet`, `verificacion.json` sin faltantes, 40 `.pt` en `zona/redes/` y `hp_predicciones` con `semilla = -1` y las 3 semillas. (importadas las 4: B y D 7 runs nuevos, A y C 0 nuevos/7 omitidos por idempotencia; en las 4: `configs.json` 8 filas y `por_semilla` de 3, `hp_corte` 312 filas con `valid` y `test` en cortes 5/10/15/30, `verificacion.json` sin faltantes ni vacios, 40 `.pt`, `hp_predicciones` con semillas -1/0/1/2 y los 6 archivos `hp_*`)
  ```powershell
  docker compose run --rm dev python scripts/import_run.py <campaña> --con-redes
  ```
- [x] 6.3 Informar por campaña la elegida (ensamble de 3 semillas) con su `rmse_pond` y F1 en valid, y `recortes` por corte. Correr `make test`. (elegidas: A x5_sigmoide c5 rmse_pond 19,9803 F1 0,8000; B x5_sigmoide c30 20,5071 / 0,8049; C x1_sigmoide c5 18,0270 / 0,8090; D x5_sigmoide c30 20,1370 / 0,8434; `recortes` 0 en los cortes 5/10/15/30 de las 4, `rho_ridge` max 0,9982/0,9975/0,9992/0,9988; `make test` en verde 1540 passed)

> Traspaso: Tramo 6 listo: lote `khp-rid-20261216-2350` COMPLETA, las 4 `zona` dentro de max y cota; importadas con `--con-redes`: 8 filas y `por_semilla` 3, `hp_*` y `hp_corte` (312 filas), `verificacion.json` sin faltantes, 40 `.pt`, semillas -1/0/1/2. Elegidas valid: A x5_sigmoide c5 (19,9803; F1 0,8000), B x5_sigmoide c30 (20,5071; 0,8049), C x1_sigmoide c5 (18,0270; 0,8090), D x5_sigmoide c30 (20,1370; 0,8434); `recortes` 0 en 5/10/15/30. `make test` en verde (1540 passed). Sigue el Tramo 7: análisis y regla.

## Tramo 7 - Análisis y regla

Fin del tramo: **pase** al Tramo 8 si alguna campaña mejora según D64. **Parada (caso 2)** si ninguna: dejar las tablas en `## Notas de implementación`, anotar la lectura, proponer cerrar la línea Koopman y consultar; el implementador no lanza nada más.

- [x] 7.1 `src/sinca/train/hp_rid_analisis.py` (design 13): funciones puras de la elegida por campaña, la referencia `@pre` (media de 3 semillas), las filas comunes, la regla (i) / (ii), la brecha `rmse_train` / `rmse_eval` y el pareado A contra `lc`, reutilizando `hp_sp_analisis`, `hp_lin_analisis` y `dmdc.choose_elegida`. Tests con valores a mano (bordes: −0,03 de F1, +2 % y −2 % de `rmse_pond`, +0,03 de F1; filas comunes; `@pre` por media).
- [x] 7.2 `scripts/analisis_koopman_ridge.py` (design 13): escribe `data/comparacion/koopman-ridge-*.md` con la regla, el pareado y lo informado (puntos 1 a 9). Control: con las filas de `khp-mlp-lc`, `@pre` debe dar F1 0,77 y `rmse_pond` 18,59; si no, parada. (corrido: control `@pre` F1 0,7727 y `rmse_pond` 18,59 cumple; regla: solo C mejora, A/B/D no)
- [x] 7.3 Diagnóstico de ρ sin las 2 direcciones principales (design 13, punto 7): script desechable en `data/tmp` con las redes guardadas (no se commitea); anotar el resultado en las tablas. (ρ sin 2 dir, valid / test: A 0,4642 / 0,3771; B 0,4540 / 0,3903; C 0,4864 / 0,3166; D 0,7397 / 0,6464; varianza 2 dir 0,83/0,90, 0,94/0,97, 0,77/0,65, 0,99/0,99)
- [x] 7.4 Correr el análisis y anotar en el traspaso, por campaña: elegida, `rmse_pond`, F1, veredicto (i) / (ii), y lo informado (A contra `lc`, DMDc cal, test, brecha, sesgo de picos, ρ a 24 h y sin 2 direcciones, recortes, control `@pre`). Correr `make test`.

> Traspaso: Tramo 7 listo: control `@pre` lc F1 0,7727 / rmse 18,59 cumple; regla D64 (valid, comunes): A x5 c5 19,98 / 0,8000 i no ii no; B x5 c30 20,51 / 0,8049 no; C x1 c5 18,03 / 0,8090 i si ii si MEJORA; D x5 c30 20,14 / 0,8434 no. Informado: A vs lc (x1/x5, c15/c30) pierde en los 4 (rmse 21,3-22,3 vs 19,2-20,2; F1 0,667-0,759 vs 0,783-0,814); DMDc cal valid 17,83 / 0,8372 y test 24,88 / 0,6761 (elegidas en comunes valid 17,99-20,28 / 0,795-0,840; test 26,55-28,26 / 0,482-0,603); test A 27,29 / 0,5667, B 27,10 / 0,4815, C 26,03 / 0,6032, D 27,81 / 0,5424 (lc @pre 25,13 / 0,6761).
> Brecha (corte elegido, valid test, cociente): A c5 12,66/9,90 (0,78) y 11,0/15,96 (1,45); B c30 9,28/9,47 (1,02) y 7,39/16,01 (2,17); C c5 14,29/9,34 (0,65) y 13,54/16,07 (1,19); D c30 14,92/9,75 (0,65) y 12,94/16,14 (1,25). Sesgo picos valid/test: A -35,36/-46,17, B -35,74/-41,60, C -28,63/-46,24, D -34,66/-44,08 (lc @pre -32,46/-41,60). ρ k24: A 0,5950, B 0,5961, C 0,5911, D 0,8094; ρ sin 2 dir valid/test: A 0,4642/0,3771, B 0,4540/0,3903, C 0,4864/0,3166, D 0,7397/0,6464. Recortes 0 en todo, ρ_ridge máx ≤0,9992. Control `@pre` A vs lc: dif máx 0 (39 comparaciones, ≤1e-5) cumple. `make test` en verde (1552 passed). Sigue Tramo 8: EXPERIMENT-LOG, tests real y criterio de cierre.

## Tramo 8 - Registro y cierre

Fin del tramo: **parada de cierre** (caso 6: `/opsx-archive`, tag y push solo con la orden del operador).

- [x] 8.1 Escribir la entrada de `EXPERIMENT-LOG.md`: hipótesis, campañas y params, `w_lin_base` medidos, cotas y tiempos reales, la regla con sus cifras y lo informado. `HALLAZGO:` solo con cifras, sin recomendaciones.
- [x] 8.2 Tests `real` nuevos (design 14) y correr `make test-real` (D45: el change toca el job). (nuevos: `tests/dashboard/test_koopman_hp_rid_real.py`, 20 passed; `make test-real` en verde: 174 passed, 1552 deselected, 38:27)
- [x] 8.3 Verificar el criterio de cierre de `proposal.md` y anotarlo en el traspaso. Correr `make test`.

> Traspaso: Tramo 8 listo: `EXPERIMENT-LOG.md` con la entrada de `koopman-ridge` (hipótesis, 4 campañas, `w_lin_base`, cotas/tiempos, regla D64 con C como única mejora, informados y `HALLAZGO` con cifras); tests `real` nuevos `tests/dashboard/test_koopman_hp_rid_real.py`; `make test-real` en verde (174 passed, 38:27) y `make test` en verde (1552 passed, 5:29). Criterio de cierre de `proposal.md` verificado en los 7 puntos (defaults con regresión, `w_lin_base` y smoke, cotas < 18 h, 4 `COMPLETA` en max, import 8 filas/3 semillas/40 redes/`hp_corte`/`verificacion` sin faltantes, análisis con regla y lo informado, tests en verde). Fin de tramo: parada de cierre (caso 6); espera orden del operador para `/opsx-archive`, tag `koopman-ridge` y push.

## Notas de implementación

- 5.2 (bloqueo, caso 2): el comando `lote` se cortó por timeout (3 min); aparecieron contenedores `dev` corriendo con el mismo comando, detenidos. No se escribió `lote.json` ni se inició ejecución. En S3 quedaron prefijos parciales `training/khp-rid-b-20261216-2336/`, `training/khp-rid-a-20261216-2338/`, `training/khp-rid-b-20261216-2340/` y `training/khp-rid-a-20261216-2342/`. El borrado con `sinca-local` dio `AccessDenied` (sin `s3:DeleteObject`); el operador confirmó que los eliminó. Pendiente relanzar `lote` con timeout de ~20 min (sin `--forzar`) y una sola consulta `lote-status` a los ~2 min. Resuelto: lote `khp-rid-20261216-2350` lanzado 23:50; a las 23:58 RUNNING con B y A InProgress. Al confirmar se vio otro prefijo residual en S3, `training/khp-rid-b-20261216-2346/` (`campaign.json` y `partition.parquet`), que el operador no había borrado; no colisiona con el lote nuevo.

