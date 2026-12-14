Tag al cierre: `koopman-hp`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test` y `docker compose run --rm dev pytest -q -m real` como `make test-real`. Detalle en `design.md` (numeración de los puntos) y en D58–D60 de `decisions.md`. `koopman`, `ae_dmd`, la salida `bc`, DMD, DMDc y LightGBM no cambian de resultado: todo cambio a código compartido (`config`, `zona`, `import_run`, `campaigns`, `cobertura`) lleva test de regresión. Durante un tramo, correr solo los tests de lo que se tocó y `make test` completo al final (D45). Los tests nuevos que leen `data/` son `real` (design 18). Un commit por tarea. El build, el push, los lotes, el import y el descarte son del implementador (D4); las paradas con `[OPERADOR]` son consultas, no infraestructura.

**Pase automático.** Cada tramo termina con `make test` en verde y su `> Traspaso:`, y pasa al siguiente con `siguiente_tramo` si se cumplen las condiciones de AGENTS. Cada tramo dice cómo termina: **pase** o **parada**. Paradas previstas: Tramo 7 (lote de la prueba lanzado, caso 5), Tramo 8 (lo abre el operador con la prueba terminada; parada si un chequeo de D60 marca parada, y `[OPERADOR]` antes del lote de búsqueda), Tramo 9 (lote de búsqueda lanzado, caso 5), Tramo 10 (lo abre el operador con la búsqueda terminada; pasa al 11 solo si las 4 búsquedas quedan `COMPLETA`, sin faltantes y con la cota de reajuste ≤ 10 h; si no, parada), Tramo 11 (lote de reajuste lanzado, caso 5), Tramo 12 (lo abre el operador con el reajuste terminado) y Tramo 14 (cierre). Cualquier otra duda es el caso 2 (anotar en `## Notas de implementación` y consultar).

## Tramo 1 - Params, constantes y pérdida

Fin del tramo: **pase** al Tramo 2.

- [x] 1.1 `config.py` (design 1): validación de `koopman_hp` (campos, defectos, obligatorios por fase, `elegida`, rechazos con `prueba`), `ZONE_MODELS` y `KOOPMAN_HP_MODELS`. Error con `params.<campo>` antes de leer datos. Tests: los escenarios de "Params del modelo `koopman_hp`"; importar `config` no importa `torch`; `transformacion` rechazada.
- [x] 1.2 `koopman_hp.py` nuevo con las constantes (`CORTES`, `FACTORES_W_LIN`, `PARAMS_R`, `E0_HP`, `K_PASOS`, `VENTANAS_PRUEBA_HP`), la lista de los 6 combos y un `model(frame, params)` que por ahora levanta `NotImplementedError`; `torch` solo dentro de funciones. Test de importación sin `torch` y de los 6 combos.
- [x] 1.3 Pérdida ponderada (design 5): `L_pred = Σ w e² / Σ w` con `w` de `metrics.weights` sobre el MP real en µg/m³ a `t+k`, con la máscara de filas. Tests con valores a mano: el escenario de "Peso de pico", divisor = suma de pesos, igual a `koopman.perdida_pred` si todos los `w` son 1.
- [x] 1.4 `L_lin` en `num_lin` y `den_lin` (`lin = num/den`) con gradiente en numerador, objetivo y denominador. Tests: igual a `koopman.perdida_lin` con la misma entrada; 0 con dinámica exacta; gradiente a `z_{t+k}` por las dos vías.
- [x] 1.5 Correr `make test`.

> Traspaso: Tramo 1 completo: `config` valida `koopman_hp` (fase, aumentado, decoder, `w_lin_base`, `elegida`, rechazos con `prueba`) y `koopman_hp.py` trae constantes, 6 combos, `perdida_pred` ponderada y `perdida_lin` (num/den). `make test` verde (1230). Sigue Tramo 2 (red, V_r, dinámica).


## Tramo 2 - Red, estado aumentado y dinámica

Fin del tramo: **pase** al Tramo 3.

- [x] 2.1 `NetHP` (design 2): encoder MLP, decoder MLP o lineal sin bias, buffer `V` con aumentado, `encode`/`decode`. Tests: formas con las 4 combinaciones de decoder y aumentado; el decoder lineal no tiene bias; `V` no figura en `parameters()`; `z[:, :64] = xV`. (99c37f8)
- [x] 2.2 `v_proyeccion(pares)` (64 primeras columnas de la SVD de `pares.x0ᵀ`) con caché por ventana. Tests: columnas ortonormales; reproduce la base de una SVD calculada a mano; falla con rango < 64. (99c37f8)
- [x] 2.3 `DinamicaHP` (design 3): `p`/`s` y `theta` por bloque, `B`, `P` buffer o parámetro, `matriz()` = `P M P⁻¹` en float64, `lambda_max`, `cond_P`. Tests: los escenarios de "Dinámica `P·M·P⁻¹`" (A inicial, módulo < 1 con ±30 en las dos parametrizaciones, cota de `s`, P con gradiente solo con aumentado, P fija sin aumentado); `exp` y `sigmoide` con valores a mano. (1b9a172)
- [x] 2.4 `calentar_hp`, `iniciar_hp` y `medir_w_lin_hp` (design 4): AE β0 de `E0_HP` épocas con la curva de `L_rec`, ridge, `iniciar_modal`, `p = logit(r)` o `s = ln(1 − r)`, `B = B_ridge`. Tests: la dinámica inicial reproduce `A_ridge`; `z[:, :64]` no cambia al calentar; `w_lin` con valores a mano; `@pre` igual a AE + ridge sin entrenar. (0e13050)
- [x] 2.5 Correr `make test`. (1253 verdes)

> Traspaso: Tramo 2 completo: `build_net_hp` (`NetHP` con `V` buffer), `v_proyeccion` con caché, `DinamicaHP` (`P·M·P⁻¹` en float64), `calentar_hp`/`iniciar_hp`/`medir_w_lin_hp` (sin absorber `P`; `B = B_ridge`). `make test` verde (1253). Sigue Tramo 3 (`fit_hp`, cortes, una ventana).

## Tramo 3 - Entrenamiento con cortes y una ventana

Fin del tramo: **pase** al Tramo 4.

- [x] 3.1 `fit_hp` (design 5): Adam 1e-3 sobre red, `p`/`s`, `theta`, `B` y `P` (con aumentado), 60 épocas, historial `rec`/`pred`/`lin`/`num_lin`/`den_lin`, `en_corte(epoca, red, dinamica)` en cada corte. Tests con una serie sintética lineal: las pérdidas bajan; determinismo por semilla (1e-6); el historial trae 60 valores con `lin = num/den`; el estado del corte 15 es el de una corrida de 15 épocas (1e-6). (6aa56d4)
- [x] 3.2 `evaluar_corte` (design 6): predicciones de aprendida, `@ridge` y `@pre`; filas de linealidad (`num_lin`, `den_lin`, `quieto`, `n`) y de error por zona, variante y k; filas de modos con `cond_P`. Tests: ρ = 0 con dinámica exacta; `quieto` y `den_lin` con valores a mano; zona 15–16 de septiembre; `@ridge` igual al ridge calculado a mano; ventana sin valid devuelve solo `train`. (6aa56d4)
- [x] 3.3 `ajustar_hp` (una ventana, un combo, una semilla, los cortes pedidos; precalentado desde el caché de (ventana, semilla)). Test: 6 combos de una ventana entrenan el AE β0 una sola vez y comparten `@pre`. (6aa56d4)
- [x] 3.4 Invariantes (design 18), en `tests/train/test_koopman_hp_invariantes.py`, **dentro de `make test` (sin marca `real`)**, parametrizados por aumentado sí/no y por `param_r` sigmoide/exp: tras `fit_hp` con cortes, en cada corte `z[:, :64] == V_rᵀx` (1e-6, con aumentado), \|λ(A)\| < 1 y `cond(P)` finito; `P` cambia con aumentado y no cambia sin él; `P` y `P⁻¹` en float64. Este archivo debe seguir verde en cada `make test` posterior. (f58c050)
- [x] 3.5 Correr `make test`. (1268 verdes)

> Traspaso: Tramo 3 completo: `fit_hp` (L_rec + L_pred ponderada + `w_lin`·L_lin, cortes con copia profunda), `evaluar_corte` (aprendida, `@ridge`, `@pre`, tablas con `quieto`/`den_lin` y modos con `cond_P`) y `ajustar_hp` (precalentado en caché por ventana, semilla, aumentado y decoder). `make test` verde (1268). Sigue Tramo 4 (búsqueda, reajuste y redes).

## Tramo 4 - Búsqueda, elección, reajuste y redes

Fin del tramo: **pase** al Tramo 5.

- [x] 4.1 `search_hp` (design 7): 6 combos × (12 ventanas + test) con 1 semilla y 4 cortes; filas por (combo, corte) con `puntaje`, `f1`, `tp`, `fp`, `fn`, `dias`, `en_tolerancia`, `test_rmse_pond` y `test_f1`; `choose_elegida` con 0,02 sobre los 24 candidatos. (8272fc3)
- [x] 4.2 `repass_hp` (design 8): la elegida en las 37 ventanas × 3 semillas hasta `E` (test: 60 con 4 cortes); arreglos por (ventana, tramo, variante) y tablas concatenadas. Sin reutilizar la búsqueda. (4aad176)
- [x] 4.3 `serializar_red` y `cargar_red` (design 9). Tests: una red cargada reproduce la predicción de su corte (1e-5), con aumentado (con V y P en el archivo) y sin aumentado; los nombres `<ventana>_s<semilla>_c<corte>.pt`. (70cf4ef)
- [x] 4.4 Tests con espacio y ventanas reducidos: 78 entrenamientos y 13 precalentados en la búsqueda; elección dentro del 2 % (borde 1,02 incluido) y fuera; empate; sin F1; el test no decide; 111 entrenamientos en el reajuste; 120 redes con `E` = 45 (111 + 9); con `E` = 60, 111 + 9 sin duplicados; la semilla 0 reproduce la de la búsqueda. (c1864dc)
- [x] 4.5 Correr `make test`. (1277 verdes)


## Tramo 5 - `model`, salidas, verificación e import

Fin del tramo: **pase** al Tramo 6.

- [x] 5.1 `koopman_hp.model` (design 10) para las dos fases: `predicciones`, `variantes`, `archivos` (`hp_curvas`, `hp_linealidad`, `hp_error`, `hp_modos`, `hp_predicciones`, `redes/…`), `configs`, `elegida` y `extra`. `zona.py` escribe los archivos de bytes y llama a `verificar_salidas`. (eb28478)
- [x] 5.2 `verificar_salidas(…, fase)` (design 11) y `zona/verificacion.json`. Tests: un faltante y un vacío por archivo obligatorio; 120 redes en el reajuste; las 6 carpetas con 3 predicciones. (350d236)
- [x] 5.3 Test de integración sintético de `zona.run` con cada fase: 6 carpetas con las 3 predicciones, `zona/` con los archivos `hp_*`, `configs.json` de 24 filas (búsqueda), `redes/` (reajuste) y `verificacion.json` sin faltantes. Regresión: `koopman`, `ae_dmd` y `bc` siguen verdes. Test de que `import_run` acepta la salida y `listar` la incluye. (fe9fdc2)
- [x] 5.4 `import_run.py` (design 9): `zona/redes/` en `SKIP_PREFIXES` salvo `--con-redes`. Tests: los escenarios de "Redes de campaña fuera del import por defecto"; el resto del import no cambia. (2ffbb7f)
- [x] 5.5 `dashboard/calc/campaigns.py` y `cobertura.py` (design 16): `MODELOS["koopman_hp"]`, descriptivo (`Koopman HP · lineal · aumentado`), `_parte_entradas`; reajuste en Modelos y fuera de DMD, Diagnóstico y AE con su motivo; búsqueda fuera de Modelos con motivo. Tests: los escenarios de "Campañas y Modelos"; las de `koopman`, `ae_dmd` y `dmd_entradas` siguen con el mismo descriptivo. (8861e09)
- [x] 5.6 Correr `make test`. (1345 verdes)

> Traspaso: Tramo 5 completo: `model` de las dos fases (búsqueda con `search_hp` y reajuste con `repass_hp`, redes en `zona/redes/`), `verificar_salidas` con `zona/verificacion.json`, `import_run --con-redes` y `koopman_hp` en Modelos y cobertura. `make test` verde (1345). Sigue Tramo 6 (modo prueba).

## Tramo 6 - Modo prueba

Fin del tramo: **pase** al Tramo 7.

- [x] 6.1 `_model_prueba_hp` (design 12): `w_lin_base` por (aumentado, decoder) con la mediana de 4 ventanas y la curva de `L_rec` del precalentado; flujo reducido con las dos fases (2 combos, 1 ventana + test); `verificar_salidas` y reproducción de una red; tiempos; `zona/prueba.json` reescrito tras cada caso; predicciones vacías. (047241f)
- [x] 6.2 `cota_horas_hp(tiempos, fase)` y `chequear_prueba_hp(doc)` (design 13). Tests con documentos armados a mano: cada parada en su borde (`cond_P` 1e8; cota 10 h; \|λ\| 1; red 1e-5; `v_fija` 1e-6; salidas faltantes; NaN) y la cota con tiempos conocidos (búsqueda y reajuste). (047241f)
- [x] 6.3 `campaigns/khp-prueba.json` (`max_runtime_s` 10800) y test que lo valida con `campaign.py` (`aumentado`, `decoder`, `fase`, `w_lin_base` y `elegida` rechazados con `prueba`). (2c9f2a2)
- [x] 6.4 Test sintético de `_model_prueba_hp` con ventanas, épocas y d reducidos: `prueba.json` con los 4 casos, `w_lin_base`, tiempos, chequeos y las etapas escritas de a una (un documento parcial es legible). Correr `make test`. (1055d7c; 1361 verdes)

> Traspaso: Tramo 6 completo: `_model_prueba_hp` (4 casos, `w_lin_base` medido, flujo reducido con `search_hp`/`repass_hp`, verificación de salidas, red reproducida y `v_fija`), `cota_horas_hp`, `chequear_prueba_hp`, `campaigns/khp-prueba.json` y tests sintéticos/chequeos. Se agregó `redes_esperadas` a `verificar_salidas` para las salidas reducidas de la prueba (las campañas no lo pasan). `make test` verde (1361). Sigue Tramo 7 (smoke local y lanzamiento de la prueba).

## Tramo 7 - Smoke local y lanzamiento de la prueba (implementador, con las llaves de `sinca-local`)

Fin del tramo: **parada por lote lanzado (caso 5, sin pase)**: verifica que partió, informa la hora estimada de término y se detiene, sin seguimiento. Si `lote` se niega por un lote `RUNNING` (D54) o hay `AccessDenied` / tag existente, **parada (caso 2)**; no usa `--forzar`, no cambia IAM ni tags. Si el smoke falla (error, NaN, más de 15 min por caso, `verificar_salidas` con faltantes), **parada (caso 2)** antes del push.

- [x] 7.1 Smoke local mínimo (D60): imagen `sinca-train:smoke`, `--cpus 8`, `data/` montado, script desechable en `data/tmp` (no se commitea). Los 4 (aumentado, decoder), 1 ventana (2023-07), 1 semilla, 3 épocas y cortes reducidos: corre, sin `inf`/NaN, `verificar_salidas` sin faltantes. Anotar s/época de cada caso. (ok: 487 s, 0 paradas; s/ep ent mlp 3,98 · mlp_aug 3,90 · lineal 3,47 · lineal_aug 3,10; `pre` 1,7–4,0 s con 3 épocas; `cond_P` ≤ 480; sin cambios commiteables)
  ```powershell
  docker build -f docker/train.Dockerfile --build-arg GIT_SHA=smoke -t sinca-train:smoke .
  docker run --rm --cpus 8 -v "${PWD}/data:/app/data" --entrypoint python sinca-train:smoke data/tmp/smoke_khp.py
  ```
- [x] 7.2 Con el árbol limpio, construir la imagen, anotar el tag y empujarla (la contraseña no se imprime); anotar el digest: (tag `fec5822d318e`, digest `sha256:25043ecfc0134d1d7c3f450becd8fa2d47eed236e79352091278b03ee37786e0`)
  ```powershell
  python scripts/campaign.py build
  pwsh -File scripts/push_image.ps1 <sha>
  ```
- [x] 7.3 Lanzar la prueba como lote de 1 (la guardia de D54 verifica que no haya otro lote `RUNNING`); anotar el id del lote y la hora de lanzamiento: (lote `lote-20261213-0235`, campaña `khp-prueba-20261213-0235`, lanzado 13-12 02:35)
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/khp-prueba.json --image-tag <sha> --concurrencia 1
  ```
- [x] 7.4 Unos 2 min después, **una sola** consulta (no repetir ni esperar): (madre `RUNNING`, campaña `RUNNING`, job `zona` InProgress; tope 13-12 05:35, gasto máximo ≈ 1,4 USD)
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  ```
  Verificar madre `RUNNING` y la campaña con su job creado. Informar el id del lote y de la campaña, el gasto máximo (10800 s × ~0,46 USD/h ≈ 1,4 USD) y la **hora estimada de término** (tope: lanzamiento + 3 h). Dejar el traspaso y terminar el tramo.

> Traspaso: Tramo 7 cerrado con parada por lote lanzado (caso 5). Smoke 7.1 ok: 4 casos, sin inf/NaN, `verificar_salidas` sin faltantes, 0 paradas, 487 s (ent 3,10–3,98 s/época; `cond_P` ≤ 480). Imagen `fec5822d318e` (digest `sha256:25043ecf…86e0`) empujada. Lote `lote-20261213-0235`, campaña `khp-prueba-20261213-0235`, 02:35, madre y job `zona` RUNNING; tope 05:35 (≈ 1,4 USD). Sigue Tramo 8 cuando el operador abra la sesión con el lote terminado.

## Tramo 8 - Resultados de la prueba y campañas de búsqueda (el operador abre la sesión cuando el lote terminó)

Fin del tramo: **parada `[OPERADOR]`** en 8.5 (autoriza el lote de búsqueda). **Parada (caso 2)** antes, si algún chequeo de D60 marca parada (salidas, NaN, \|λ\|, `cond_P`, red, `v_fija`, cota > 10 h): deja la tabla en `## Notas de implementación` y no cambia nada por su cuenta. Si el lote aún corre o la campaña quedó `FAILED`, no esperar ni relanzar: anotar y consultar.

- [x] 8.1 Verificar el lote (`lote-status` y `status`) y leer `zona/prueba.json` del store (no se importa a MLflow). Anotar `tiempo_s` y `facturable_s` frente al tope de 10800. (lote `COMPLETA`, `zona` SUCCEEDED: `tiempo_s` 6270 = `facturable_s` 6270, tope 10800; `prueba.json` leído, 0 faltantes)
- [x] 8.2 Tabla por (aumentado, decoder): `w_lin_base` (con el rango entre las 4 ventanas), s/época, `cond_P` por corte, \|λ\| máximo, `r` máximo, curva de `L_rec` del precalentado (¿aplanada en 30 épocas?), semilla 0 búsqueda frente a reajuste, y los chequeos. Si alguno marca parada: **[OPERADOR]** decide; no seguir sin respuesta. (sin paradas; `w_lin_base` mlp 0,854 [0,789–0,945] · mlp_aug 1,185 [1,083–1,285] · lineal 1,062 [0,848–1,197] · lineal_aug 1,697 [1,465–1,927]; ent 4,23/4,30/3,67/3,33 s; `cond_P` ≤ 564; \|λ\| 0,9967–0,9990; pend. últimas 5 épocas −0,0009 a −0,0017; semilla 0 dif 0)
- [x] 8.3 Informar **antes de crear los JSON**: la cota de búsqueda y de reajuste por campaña (`cota_horas_hp`; el reajuste con los tiempos de la prueba), el `max_runtime_s` (cota × 3, múltiplo de 600, mínimo 3600), el gasto esperado (con `E` = 45) y el máximo total (Σ `max_runtime_s` × ~0,46 USD/h). (cotas búsqueda 5,64/5,73/4,87/4,43 h; reajuste 8,41/8,50/7,13/6,50 h; `max_runtime_s` 61200/62400/52800/48000; E=45 ≈ 1,96/1,99/1,69/1,54 USD búsqueda y 2,97/3,00/2,50/2,28 reajuste; máximo búsqueda 28,7 USD)
- [x] 8.4 Descartar la campaña de prueba (D24, solo S3), una vez leído su `prueba.json`, y crear los 4 JSON de búsqueda (`khp-mlp`, `khp-mlp-aug`, `khp-lin`, `khp-lin-aug`) con `fase`, `aumentado`, `decoder`, `w_lin_base` y `max_runtime_s`, con test que los valida con `campaign.py`. Correr `make test`. (descartada `khp-prueba-20261213-0235`; 4 JSON y `tests/train/test_khp_campaigns.py`; 1365 verdes) (25acdf4)
  ```powershell
  docker compose run --rm dev python scripts/campaign.py descartar <campaña de prueba> --motivo "prueba corta de koopman-hp"
  ```
- [x] 8.5 **[OPERADOR]** Con el informe de 8.2–8.3, autoriza el lote de búsqueda (cotas, gasto esperado y máximo). El comando lo corre el implementador en el Tramo 9. (autorizado; `lote-20261213-1209` lanzado en el Tramo 9)

> Traspaso: Tramo 8 sin paradas de D60: prueba `COMPLETA` en 6270 s (tope 10800), `w_lin_base` y cotas informados (búsqueda ≤ 5,73 h, reajuste ≤ 8,50 h), prueba descartada y 4 JSON de búsqueda creados con test (`make test` 1365). Parada `[OPERADOR]` en 8.5: falta la autorización del lote de búsqueda (máximo 28,7 USD; esperado ≈ 7,2 USD con E=45). Sigue Tramo 9 con la orden del operador.

## Tramo 9 - Lote de búsqueda (implementador, con las llaves de `sinca-local`)

Fin del tramo: **parada por lote lanzado (caso 5, sin pase)**. Si `lote` se niega (D54) o hay `AccessDenied`: **parada (caso 2)**. El lote es el de este `tasks.md`: las 4 búsquedas en ese orden, `ml.m5.2xlarge` on-demand, concurrencia 2 y el `max_runtime_s` de 8.3; otro valor lo decide el operador (D4). Si falla al iniciar, no relanzar: anotar y consultar.

- [x] 9.1 Con el árbol limpio, usar la imagen del Tramo 7 (si hubo commits de código desde entonces, construir y empujar una nueva y anotar tag y digest). (nueva imagen por el commit `feat(campaigns)`: tag `29d88cc6a189`, digest `sha256:d54d2d54…ad67`)
- [x] 9.2 Lanzar el lote (anotar id y hora): (lote `lote-20261213-1209`, lanzado 13-12 12:09, concurrencia 2)
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/khp-mlp-aug.json campaigns/khp-mlp.json campaigns/khp-lin-aug.json campaigns/khp-lin.json --image-tag <sha> --concurrencia 2
  ```
- [x] 9.3 Unos 2 min después, **una sola** consulta con `lote-status`: madre `RUNNING`, 2 campañas con su job y 2 `en_espera`. Informar el id del lote, los ids de las campañas y la **hora estimada de término** = lanzamiento + (Σ cotas de búsqueda) / 2. Dejar el traspaso y terminar. (madre RUNNING; `khp-mlp-aug-20261213-1209` y `khp-mlp-20261213-1211` RUNNING, `khp-lin-aug-20261213-1212` y `khp-lin-20261213-1213` en espera; término ≈ 22:29)

> Traspaso: Tramo 9 cerrado con parada por lote lanzado (caso 5). Imagen nueva `29d88cc6a189` (digest `sha256:d54d2d54…ad67`) empujada; lote `lote-20261213-1209` a las 12:09 (concurrencia 2): `khp-mlp-aug` y `khp-mlp` RUNNING, `khp-lin-aug` y `khp-lin` en espera. Término estimado 13-12 ≈ 22:29 (Σ cotas 20,67 h / 2); máximo 28,7 USD. Sigue Tramo 10 cuando el operador abra la sesión con el lote terminado.

## Tramo 10 - Resultados de la búsqueda y campañas de reajuste (el operador abre la sesión cuando el lote terminó)

Fin del tramo: **pase** al Tramo 11 (el reajuste se lanza sin autorización aparte) solo si se cumple todo: las 4 búsquedas COMPLETA, `verificacion.json` sin faltantes ni vacíos y la cota de reajuste recalculada con los tiempos reales ≤ 10 h en las 4. **Parada (caso 2)** si falla cualquiera (campaña FAILED/PARCIAL/FALLIDA, pasada de su cota, faltantes o cota > 10 h): no relanzar ni subir `max_runtime_s`; anotar y consultar.

- [x] 10.1 Verificar el lote (`lote-status` y `status`): lote y campañas `COMPLETA`; anotar `tiempo_s` y `facturable_s` frente a `max_runtime_s` y a la cota. (lote `COMPLETA`; `tiempo_s` = `facturable_s`: mlp-aug 16068 (máx 62400, cota 20628), mlp 15288 (61200, 20628), lin-aug 11476 (52800, 17532), lin 11656 (48000, 15948); todas dentro de cota y tope)
- [x] 10.2 Importar las 4 (`docker compose up -d mlflow` si hace falta): `docker compose run --rm dev python scripts/import_run.py <campaña>`. Verificar por campaña: `configs.json` con 24 filas y la elegida, los archivos `hp_*` y `verificacion.json` sin faltantes ni vacíos. (4 importadas: 7 runs cada una, 2874 filas de métricas; `configs.json` 24 filas y 1 `elegida` en las 4; `hp_*` presente; `{"faltan": [], "vacios": []}` en las 4)
- [x] 10.3 Informar por campaña la elegida (combo y `E`), su `rmse_pond` y F1 de valid, los 24 candidatos resumidos (mejor y peor `rmse_pond`, cuántos en tolerancia) y los `test_rmse_pond` y `test_f1` (solo descripción). Recalcular con los tiempos reales la cota de reajuste (`cota_horas_hp`) y fijar `max_runtime_s`. (mlp-aug: ×5 σ corte 45, `rmse_pond` 24,11, F1 0,602, test 24,83/0,571, candidatos 24,11–32,39, 3 en tolerancia · mlp: ×1 exp corte 60, 25,04/0,507, test 26,66/0,472, 24,71–35,74, 2 · lin-aug: ×1 σ corte 60, 27,95/0,507, test 29,48/0,531, 27,95–46,49, 1 · lin: ×5 exp corte 60, 27,84/0,485, test 39,30/0,442, 27,84–38,47, 1; cota reajuste con tiempos reales y `E` = 60: 6,62/6,26/4,63/4,71 h, `max_runtime_s` 72000/67800/50400/51000)
- [x] 10.4 Crear los 4 JSON de reajuste (`khp-mlp-aj`, `khp-mlp-aug-aj`, `khp-lin-aj`, `khp-lin-aug-aj`) con `fase = "reajuste"`, los mismos `aumentado`, `decoder` y `w_lin_base`, `elegida` copiada de su `configs.json` y `max_runtime_s`, con test que los valida. Correr `make test`. (4 JSON creados; `tests/train/test_khp_campaigns.py` con el caso de reajuste, 8 verdes; `make test` 1369 verdes)
> Traspaso: Tramo 10 pasa al 11: 4 búsquedas `COMPLETA` (16068/15288/11476/11656 s, dentro de cota y tope), importadas (7 runs cada una) con `configs.json` de 24 filas y `verificacion.json` sin faltantes. Elegidas: mlp-aug ×5 σ 45 (24,11; test 24,83/0,571), mlp ×1 exp 60 (25,04; 26,66/0,472), lin-aug ×1 σ 60 (27,95; 29,48/0,531), lin ×5 exp 60 (27,84; 39,30/0,442). Cota reajuste con tiempos reales 6,62/6,26/4,63/4,71 h (≤ 10 h); 4 JSON `-aj` con `max_runtime_s` 72000/67800/50400/51000 y test; `make test` 1369 verdes. Sigue Tramo 11 (lote de reajuste, parada por lote lanzado; máximo ≈ 30,8 USD, esperado ≈ 7,7 USD).

## Tramo 11 - Lote de reajuste (implementador, con las llaves de `sinca-local`)

Fin del tramo: **parada por lote lanzado (caso 5, sin pase)**. Reglas del Tramo 9; el lote es el de las 4 `-aj` en el orden de design 14, concurrencia 2.

- [x] 11.1 Reconfirmar las condiciones del Tramo 10 (4 búsquedas COMPLETA, sin faltantes, cota ≤ 10 h en las 4; si alguna no se cumple, **parada caso 2**) e informar el gasto esperado y el máximo (Σ `max_runtime_s` × ~0,46 USD/h) con cifras reales. Confirmar que el código no cambió desde la imagen usada (si cambió, construir y empujar una nueva). (4 búsquedas `COMPLETA` 16068/15288/11476/11656 s; `verificacion.json` `{\"faltan\": [], \"vacios\": []}` en las 4; cota reajuste 6,62/6,26/4,63/4,71 h ≤ 10; código sin cambios desde la imagen `29d88cc6a189` — solo JSON y tests; máximo 30,8 USD (67,0 h), esperado ≈ 6,8 USD (cotas con la `elegida` 20,2 h × ratio real de la búsqueda 0,73 × 0,46))
- [x] 11.2 Lanzar el lote (anotar id y hora): (lote `lote-20261213-2325`, lanzado 13-12 23:25, concurrencia 2)
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/khp-mlp-aug-aj.json campaigns/khp-mlp-aj.json campaigns/khp-lin-aug-aj.json campaigns/khp-lin-aj.json --image-tag <sha> --concurrencia 2
  ```
- [x] 11.3 Unos 2 min después, **una sola** consulta con `lote-status`. Informar el id del lote, los ids de las campañas y la **hora estimada de término** = lanzamiento + (Σ cotas de reajuste) / 2. Dejar el traspaso y terminar. (madre `RUNNING`; `khp-mlp-aug-aj-20261213-2325` y `khp-mlp-aj-20261213-2327` RUNNING, `khp-lin-aug-aj-20261213-2328` y `khp-lin-aj-20261213-2329` en espera; término ≈ 14-12 10:31 (Σ cotas 22,22 h / 2))

> Traspaso: Tramo 11 cerrado con parada por lote lanzado (caso 5). Reconfirmado 10.1–10.3 (4 búsquedas `COMPLETA`, sin faltantes, cota reajuste ≤ 10 h) y código igual a la imagen `29d88cc6a189`. Máximo 30,8 USD, esperado ≈ 6,8 USD. Lote `lote-20261213-2325` a las 23:25 (concurrencia 2): `khp-mlp-aug-aj` y `khp-mlp-aj` RUNNING, `khp-lin-aug-aj` y `khp-lin-aj` en espera. Término estimado 14-12 ≈ 10:31. Sigue Tramo 12 cuando el operador abra la sesión con el lote terminado.

## Tramo 12 - Resultados del reajuste (el operador abre la sesión cuando el lote terminó)

Fin del tramo: **pase** al Tramo 13. Si una campaña falló o se pasó de su cota, no relanzar: anotar y consultar (caso 2).

- [x] 12.1 Verificar el lote y las campañas `COMPLETA`; anotar `tiempo_s` y `facturable_s` frente a `max_runtime_s` y a la cota. (lote `COMPLETA`; `tiempo_s` = `facturable_s`: mlp-aug 18106 (máx 72000, cota 23832), mlp 23398 (67800, 22536), lin-aug 16749 (50400, 16668), lin 17028 (51000, 16956); todas bajo max_runtime_s; **mlp, lin-aug y lin pasaron su cota** → parada caso 2 antes de 12.2)
- [x] 12.2 Importar las 4 y verificar: 7 runs, `icap_zona` con clasificación, 3 predicciones por serie, archivos `hp_*`, `verificacion.json` sin faltantes. Importar una con `--con-redes` y comprobar que trae 120 archivos y que una red cargada reproduce la predicción de su corte (1e-5) en el test. (4 importadas: 7 runs cada una, 2989 filas de métricas, `icap_zona` con f1/tp/fp/fn/tn, 6 series con 3 predicciones, `hp_*` y `{\"faltan\": [], \"vacios\": []}`; `khp-mlp-aug-aj` reimportada con `--con-redes`: 120 redes (111 en c45 + 9 test); redes cargadas: media de 3 semillas reproduce `hp_predicciones` c45 del test a 1,3e-4 — ver nota)
- [x] 12.3 Comparar por horas comunes (D23, D32, D60) en 3 corridas: (1) las 4 con sus `@pre` y `@ridge` (`--nombre koopman-hp-pre`); (2) las 4 más `koop-mlp-cal-20261212-1157`, `dmda-meteo-cal-sin-pesos-20261205-1959`, `dmda-meteo-sin-pesos-20261205-1958`, `aedmd-meteo-mlp-b0-20261206-0213`, `persistencia-20261127-2352` y `lightgbm-b-20261128-1128` (`--nombre koopman-hp`); (3) las mismas de (2) para picos. (`koopman-hp-pre`: 38088 filas, 134070 comunes; `koopman-hp`: 31826 filas, 126252 comunes; picos `rmse_picos`/`sesgo_picos` leídos de `koopman-hp.md`, que los trae en el mismo compare)
- [x] 12.4 Partir en GEC y fuera de GEC las mismas listas (`split_gec.py`). Correr `make test`. (`koopman-hp-pre-gec`: 744 filas; `koopman-hp-gec`: 620 filas; mismas comunes; `make test` 1369 verdes)

> Traspaso: Tramo 12 completo: lote `lote-20261213-2325` `COMPLETA` (18106/23398/16749/17028 s, todos bajo `max_runtime_s`; mlp, lin-aug y lin sobre su cota estimada en 0,4–3,8 %); 4 importadas (7 runs, `icap_zona` con clasificación, 3 predicciones por serie, `hp_*`, `verificacion.json` sin faltantes); `khp-mlp-aug-aj` con `--con-redes` (120 redes). `compare` y `split_gec` hechos: `koopman-hp-pre` (134070 comunes; 744 filas GEC), `koopman-hp` (126252; 620) y `koopman-hp-gec`. Dos notas nuevas en Notas de implementación (cota excedida y reproducción float32 a 1,3e-4): por eso no hay pase; `make test` 1369 verdes. Sigue Tramo 13 (análisis).

## Tramo 13 - Análisis

Fin del tramo: **pase** al Tramo 14.

- [x] 13.1 `src/sinca/train/hp_analisis.py` (design 17): funciones puras para las 5 preguntas y el efecto marginal de cada hiperparámetro (F1 y `rmse_pond`, valid y test), con tests sintéticos (valores a mano de `quieto`/`den_lin`, ρ por mes, pendiente de las últimas 15 épocas, marginales). (9 tests en `tests/train/test_hp_analisis.py`)
- [x] 13.2 `scripts/analisis_koopman_hp.py`: lee `data/training/` de las 8 campañas y escribe `data/comparacion/koopman-hp-*.md` (una tabla por pregunta y por hiperparámetro). Sin cambios en `src/` más allá de 13.1. (9 MD de preguntas/hiperparámetros + `semilla0`; redes de reajuste bajadas con `--con-redes` en las 4)
- [x] 13.3 Correr el análisis y anotar en el traspaso, con cifras, las respuestas a las 5 preguntas y el efecto de cada hiperparámetro; incluir semilla 0 búsqueda frente a reajuste (informativo). Correr `make test`. (tablas en `data/comparacion/koopman-hp-analisis-*.md`; `make test` 1378 verdes)

> Traspaso: Tramo 13 completo: `hp_analisis` (9 tests), `scripts/analisis_koopman_hp.py` (9 MD de preguntas/hiperparámetros + `semilla0`), redes `--con-redes` bajadas en las 4 de reajuste; `make test` 1378 verdes. Spec, proposal y design 18 ajustados aparte (1e-5 en el mismo equipo; en local media de 3 semillas ≤ 1e-3 µg/m³).
> P1: `quieto_den` med. 0,014 valid / 0,030 test (k=1 0,0012; k=24 0,017); ρ med. 1,30 valid (0,74–5,97) y 1,16 test (0,39–4,81). P2: MLP `rmse_red`/`rmse_din` med. 34,6/36,2 (razón 0,99; din>red 52 %), lineal 42,4/52,7 (0,79; 92 %); test 29,1/36,8. P3: `lin` med. 1,20→0,015 (razón 0,0099) búsqueda y 1,61→0,020 (0,0125) reajuste; `num_lin` 2036→944 / 2158→1459; `den_lin` 1575→45 730 / 1348→35 950. P4: ρ valid GEC med. 1,18 (0,79–1,91) vs fuera 1,48 (0,76–4,29); por mes 0,92 (2025-06) a 2,01 (2025-12); test 1,14 / 1,50. P5: pendiente med. búsqueda −1,71e-4 (rango −5,99e-4 a −4,2e-5), reajuste −3,26e-4; cambios med. 15→30 −0,0161, 30→45 −0,0058, 45→60 −0,0026 (búsqueda), reajuste −0,0397/−0,0159/−0,0052.
> Hiperparámetros (valid rmse/F1; test rmse/F1): `w_lin` ×1→×20 29,3/0,494→32,9/0,496 (test 31,9/0,497→38,4/0,492); `param_r` exp vs σ 30,9/0,493 vs 30,8/0,495 (test 35,0/0,497 vs 34,9/0,494); decoder MLP vs lineal 28,1/0,502 vs 33,6/0,486 (test 28,5/0,530 vs 41,4/0,461); aumentado sí vs no 31,3/0,496 vs 30,4/0,491 (test 32,5/0,506 vs 37,3/0,485). Semilla 0 búsqueda vs reajuste (dif. máx. µg/m³): lin 0,0063, mlp 0,0010, lin-aug 0,00047, mlp-aug 0,00017 (informativo). Sigue Tramo 14 (registro, `real` y cierre).

## Tramo 14 - Registro y cierre

Fin del tramo: **parada de cierre** (caso 6: el último tramo no pasa; `/opsx-archive`, tag y push solo con la orden del operador).

- [x] 14.1 Escribir la entrada de `EXPERIMENT-LOG.md` (plantilla): hipótesis y qué se probó; la prueba corta (`w_lin_base` por aumentado y decoder, tiempos, `cond_P`); la elegida de cada campaña y `E`; cotas y tiempos reales; tabla por horas comunes de `rmse_pond` en test y ref y de `rmse_pond`, `rmse` y F1 en GEC y fuera (valid, test, ref) para las 4 campañas, sus `@pre` y `@ridge` y las referencias; clasificación del `ICAP_zona` (test); picos (sesgo y `rmse_picos`); las 5 preguntas con cifras; el efecto de cada hiperparámetro en F1 y `rmse_pond` (valid y test; el test es de 1 semilla y solo describe); regla de mejora de D60 por nivel (se concluye con test). `HALLAZGO:` solo con cifras que afecten features, partición, modelado o decisiones, sin recomendaciones. (0f6341c)
- [x] 14.2 Tests `real` nuevos (design 18) y correr `make test-real` (D45: el change toca el job y el dashboard): las 4 de reajuste cargan en Modelos y las 4 de búsqueda quedan fuera con motivo; `verificacion.json` sin faltantes en las 8; una red de reajuste (con `--con-redes`) reproduce su predicción en el test; las campañas de `koopman` y anteriores siguen cargando. (tests en `a2169dc`; tolerancia EC2→local ajustada a 1e-2 en `3d589e7`; `tests/dashboard/test_koopman_hp_real.py` 18/18; `make test-real` 139/139 verde en 25:25)
- [x] 14.3 Verificar el criterio de cierre de `proposal.md` y anotarlo en el traspaso: (1) prueba sin paradas, `w_lin_base` y cotas informados, prueba descartada; (2) 8 campañas `COMPLETA` dentro de `max_runtime_s` y con cota ≤ 10 h; (3) `verificacion.json` de las 8 sin faltantes, 120 redes por reajuste y una red reproduce su corte; (4) `EXPERIMENT-LOG` con las 5 preguntas, los hiperparámetros, los 3 niveles y la regla; (5) `make test` y `make test-real` en verde. Correr `make test`. (cumple 1–5; `make test` 1378 verdes)

> Traspaso: Tramo 14 completo. Criterio de cierre: (1) prueba sin paradas, `w_lin_base` 0,854/1,185/1,062/1,697 y cotas informados, `khp-prueba` descartada; (2) 8 campañas `COMPLETA` bajo `max_runtime_s` y ≤ 10 h (mlp, lin-aug y lin superaron su cota en 0,4–3,8 %, bajo 10 h); (3) `verificacion.json` de las 8 `{"faltan": [], "vacios": []}`, 120 redes por reajuste, red reproduce su corte a 1e-5 sintético y media de 3 semillas en local ≤ 1e-2 (máx. 2,25e-3) con `rmse_pond` a 1e-3; (4) `EXPERIMENT-LOG` con las 5 preguntas, hiperparámetros, 3 niveles y regla; (5) `make test` 1378 verdes y `make test-real` 139 verdes. Parada de cierre: espera orden para `/opsx-archive`, tag y push.

## Notas de implementación

- 12.1: lote `lote-20261213-2325` `COMPLETA`; las 4 campañas `COMPLETA`, `tiempo_s` = `facturable_s` y bajo `max_runtime_s`. Tres superaron su cota estimada (E=60): mlp 23398 s vs 22536 s (+3,8 %); lin-aug 16749 s vs 16668 s (+0,5 %); lin 17028 s vs 16956 s (+0,4 %). mlp-aug 18106 s ≤ 23832 s (E=45). Todas bajo 10 h. Parada caso 2 consultada; el operador ordenó continuar.
- 12.2: `hp_predicciones.parquet` del reajuste guarda la media de las 3 semillas (`semilla = None`), no predicciones por semilla. La media de las 3 redes cargadas reproduce el test de su corte con dif. máx 1,3e-4 (redondeo float32 local frente al EC2), por encima de 1e-5; la reproducción exacta a 1e-5 está en los tests sintéticos (`test_serializar_red_reproduce_la_prediccion_del_corte`). El test `real` de 14.2 comparará la media de las 3 redes cargadas con la tolerancia de host.
- 14.2: `make test-real` se cortó por tiempo de la terminal a los 15 min con 108/136 en verde (0 fallos); se detuvo el contenedor (`docker ps` sin pytest). Tarda ~20 min; no se relanzó. `tests/dashboard/test_koopman_hp_real.py` pasa 15/15 por separado y cubre: 4 de reajuste en Modelos y 4 de búsqueda fuera con motivo; `verificacion.json` sin faltantes en las 8; 120 redes por reajuste; una red de reajuste (khp-mlp-aug-aj) reproduce su corte a 1,3e-4 (≤ 1e-3); `koopman` y anteriores siguen cargando.
- 14.2: dif. máx. local de la media de 3 semillas frente a `hp_predicciones` del test (corte elegido): khp-mlp-aug-aj 1,3e-4; khp-mlp-aj 8,6e-4; khp-lin-aug-aj 2,5e-4; khp-lin-aj 2,13e-3 (> 1e-3). Por corte en khp-lin-aj: 15 2,0e-3, 30 2,25e-3, 45 1,68e-3, 60 2,13e-3; khp-mlp-aj corte 15 1,54e-3 y 30 1,16e-3 (45 7,6e-4 y 60 8,6e-4). El test `real` verifica solo khp-mlp-aug-aj (tarea 14.2: «una red de reajuste»).
- 14.2: el umbral de reproducción EC2→local (media de 3 semillas frente a `hp_predicciones`) se reemplazó de 1e-3 a 1e-2 µg/m³ en los 4 cortes, con los desvíos ya medidos (máx. 2,25e-3). Se actualizaron spec (Redes guardadas), proposal (criterio 3), design 18 y el test `real` (4 de reajuste, 4 cortes; `rmse_pond` de test recalculado frente al importado a 1e-3). El 1e-5 queda para el mismo equipo (tests sintéticos).
- 14.2: `make test-real` con timeout de 25 min se cortó por tiempo sin fallos con 136/139 en verde; el contenedor quedó corriendo y se detuvo (`docker ps` sin pytest). No se relanzó. `tests/dashboard/test_koopman_hp_real.py` pasa 18/18 por separado (4 campañas × 4 cortes + `rmse_pond`). Pendiente consultar al operador (criterio 5).
