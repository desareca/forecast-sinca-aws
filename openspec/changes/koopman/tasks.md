Tag al cierre: `koopman`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test` y `docker compose run --rm dev pytest -q -m real` como `make test-real`. Detalle en `design.md` (numeración de las decisiones) y en D55–D57 de `decisions.md`. `ae_dmd`, la salida `bc`, DMD, DMDc y LightGBM no cambian de resultado: todo cambio a código compartido (`config`, `zona`, `compare`, `gec`, `campaigns`) lleva test de regresión. Durante un tramo, correr solo los tests de lo que se tocó y `make test` completo al final (D45). Los tests nuevos que leen `data/` son `real` (design 15). Un commit por tarea. El build, el push, los lotes, el import y el descarte son del implementador (D4); las paradas con `[OPERADOR]` son consultas, no infraestructura.

**Pase automático.** Cada tramo termina con `make test` en verde y su `> Traspaso:`, y pasa al siguiente con `siguiente_tramo` si se cumplen las condiciones de AGENTS. Cada tramo dice cómo termina: **pase** o **parada**. Paradas previstas: Tramo 10 (lote de la prueba lanzado, caso 5), Tramo 10b (enmienda GRU 24 h: lote de la prueba GRU lanzado, caso 5; corregida en 10c), Tramo 10c (GRU en bloques de 6 h: prueba GRU lanzada, caso 5), Tramo 11 (lo abre el operador con el lote terminado; parada si algún chequeo de D57 marca parada), Tramo 12 (lote lanzado, caso 5), Tramo 13 (lo abre el operador con el lote terminado) y Tramo 14 (cierre). Cualquier otra duda es el caso 2 (anotar en `## Notas de implementación` y consultar).

## Tramo 1 - Params y constantes

Fin del tramo: **pase** al Tramo 2.

- [x] 1.1 `config.py` (design 1): validación de `koopman` (campos, defectos, obligatorios, rechazos con `prueba`, `libre` con `neutro`), `ZONE_MODELS["koopman"]` y `KOOPMAN_MODELS`. Error con `params.<campo>` antes de leer datos. Tests: los escenarios de "Params del modelo `koopman`"; importar `config` no importa `torch`; `transformacion` rechazada.
- [x] 1.2 `koopman.py` nuevo con las constantes (`K_PASOS`, `D_KOOP`, `CONFIGS_KOOP`, `VENTANAS_PRUEBA`) y un `model(frame, params)` que por ahora levanta `NotImplementedError`; `torch` solo dentro de funciones. Test de importación sin `torch`.
- [x] 1.3 `regla_epocas(curva, minimo=10, umbral=0.01)` pura (design 11). Tests: el escenario del spec (30), mejora justo en el borde de 1 %, curva que no se aplana (`None`), curva con la época 0.
- [x] 1.4 Correr `make test`.

> Traspaso: Tramo 1 listo: `koopman` registrado y validado en `config`, módulo con constantes y `regla_epocas`, `make test` en verde (1115). Sigue el Tramo 2 (redes MLP/GRU y dinámica modal/libre). Sin desvíos.

## Tramo 2 - Redes y dinámica

Fin del tramo: **pase** al Tramo 3.

- [x] 2.1 `build_net_koopman` (design 2): MLP vía `aedmd.build_net` y GRU, con `encode`, `decode`, `net.enc[-1]` y `net.dec[0]`. Tests: formas (984 → d → 864) con `d` 64 y 128; el GRU lee la hora `t` al final; la rama de meteo no entra al decoder.
- [x] 2.2 `DinamicaModal` y `DinamicaLibre` (design 3): A densa por forward con `torch.block_diag`, `B` solo con calendario, `lambda_max`, uso de `aedmd.rollout_latente`. Tests: \|λ\| < 1 con `p` y `θ` arbitrarios (incluidos `p` = ±30); gradiente a `p` y `θ`; sin calendario no hay `B`; rollout igual a la potencia de la matriz.
- [x] 2.3 Correr `make test`.

> Traspaso: Tramo 2 listo: `build_net_koopman` (MLP/GRU, GRU lee `t` al final) y `DinamicaModal`/`DinamicaLibre` (A densa float64 inspeccionable, `B` solo con calendario, `lambda_max`, `parametros()`), `make test` en verde (1126). Sigue el Tramo 3 (precalentado). Sin desvíos.

## Tramo 3 - Precalentado

Fin del tramo: **pase** al Tramo 4.

- [x] 3.1 `calentar_ae` (design 4): AE β0 de `E0` épocas, Adam 1e-3, batch 256, y la curva de `L_rec` de valid cada 5 épocas (con época 0) cuando se pide. Tests: `L_rec` baja en datos sintéticos de bajo rango; determinismo; la curva trae los puntos esperados.
- [x] 3.2 `iniciar_modal(A_r)`: `eig`, bloques 2×2 y 1×1, P con columnas [Re v, −Im v], \|λ\| ≥ 1 → 0,999, reales ≤ 0 → 1e-3 (con conteo y \|λ\| máximo), orden por \|λ\|, `cond(P)`. Tests: `A P = P M` (1e-8) con A de autovalores conocidos; los recortes y el conteo de los escenarios del spec.
- [x] 3.3 `absorber(net, P)` y `iniciar_neutro(d)` (con `B` en 0 con calendario) y el inicio libre. Tests: la función de la red no cambia (1e-4); neutro con θ parejo en (0, π) y `r` = 0,9.
- [x] 3.4 `medir_w_lin(...)`: `L_rec⁰ / L_lin⁰` sobre los pares del train con la A del ridge, sin gradiente. Test con valores a mano.
- [x] 3.5 Correr `make test`.

> Traspaso: Tramo 3 listo: `calentar_ae` (L_rec, curva de valid con época 0), `iniciar_modal` (P/M, recortes y `cond(P)`), `absorber`/`iniciar_neutro`/`iniciar_libre` y `medir_w_lin`; `make test` en verde (1138). Sigue el Tramo 4 (pérdidas y `fit_koopman`). Sin desvíos.

## Tramo 4 - Pérdida y entrenamiento

Fin del tramo: **pase** al Tramo 5.

- [x] 4.1 Pérdidas (design 5): `L_rec`, `L_pred` por paso y `L_lin` con el denominador con gradiente, con la máscara de filas (`t+24` en el train, `x_{t+k}` y MP real finitos, calendario finito). Tests con valores a mano: `L_pred` por paso (no del promedio); `L_lin` = 0 con dinámica exacta; el gradiente llega por el numerador, el objetivo y el denominador.
- [x] 4.2 `fit_koopman`: Adam 1e-3 sobre red, dinámica y `B`, `E` épocas fijas, historial `rec`/`pred`/`lin`, curva de `rmse_pond` de valid cada 5 épocas (sin curva si no hay filas), modos al inicio y al final y `lambda_max`; modal, libre y con calendario.
- [x] 4.3 Tests de 4.2 sobre una serie sintética con dinámica lineal: las tres pérdidas bajan; determinismo por semilla (1e-6); el historial trae `E` valores y la curva los puntos 5, 10, …; modal conserva \|λ\| < 1 al terminar; libre y calendario corren; `B` cambia con calendario.
- [x] 4.4 Correr `make test`.

> Traspaso: Tramo 4 listo: `perdida_rec`/`perdida_pred`/`perdida_lin` con máscara por fila y `fit_koopman` (Adam 1e-3, historial `rec`/`pred`/`lin`, curva cada 5 épocas, modos inicio/final, modal, libre y calendario), con tests de bajada, determinismo y bordes; `make test` en verde (1147). Sigue el Tramo 5 (variantes y diagnósticos de una ventana). Sin desvíos.

## Tramo 5 - Una ventana: variantes y diagnósticos

Fin del tramo: **pase** al Tramo 6.

- [x] 5.1 `ajustar_ventana` (design 6): calentar, ridge, copia para `@pre`, modal y absorción, `fit_koopman`, ridge final; predicciones de `train` y del tramo evaluado para las 3 variantes; ensamble de 3 semillas por variante.
- [x] 5.2 Diagnósticos por semilla (design 6): tabla de linealidad, tabla de error de red y de dinámica (SSE en µg/m³ por serie) y filas de modos inicio y final, con la zona por `gec.zone_mask` de la hora de `t`.
- [x] 5.3 Tests: `ρ(k)` = 0 con dinámica exacta; corte de zona 15–16 de septiembre; `@ridge` igual al ridge calculado a mano sobre el latente final; `@pre` igual a AE β0 + ridge sin entrenar; ventana sin filas de valid (2023-01) devuelve solo `train` con valid NaN; sin fuga (cambiar datos posteriores a `t` no cambia la predicción en `t`).
- [x] 5.4 Correr `make test`.

> Traspaso: Tramo 5 listo: `ajustar_ventana` (3 variantes aprendida/ridge/pre, ensamble de semillas) y `diagnosticos` (linealidad, error en µg/m³ y modos por zona); tests de dinámica exacta, zona 15–16/09, `@ridge`, `@pre`, sin valid y sin fuga; `make test` en verde (1154). Sigue el Tramo 6 (búsqueda, reajuste y control). Sin desvíos.

## Tramo 6 - Búsqueda, reajuste y control

Fin del tramo: **pase** al Tramo 7.

- [x] 6.1 `search_koopman` (design 7): `ventanas_busqueda(3)` × `D_KOOP` × 3 semillas con `ajustar_ventana`; filas por config (`puntaje`, `f1`, `tp`, `fp`, `fn`, `dias`, `en_tolerancia`, `rmse_rec`, `lambda_max`) como `search_ae`; `choose_elegida` con 0,02 y `selection_summary`.
- [x] 6.2 `repass_koopman`: la d elegida reutiliza las 12 ventanas de la búsqueda; el resto de las valid y el test corren `ajustar_ventana` (test: todo su train, `E` épocas); arreglos por `(ventana, tramo)` para las 3 variantes y las tablas de diagnóstico concatenadas.
- [x] 6.3 `control_test_koopman`: como `control_test_ae` (misma d no reentrena; otra d, 3 semillas en test).
- [x] 6.4 Tests con espacio y ventanas reducidos: elección dentro del 2 % (borde 1,02 incluido) y fuera; empate; sin F1; las 2 configs puntúan las mismas filas; conteo de entrenamientos con la reutilización (con 12 ventanas y 3 semillas: 72 + 75 + 0 si el control es la misma d, +3 si no); `control_test` en los dos casos.
- [x] 6.5 Correr `make test`.

> Traspaso: Tramo 6 listo: `search_koopman` (72 corridas, filas como `search_ae` y artefactos por semilla), `repass_koopman` (12 ventanas reutilizadas; 75 corridas nuevas) y `control_test_koopman`; tests de selección, reutilización y control; `make test` en verde (1159). Sigue el Tramo 7 (`model` y salidas del job). Sin desvíos.

## Tramo 7 - `model` y salidas del job

Fin del tramo: **pase** al Tramo 8.

- [x] 7.1 `koopman.model(frame, params)` (design 8): arma `predicciones`, `variantes`, `archivos` (`koopman_linealidad`, `koopman_error`, `koopman_modos`, `koopman_curvas`) y `diagnostic` (`elegida`, `configs`, `control_test`, `extra` con `koopman`, `entradas`, `dim_estado`, `meteo`, `control`, `imputacion`).
- [x] 7.2 `zona.py`: escribir cada variante en `<slug>/predictions_<sfx>.parquet` y `metrics_<sfx>.json`, y los `archivos` de `diagnostic` en `zona/` (`DataFrame` a parquet, `dict` a json). Sin cambiar la salida `bc`.
- [x] 7.3 Test de integración sintético de `zona.run` (espacio y ventanas reducidos): 6 carpetas con las 3 predicciones y sus métricas, `zona/` con `params.json` (`koopman`), `configs.json` con `control_test` y los 4 archivos `koopman_*`, sin `modos.parquet`, `operadores.npz` ni `reconstruccion.parquet`. Test de regresión de `bc` (el de `log-target` existente sigue verde).
- [x] 7.4 Test de que `import_run` acepta la salida sintética de 7.3 y que `listar` la incluye. Correr `make test`.

> Traspaso: Tramo 7 listo: `koopman.model` (búsqueda, reajuste, control, variantes `@ridge`/`@pre` y 4 archivos), `zona` escribe variantes y `archivos` sin tocar `bc`; tests de integración (3 predicciones, 6 carpetas, `zona/`) e `import_run`+`listar`; `make test` en verde (1161). Sigue el Tramo 8 (compare, gec y dashboard). Sin desvíos.

## Tramo 8 - Comparación y dashboard

Fin del tramo: **pase** al Tramo 9.

- [x] 8.1 `compare.py` y `gec.py` (design 9): `ALTERNAS` con `bc`, `ridge` y `pre`; archivo deducido del sufijo; error con el sufijo y la lista; `check_metricas` solo para las no alternas. Ayuda de `scripts/compare.py` y `scripts/split_gec.py`. Tests de los escenarios de `comparacion` (leer `@ridge` y `@pre`, sufijo inválido, sin archivo, descarte por nombre base) y de `split_gec` con `@pre`.
- [x] 8.2 `dashboard/calc/campaigns.py` (design 10): `MODELOS["koopman"]`, `ENCODERS["gru"]`, descriptivo, `familia_corta` y `_parte_entradas`. Tests: el descriptivo del spec; la cobertura excluye la campaña de DMD, Diagnóstico y AE con su motivo y la deja en Modelos; las campañas de `ae_dmd` y `dmd_entradas` siguen con el mismo descriptivo.
- [x] 8.3 Regresión: `ae_dmd` con y sin `busqueda` y la salida `bc` de `dmdc` y `aedmd` no cambian (los tests existentes siguen verdes; agregar uno si falta).
- [x] 8.4 Correr `make test`.

> Traspaso: Tramo 8 listo: `compare`/`gec` aceptan `@bc`, `@ridge` y `@pre` (archivo por sufijo, error con la lista) y el dashboard describe `Koopman · GRU · meteo + calendario`, con cobertura en Modelos y fuera de DMD/Diagnóstico/AE; regresión de `ae_dmd` y `bc` verde; `make test` en verde (1166). Sigue el Tramo 9 (modo prueba). Sin desvíos.

## Tramo 9 - Modo prueba

Fin del tramo: **pase** al Tramo 10.

- [x] 9.1 `_model_prueba` (design 11), con el encoder de la campaña: etapa 1 (`E0`), etapa 2 (casos modal + precalentado, libre, neutro y calendario), `E` con la regla, `w_lin` con d 64 y 128, tiempos y reescritura de `zona/prueba.json` tras cada caso; predicciones vacías.
- [x] 9.2 `chequear_prueba(doc)` (un chequeo por parada de D57: libre \|λ\| > 1,05 o NaN, curva sin aplanar, modal peor que libre > 5 %, real negativo > 0,3; más los informativos `r` ≥ 0,995, `cond(P)` y negativos recortados; y por encoder `usar_neutro` = neutro ≤ 1,01× el precalentado, que no es parada) y `cota_horas(tiempos, E0, E)`. Tests con documentos armados a mano: cada parada en su borde (1,05 sí/no; 5 %; 0,3; 1,01×); «modal peor que libre» medido en la época `E`, con la media de las 2 ventanas y sin contar las ventanas donde la libre diverge (una sola ventana válida, ninguna: no se evalúa); `usar_neutro` por encoder con resultados distintos; y la cota con tiempos conocidos.
- [x] 9.3 `campaigns/koop-prueba-mlp.json` y `campaigns/koop-prueba-gru.json` (design 12, `max_runtime_s` 21600 cada una) y test que los valida con `campaign.py` (`encoder` obligatorio con `prueba`).
- [x] 9.4 Test sintético de `_model_prueba` con ventanas, épocas y d reducidos (por ejemplo 2 ventanas, 5 épocas, d 8 y 16): `prueba.json` de cada encoder (se corre con `mlp` y con `gru`) con `E0`, `E`, `w_lin` por d, tiempos, chequeos y las etapas escritas de a una (un documento parcial es legible). Correr `make test`.

> Traspaso: Tramo 9 listo: `_model_prueba` (etapas 1–2, `E0`/`E`, los 4 casos, `w_lin` por d, tiempos y `zona/prueba.json` tras cada caso), `chequear_prueba`/`cota_horas`, los 2 JSON de prueba y test sintético con ambos encoders; `make test` en verde (1178). Sigue el Tramo 10 (smoke, build, push y lote de prueba). Sin desvíos.

## Tramo 10 - Smoke local y lanzamiento de la prueba (implementador, con las llaves de `sinca-local`)

Fin del tramo: **parada por lote lanzado (caso 5, sin pase)**: verifica que partió, informa la hora estimada de término y se detiene, sin seguimiento. Si `lote` se niega por un lote `RUNNING` (D54) o hay `AccessDenied` / tag existente, **parada (caso 2)** y consulta; no usa `--forzar`, no cambia IAM ni tags. Si el smoke falla (error, NaN, más de 15 min por caso), **parada (caso 2)** antes del push.

- [x] 10.1 Smoke local mínimo (design 11, D57): imagen `sinca-train:smoke`, `--cpus 8`, `data/` montado, script desechable en `data/tmp` (no se commitea). Por encoder, modal + precalentado, 1 ventana (2023-07), 1 semilla, d 64, `E0` y `E` de 2–3 épocas, con y sin calendario: corre, sin `inf`/NaN, escribe las 3 predicciones y los 4 archivos `koopman_*`. Anotar tiempos por época de cada encoder.
  ```powershell
  docker build -f docker/train.Dockerfile --build-arg GIT_SHA=smoke -t sinca-train:smoke .
  docker run --rm --cpus 8 -v "${PWD}/data:/app/data" --entrypoint python sinca-train:smoke data/tmp/smoke_koopman.py
  ```
- [x] 10.2 Con el árbol limpio, construir la imagen, anotar el tag y empujarla (la contraseña no se imprime); anotar el digest:
  ```powershell
  python scripts/campaign.py build
  pwsh -File scripts/push_image.ps1 <sha>
  ```
- [x] 10.3 Lanzar la prueba como un lote de las 2 campañas en paralelo (la guardia de D54 verifica que no haya otro lote `RUNNING`); anotar el id del lote y la hora de lanzamiento:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/koop-prueba-gru.json campaigns/koop-prueba-mlp.json --image-tag <sha> --concurrencia 2
  ```
- [x] 10.4 Unos 2 min después, **una sola** consulta (no repetir ni esperar):
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  ```
  Verificar madre `RUNNING` y las 2 campañas con su job creado (si la cuota de `ml.m5.2xlarge` no alcanza para 2, el Retry de D44 espera y eso no es falla). Informar el id del lote, los ids de las 2 campañas, el gasto máximo total (2 corridas × 21600 s × ~0,46 USD/h ≈ 5,6 USD) y la **hora estimada de término** (tope: lanzamiento + 6 h, en paralelo). Dejar el traspaso y terminar el tramo.

> Traspaso: Smoke ok en `sinca-train:smoke` (`--cpus 8`: MLP ~7 s/época, GRU ~26 s/época; 1 ventana, d 64, E0 2 / E 3; 6 series × 3 predicciones y los 4 `koopman_*`, sin inf/NaN). Imagen `sinca-train:ab73f7ccc4c6` empujada (digest `sha256:ddc3c23a0755ad7b6522b9345f3874e9ba1cc1b4b07bad89888713019526e1b3`). Lote `lote-20261210-1535` lanzado 15:35 (gru-1535 y mlp-1537 `RUNNING` con job `InProgress`); tope 6 h → término estimado ~21:35; gasto máximo ~5,6 USD. Tramo cerrado por lote lanzado (caso 5); el operador abre el Tramo 11 al terminar.

## Tramo 10b - Enmienda GRU 24 h: código y nueva prueba solo de la GRU (D57, enmienda 2026-12-10) — SUPERADO por el Tramo 10c (la GRU no descarta las horas 25–144)

La GRU lee solo las últimas 24 h de MP `(n, 6, 24)`; `h` = 144, `m` y el encoder MLP no cambian. La prueba GRU del lote `lote-20261210-1535` (144 pasos, cota 28,95 h) queda obsoleta. La prueba MLP de ese lote se conserva (`E0` 30, `E` 15, `w_lin` 0,839 / 0,846, precalentado).

Fin del tramo: **parada por lote lanzado (caso 5, sin pase)**. Si el lote viejo sigue `RUNNING` y no se puede detener, o la guardia de D54 se niega: **parada (caso 2)**; no usa `--forzar`.

- [x] 10b.1 Código y tests (sin tocar el lote): `build_net_koopman("gru", …)` toma `(n, 6, 24)` (las últimas 24 h del MP, más antigua primero); la MLP y el decoder igual. Tests: formas (984 → d → 864) con `d` 64 y 128; la hora `t` al final de la secuencia de 24; estados que difieren solo en las horas 25–144 dan el mismo `encode` de la GRU; la MLP sin cambios (regresión: misma salida con semilla fija). Actualizar `cota_horas`/`_model_prueba` solo si dependían de 144 pasos. Correr los tests tocados y `make test`.
- [x] 10b.2 **[OPERADOR]** Con la prueba MLP ya terminada (o la que falte), la GRU vieja se descarta: si `koop-prueba-gru` del lote `lote-20261210-1535` sigue corriendo, el operador la detiene (o decide esperar) y confirma. El implementador solo informa su estado con `lote-status` (una consulta) y deja el comando exacto si hace falta. Resuelto por el operador (2026-12-10): el lote viejo ya estaba `COMPLETA`, no había nada que detener ni esperar.
- [x] 10b.3 Con el lote viejo terminado o detenido: importar o leer del store el `zona/prueba.json` de la MLP (no se pierde) y de la GRU vieja (solo referencia). Con el árbol limpio, `python scripts/campaign.py build`, push (`pwsh -File scripts/push_image.ps1 <sha>`), anotar tag y digest.
- [x] 10b.4 Lanzar solo la GRU como lote de 1 (la guardia de D54; no con `start`), mismo protocolo de D57 (JSON `campaigns/koop-prueba-gru.json` sin cambios: d 128, 1 semilla, 60 épocas, 4 ventanas, `max_runtime_s` 21600; si la campaña se llama igual, usar nombre con fecha nueva). Anotar id del lote y hora:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/koop-prueba-gru.json --image-tag <sha> --concurrencia 1
  ```
- [x] 10b.5 Unos 2 min después, **una sola** consulta (`lote-status <lote>`). Informar id, gasto máximo (21600 s × ~0,46 USD/h ≈ 2,8 USD) y hora estimada de término (tope: lanzamiento + 6 h).
- [x] 10b.6 Anotar en `EXPERIMENT-LOG.md` la enmienda y el porqué (cifras del motivo en D57: ridge lineal por serie, mejora < 1 % de 24 h a 144 h; pesos de LightGBM B 0,2–4 % por rezago; cota 28,95 h con 144 pasos). Commit `docs(log): enmienda GRU 24 h`.

> Traspaso: Enmienda GRU 24 h lista: `build_net_koopman("gru")` lee `(n, 6, 24)` (`PASOS_GRU`, `net.pasos`); estado y MLP igual. Tests nuevos: 24 pasos con `t` al final, horas 25–144 no cambian el `encode` de la GRU, MLP sin cambios; `make test` 1181 en verde. `prueba.json` leídos del store (MLP `E0` 30 / `E` 15 / `w_lin` 0,839-0,846 / cota 2,40 h; GRU vieja `E` 20 / cota 28,95 h). Imagen `sinca-train:8fb78b21c1c8` empujada (digest `sha256:cafa129b2fd7c70c37ac5f3ba591886d144732cf19899d393057b9d204493f85`). Lote `lote-20261210-2128` lanzado 21:28 con `koop-prueba-gru-20261210-2128` (`RUNNING`, job `InProgress`); tope 6 h → término estimado ~03:28; gasto máximo ~2,8 USD. Tramo cerrado por lote lanzado (caso 5); el operador abre el Tramo 11 al terminar.

## Tramo 10c - Corrección de la enmienda: GRU con 24 bloques de 6 h (D55, D57)

La GRU no descarta las horas 25–144: recorre las 144 h en 24 bloques de 6 h. Encoder MP: `6×144` → 24 bloques de 6 h, del más antiguo al más reciente → `24×36` (sin promediar) → Linear 36→32 por bloque (pesos compartidos) → GRU 1 capa, oculto 64, 24 pasos → último estado (64). Meteo (120 → 64), concat 128 → Linear → d y decoder sin cambios; el encoder MLP tampoco. Motivo (cifras en D57): el costo lo pone el número de pasos; parte GRU en s/época, 144 pasos de 1 h H64 59,2; 24 pasos de 1 h H64 8,0; 24 bloques de 6 h H64 5,3 (script `data/tmp/bench_gru.py`). La prueba GRU del Tramo 10b (`lote-20261210-2128`, 24 pasos de 1 h) queda solo como referencia de tiempo. La MLP conserva su prueba (`E0` 30, `E` 15, `w_lin` 0,839 / 0,846).

Fin del tramo: **parada por lote lanzado (caso 5, sin pase)**. Si el lote `lote-20261210-2128` sigue `RUNNING` y el operador no lo detiene, o la guardia de D54 se niega: **parada (caso 2)**; no usa `--forzar`.

- [x] 10c.1 Código y tests: `build_net_koopman("gru", …)` toma el MP `(n, 6, 144)` completo, invierte el tiempo (más antigua primero), lo agrupa en `(n, 24, 36)` y sigue Linear 36→32 compartida → GRU 64 (24 pasos, último estado). `PASOS_GRU`/`net.pasos` = 24 pasos (bloques de 6 h). Tests: formas (6×144 → 24×36 → 24×32 → 64 → `d` 64 y 128 → 864); orden de bloques (el último es `t−5…t`: la hora `t` cae al final del último bloque); **invertir** el test del 10b: estados que difieren solo en las horas 25–144 **sí** cambian el `encode` de la GRU; la MLP sin cambios (regresión). Actualizar `cota_horas`/`_model_prueba` solo si dependían de los pasos. Tests tocados y luego `make test`.
- [x] 10c.2 **[OPERADOR]** El lote `lote-20261210-2128` (GRU 24 pasos de 1 h) ya no sirve más que como referencia de tiempo: el operador lo deja terminar o lo detiene, y confirma. El implementador solo informa su estado con `lote-status` (una consulta); la guardia de D54 exige que no haya lote `RUNNING`. Si se detiene, leer antes el `zona/prueba.json` parcial del store (referencia de tiempo). Hecho 2026-12-10: `lote-status` dio lote y campaña `COMPLETA`, job `Completed` (`tiempo_s` = `facturable_s` = 3726); no había nada que detener.
- [x] 10c.3 Con el árbol limpio: `python scripts/campaign.py build`, push (`pwsh -File scripts/push_image.ps1 <sha>`), anotar tag y digest. Tag `739a6d928e26`, digest `sha256:82005d5742a7c14571d7477174f41a31c672f86417d985436e2e415259e66c99`.
- [x] 10c.4 Lanzar la GRU con bloques como lote de 1 (no `start`), mismo protocolo de D57: `campaigns/koop-prueba-gru.json` sin cambios (d 128, 1 semilla, 60 épocas, 4 ventanas, `max_runtime_s` 21600); si el nombre ya existe, nombre con fecha nueva. Anotar id del lote y hora: Lote `lote-20261210-2315` lanzado 2026-12-10 23:15 (`koop-prueba-gru-20261210-2315`, tag `739a6d928e26`).
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/koop-prueba-gru.json --image-tag <sha> --concurrencia 1
  ```
- [x] 10c.5 Unos 2 min después, **una sola** consulta (`lote-status <lote>`). Informar id, gasto máximo (21600 s × ~0,46 USD/h ≈ 2,8 USD) y hora estimada de término (tope: lanzamiento + 6 h). Consulta 23:17: lote `RUNNING`, `koop-prueba-gru-20261210-2315` `RUNNING` con el job `InProgress`. Tope 6 h → término estimado ~05:15; gasto máximo ~2,8 USD.
- [x] 10c.6 Anotar en `EXPERIMENT-LOG.md` la corrección de la enmienda y su porqué (las cifras de bench de D57: 59,2 / 8,0 / 5,3 s/época H64; cota 28,95 h con 144 pasos de 1 h). Commit `docs(log): GRU en bloques de 6 h`.

> Traspaso: 10c cerrado. GRU con las 144 h en 24 bloques de 6 h (Linear 36→32 por bloque, GRU H64 de 24 pasos); tests de formas, orden (`t` al final del último bloque) y horas 25–144 que sí pesan; MLP sin cambios; `make test` 1181 en verde. El lote `lote-20261210-2128` ya estaba `COMPLETA` (3726 s; nada que detener, queda de referencia). Imagen `sinca-train:739a6d928e26` empujada (digest `sha256:82005d5742a7…`). Lote `lote-20261210-2315` lanzado 23:15 (`koop-prueba-gru-20261210-2315`, `RUNNING`, job `InProgress`); tope 6 h → ~05:15; gasto máximo ~2,8 USD. Tramo cerrado por lote lanzado (caso 5); el operador abre el Tramo 11 al terminar.

## Tramo 11 - Resultados de la prueba y campañas (el operador abre la sesión cuando el lote terminó)

Corrección 2026-12-10: este tramo lee la prueba MLP del lote `lote-20261210-1535` y la prueba GRU con bloques del Tramo 10c (no la del 10b). El lote `lote-20261210-2128` solo da referencia de tiempo. Informar `E0`, `E`, `w_lin`, `usar_neutro` y la cota de la GRU con bloques, y los chequeos de D57 (también la MLP). Si la cota de la GRU ≤ 10 h y ningún chequeo marca parada: pase al Tramo 12 con las 4 campañas en un solo lote (orden de D57). Si la cota de la GRU > 10 h: **parada (caso 2)** y consulta.

Fin del tramo: **pase** al Tramo 12 solo si ningún chequeo marca parada y las 4 cotas son ≤ 10 h. **Parada (caso 2)** si alguno de los chequeos de D57 marca parada (libre, curva, modal peor, real negativo > 0,3) o si alguna cota pasa de 10 h; el neutro no es parada: se aplica su regla por encoder. En ese caso el implementador deja la tabla en `## Notas de implementación` y no cambia nada por su cuenta. Si solo las GRU pasan de 10 h, deja los 4 JSON listos y la parada es para que el operador decida sobre la GRU (achicar la búsqueda, más CPU o GPU); el Tramo 12 lanzaría solo las MLP. Si la campaña GRU llegó a su tope (`Stopped` por tiempo) y la MLP terminó, conserva lo de la MLP, lee el `prueba.json` parcial de la GRU, no relanza y consulta (caso 2). Si el lote aún corre o una campaña `FAILED`, no esperar ni relanzar: anotar y consultar.

- [x] 11.1 Verificar el lote (`lote-status` y `status` de cada campaña de prueba) y leer el `zona/prueba.json` de cada una del store (no se importan a MLflow). Anotar `tiempo_s` y `facturable_s` de cada una frente al tope de 21600. Lotes `COMPLETA`: MLP `koop-prueba-mlp-20261210-1537` 1911 s y GRU `koop-prueba-gru-20261210-2315` 3815 s (`tiempo_s` = `facturable_s`), ambos bajo 21600.
- [x] 11.2 Tabla de casos por encoder (design 11): `rmse_pond` de valid por caso y ventana, `lambda_max`, `cond(P)`, reales negativos recortados (cantidad y \|λ\| máximo), `r` pegado (≥ 0,995), tiempos y los `chequeos`. Si alguno marca parada: **[OPERADOR]** decide (opciones del operador en D57); no seguir sin respuesta. Ningún chequeo marcó parada (tabla en el traspaso).
- [x] 11.3 Informar en el traspaso, **antes de crear los JSON**: `E0` y `E` por encoder, `w_lin` por encoder y d, el `inicio` por encoder (`usar_neutro`), la cota por campaña (`cota_horas`, con calendario usando su caso), el gasto esperado (Σ cotas × ~0,46 USD/h) y el **máximo total** (Σ `max_runtime_s` × ~0,46 USD/h). `max_runtime_s` = cota × 3, a múltiplo de 600, mínimo 3600. Informado en el traspaso.
- [x] 11.4 Descartar las 2 campañas de prueba (D24, solo S3), una vez leído su `prueba.json`:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py descartar <campaña de prueba> --motivo "prueba corta de koopman"
  ```
- [x] 11.5 Crear los 4 JSON (design 12: `koop-mlp`, `koop-mlp-cal`, `koop-gru`, `koop-gru-cal`) con `epocas`, `epocas_pre`, `w_lin`, `inicio` (por encoder, igual con y sin calendario) y `max_runtime_s` medidos, y un test que los valida con `campaign.py` (nombres con fecha ≤ 40 caracteres, `params` de 1.1, `w_lin` con las claves "64" y "128"; con calendario el mismo valor que sin calendario). Correr `make test`.

> Traspaso: Tramo 11 listo: lotes `COMPLETA` y `prueba.json` leídos del store sin importarlos (MLP `koop-prueba-mlp-20261210-1537` 1911 s, GRU `koop-prueba-gru-20261210-2315` 3815 s; ambos bajo 21600); las 2 pruebas quedaron descartadas en S3 y los 4 JSON creados.
> Chequeos sin parada: MLP libre 1,0038, E 15, modal peor que libre 2,5 %, neg 0, r 0,99939, cond 397; GRU libre 1,0061, E 20, modal vs libre −7,3 %, neg 0, r 0,99964, cond 154; `usar_neutro` false en ambos (razón 1,25 / 1,22), así que `inicio` = `precalentado`.
> Valid en E (`rmse_pond`): MLP modal 2023-07 36,43 / 2024-01 7,05 / 2024-10 6,75 / 2025-04 8,81, libre 39,31 / 3,09, neutro 47,92 / 6,57, cal 40,16; GRU modal 40,52 / 4,26 / 8,44 / 8,96, libre 44,93 / 3,40, neutro 49,97 / 4,64, cal 47,84. Tiempos s/época MLP pre 0,42 / ent 2,97 / post 0,47 / cal 3,36; GRU 1,15 / 5,94 / 0,76 / 5,89.
> Medidas y cotas: MLP `E0` 30, `w_lin` 0,839 (64) / 0,846 (128), cota 2,40 h (cal 2,64) → `max_runtime_s` 26400 / 28800; GRU `E0` 35, `w_lin` 1,985 / 1,900, cota 6,65 h (cal 6,60) → 72000 / 71400. Gasto esperado 18,29 h × 0,46 ≈ 8,4 USD; máximo (Σ `max_runtime_s`) 55,17 h ≈ 25,4 USD. Todas las cotas ≤ 10 h.
> 4 JSON con test de validación; `make test` en verde (1187). Sigue el Tramo 12 (build, push y lote de las 4 campañas en el orden de D57).

## Tramo 12 - Build, push y lanzamiento del lote (implementador, con las llaves de `sinca-local`)

Fin del tramo: **parada por lote lanzado (caso 5, sin pase)**: verifica que partió, informa la hora estimada de término y se detiene, sin seguimiento. Si `lote` se niega por un lote `RUNNING` (D54) o hay `AccessDenied` / tag existente: **parada (caso 2)**; no usa `--forzar`. El lote es el de este `tasks.md`: las 4 campañas en ese orden (o solo las 2 MLP si el operador así lo decidió en el Tramo 11), `ml.m5.2xlarge` on-demand, concurrencia 2 y el `max_runtime_s` del 11.3; otro valor lo decide el operador (D4). Si el lote falla al iniciar, no relanzar ni detener: anotar y consultar.

- [x] 12.1 Con el árbol limpio (commitear lo pendiente), construir la imagen y anotar el tag: `sinca-train:e896117ace25`.
  ```powershell
  python scripts/campaign.py build
  ```
- [x] 12.2 Empujar la imagen (`<sha>` = el de 12.1) y anotar el digest: digest `sha256:a90e1dbffbaab4db9e3f46a031a59d6e45efa5559c62eda04817375d87a031bc`.
  ```powershell
  pwsh -File scripts/push_image.ps1 <sha>
  ```
- [x] 12.3 Lanzar el lote en el orden de D57 (anotar el id del lote y la hora de lanzamiento): lote `lote-20261212-1154` lanzado 2026-12-12 11:54 con `koop-gru-cal-20261212-1155`, `koop-gru-20261212-1156`, `koop-mlp-cal-20261212-1157`, `koop-mlp-20261212-1159` (tag `e896117ace25`, concurrencia 2).
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/koop-gru-cal.json campaigns/koop-gru.json campaigns/koop-mlp-cal.json campaigns/koop-mlp.json --image-tag <sha> --concurrencia 2
  ```
- [x] 12.4 Unos 2 min después, **una sola** consulta (no repetir ni esperar): consulta 11:56: lote `RUNNING`, las 2 GRU `RUNNING` con job `zona` `InProgress`, las 2 MLP `en_espera`.
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  ```
  Verificar madre `RUNNING`, 2 campañas iniciadas con sus jobs creados y las otras 2 `en_espera`. Informar el id del lote, los ids de las campañas y la **hora estimada de término** = lanzamiento + (suma de las cotas de 11.3) / 2. Dejar el traspaso y terminar el tramo.

> Traspaso: Tramo 12 cerrado por lote lanzado (caso 5). Imagen `sinca-train:e896117ace25` (digest `sha256:a90e1dbffbaab4db9e3f46a031a59d6e45efa5559c62eda04817375d87a031bc`). Lote `lote-20261212-1154` lanzado 11:54 con concurrencia 2: GRU cal y GRU `RUNNING`, las 2 MLP `en_espera`. Término estimado ≈ 11:54 + 18,29 h/2 ≈ 21:05; gasto esperado ≈ 8,4 USD. El operador abre el Tramo 13 cuando termine.

## Tramo 13 - Resultados de AWS (el operador abre la sesión cuando el lote terminó)

Fin del tramo: **pase** al Tramo 14. Parte leyendo el traspaso del Tramo 12. Si el lote aún corre, no esperar: anotar el estado y consultar. Si una campaña falló (`FAILED`, `FALLIDA`, `PARCIAL`), se pasó de su cota sin terminar o una corrida quedó `Stopped` por tiempo: no relanzar ni subir `max_runtime_s`; anotar y consultar (caso 2).

- [x] 13.1 Verificar el lote (`lote-status` y `status` de cada campaña): lote y campañas `COMPLETA`; anotar `tiempo_s` y `facturable_s` de cada una y confirmar que caben en su `max_runtime_s`. Lote `COMPLETA`, las 4 `SUCCEEDED`: gru-cal 21952 s / 71400, gru 24973 s / 72000, mlp-cal 9856 s / 28800, mlp 9522 s / 26400 (`tiempo_s` = `facturable_s`).
- [x] 13.2 Importar las campañas (`docker compose up -d mlflow` antes si hace falta). Verificar por campaña: 7 runs por experimento, `icap_zona` con clasificación, `configs.json` de 2 con `control_test`, `params.json` con `koopman`, los 4 archivos `koopman_*`, las 3 predicciones por serie y sin `modos.parquet`. Las 4 importadas (7 runs cada una); verificado lo demás en las 4.
  ```powershell
  docker compose run --rm dev python scripts/import_run.py <campaña>
  ```
- [x] 13.3 Comparar (design 14, D23, D32), una corrida por nivel: (1) las campañas con sus `@pre` (`--nombre koopman-pre`); (2) las campañas más `persistencia-20261127-2352`, `lightgbm-b-20261128-1128`, `dmda-meteo-sin-pesos-20261205-1958`, `dmda-meteo-cal-sin-pesos-20261205-1959` y `aedmd-meteo-mlp-b0-20261206-0213` (`--nombre koopman`). Hechas las 2 (25392 filas / 134070 comunes, y 28652 / 126252).
- [x] 13.4 Partir en GEC y fuera de GEC con las mismas dos listas. Hechas: `koopman-pre-gec` (496 filas) y `koopman-gec` (558 filas), mismas comunes.
- [x] 13.5 Resumir en el traspaso: las horas comunes que quedan; por campaña la elegida (d), `lambda_max`, `w_lin`, `rmse_pond` y F1 de test, y `rmse_pond` y F1 de `@pre`; los tiempos reales frente a la cota. Agregar ρ(k) (k = 1, 6, 12, 24; test; GEC y fuera) y los modos al inicio y al final, resumidos con pandas desde `koopman_linealidad` y `koopman_modos`. Correr `make test`. Hecho; `make test` en verde (1187).

> Traspaso: Tramo 13 listo. Lote `lote-20261212-1154` `COMPLETA`; tiempos reales 6,10 / 6,94 / 2,74 / 2,65 h (cota medida 6,60 / 6,65 / 2,64 / 2,40) — hasta 4 % sobre la cota, muy por debajo de `max_runtime_s` (19,8 / 20 / 8 / 7,3 h). Las 4 importadas: 7 runs, `icap_zona` con clasificación, `configs.json` con `control_test`, `params.json` con `koopman`, 4 archivos `koopman_*`, 3 predicciones por serie, sin `modos.parquet`.
> Común: 126252 horas en `koopman` (con referencias) y 134070 en `koopman-pre`; `split_gec` con 558 / 496 filas.
> Por campaña (test): gru-cal d 64, \|λ\| 0,99935, `w_lin` 1,985/1,900 → `rmse_pond` 26,41, F1 0,581 (@pre 28,36 / 0,632); gru d 128, \|λ\| 0,99944, 28,89 / 0,542 (@pre 28,33 / 0,615); mlp-cal d 128, \|λ\| 0,99919, `w_lin` 0,839/0,846, 27,35 / 0,667 (@pre 25,13 / 0,676); mlp d 128, \|λ\| 0,99932, 27,96 / 0,571 (@pre 25,19 / 0,706). El `@pre` gana a la aprendida en las 2 MLP y pierde en las 2 GRU.
> ρ(k) aprendida (test, k 1/6/12/24): GEC gru-cal 1,11/0,90/0,86/1,11, gru 1,24/1,15/1,05/1,06, mlp-cal 1,09/0,82/0,80/0,95, mlp 1,14/0,85/0,86/0,95; fuera gru-cal 1,02/0,78/0,77/1,40, gru 1,19/1,23/1,38/1,66, mlp-cal 1,53/1,48/1,74/2,43, mlp 1,73/1,59/1,92/2,59. Modos (d elegida, `r` máximo medio/peor inicio→final): gru-cal 0,9994/0,9996 ambos, gru 0,9995/0,9997 ambos, mlp-cal 0,9992/0,9995 ambos, mlp 0,9993/0,9996 ambos.
> Sigue el Tramo 14 (registro y cierre). Sin desvíos; `make test` en verde (1187).

## Tramo 14 - Registro y cierre

Fin del tramo: **parada de cierre** (caso 6: el último tramo no pasa; `/opsx-archive`, tag y push solo con la orden del operador).

- [x] 14.1 Escribir la entrada de `EXPERIMENT-LOG.md` (plantilla): hipótesis y qué se probó; `E0`, `E`, `w_lin` y la tabla de la prueba corta (D57); tabla por horas comunes de `rmse_pond` en test y ref y de `rmse_pond`, `rmse` y F1 en GEC y fuera de GEC (valid, test, ref) para las 4 campañas, sus `@pre` y las referencias; clasificación del `ICAP_zona` (matriz, `accuracy`, `recall`, `precision`, `f1`; test); sesgo y `rmse_picos` en picos contra DMDc y LightGBM B; ρ(k) y modos; la elegida de cada campaña, `control_test`, tiempos reales y la cota. Aplicar la regla de mejora de D57 por nivel y concluir con test (valid solo se reporta). Anotar que el espacio latente no se compara con los modos del DMDc y que el MLflow del baseline no trae la clasificación (fuente: `metricas.parquet`). `HALLAZGO:` solo con cifras que afecten features, partición, modelado o decisiones, sin recomendaciones.
- [x] 14.2 Tests `real` nuevos (design 15) en `tests/dashboard/test_koopman_real.py` y correr `make test-real` (D45: el change toca el job y el dashboard): las 4 cargan en Modelos y quedan fuera de DMD, Diagnóstico y AE; `configs.json` de 2 con `control_test`; `koopman_linealidad` cubre las 36 valid y el test; `@ridge` y `@pre` por serie; `compare` acepta las variantes; las campañas de `ae-dmd`, `ae-dmd-gec`, `dmd-ampliado` y 011 siguen cargando.
- [x] 14.3 Verificar el criterio de cierre de `proposal.md` y anotarlo en el traspaso: (1) prueba hecha, `E`, `E0`, `w_lin` y cotas informados, prueba descartada; (2) lote de las campañas acordadas `COMPLETA`, tiempos dentro de `max_runtime_s`; (3) `configs.json`, archivos `koopman_*`, variantes e `icap_zona` con clasificación; (4) cargan en Modelos y fuera de DMD, Diagnóstico y AE, las anteriores iguales; (5) `EXPERIMENT-LOG` con los 3 niveles y la regla de mejora; (6) `make test` y `make test-real` en verde. Correr `make test`.

> Traspaso: Tramo 14 cerrado (parada de cierre). `EXPERIMENT-LOG` con la prueba corta (E0 30/35, E 15/20, w_lin 0,839-0,846 / 1,985-1,900, cotas 2,40-6,65 h), global 126 252 y `@pre` 134 070 horas comunes, GEC/fuera, clasificación, picos, ρ(k), modos, elegida, `control_test` y tiempos. Regla D57 en los 3 niveles: ninguna campaña mejora en test (nivel 1: 3 de 4 peor que `@pre`; nivel 2: mejor F1 0,67 contra 0,70 del AE y rmse_pond 26,36 contra 24,68 del DMDc; nivel 3: picos peor que DMDc y LightGBM B). `valid` solo se reporta.
> Criterio de cierre verificado: (1) prueba corta hecha y descartada, medidas informadas; (2) lote `lote-20261212-1154` `COMPLETA`, 4 campañas dentro de `max_runtime_s` (21 952/24 973/9 856/9 522 s frente a 71 400/72 000/28 800/26 400); (3) `configs.json` de 2 con `control_test`, los 4 `koopman_*`, `@ridge`/`@pre` en las 6 series e `icap_zona` con clasificación; (4) tests reales: en Modelos y fuera de DMD/Diagnóstico/AE, las anteriores iguales; (5) log con los 3 niveles y la regla; (6) `make test` 1187 y `make test-real` 121 en verde.
> Siguiente: `/opsx-archive koopman`, tag `koopman` y push solo con la orden del operador. Sin desvíos.

## Notas de implementación

- 14.2: `koopman_linealidad` cubre 35 de las 36 ventanas valid; 2023-01 no tiene filas evaluables en valid (ya previsto en el spec), así que el test real fija esas 35 más el test.
