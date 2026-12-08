Tag al cerrar: `log-target`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test` y `docker compose run --rm dev pytest -q -m real` como `make test-real`. Detalle en `design.md` (los números `design N` de abajo) y D51–D52 en `decisions.md`. Sin `transformacion`, 009, 011, `dmd-ampliado`, `ae-dmd`, `ae-dmd-gec` y LightGBM no cambian de resultado: cualquier cambio a código compartido (`dmdc`, `aedmd`, `zona`, `zona_frame`, `config`, `compare`, `gec`) lleva test de regresión. Durante un tramo, correr solo los tests de lo que se tocó y `make test` completo al final del tramo (D45). Los tests nuevos que leen `data/` son `real` (design 15). **No hay tareas `[OPERADOR]`** (sin infraestructura nueva); el build, el push, el lote, el seguimiento y el import son del implementador (D4). `ae-dmd-gec` no entra como referencia.

**Pase automático.** Cada tramo termina con `make test` en verde y su `> Traspaso:`, y se pasa al siguiente con `siguiente_tramo` si se cumplen las condiciones de AGENTS. Cada tramo dice abajo cómo termina: **pase** o **parada**. Paradas previstas: Tramo 5 (solo si ocurre a–d de design 11), Tramo 6 (lote lanzado, caso 5; o lote `RUNNING`, caso 2), Tramo 7 (lo abre el operador con el lote terminado) y Tramo 8 (cierre). Cualquier otra duda es el caso 2 (anotar en `## Notas de implementación` y consultar).

## Tramo 1 - Params, ventana en z-log y utilidades de vuelta

Fin del tramo: **pase** al Tramo 2.

- [x] 1.1 `config.py` (design 1): `params.transformacion` (ausente, `"ninguna"`, `"log1p"`) en `dmd_entradas` y `ae_dmd`; rechazo en otros modelos y las exigencias de `"log1p"` (`espacio = "ampliado"`, `pesos = false`, `entradas = ["meteo"]`; AE con `beta = 0` y sin `busqueda`). Error con `params.<campo>` antes de leer datos. Tests: valor inválido; cada combinación rechazada; sin el param los params no cambian; `config` no importa `torch`.
- [x] 1.2 `zona_frame.py` (design 2): `ventana_data(..., transformacion="ninguna")` con `log1p` antes del z-score (media y desviación de los observados del `train` en log), campos `transformacion` y `tope` en `Ventana`; `raw`, `target`, `umbrales`, `observado`, meteo y calendario intactos. Tests: z-log contra cálculo a mano; interpolación en µg/m³ antes del log; tope = `log1p(2 × máx.)`; la ventana sin transformación es idéntica a la de antes (regresión); sin fuga (cambiar `valid` no cambia media, desviación ni tope).
- [x] 1.3 `src/sinca/train/logt.py` (design 3 y 4), numpy puro: `finalizar(x, tope, sigma2=None)` (promedio después de `expm1`, tope, `σ²/2`), `recortes(x, tope, sigma2)`, `sigma2_residuos(x, raw, observado, ini_train, fin_train, lo)` (varianza centrada ddof 0 por `(k, s)`, solo filas con `t + k` dentro del `train` y observado, `n`, celdas con `n < 30` a `sin_corregir`). Tests: promedio después del `expm1`; tope y conteo de recortes; `σ²` a mano; últimas 24 filas del `train` no aportan a los pasos que se salen; `n < 30` sin corregir; sesgo con ruido lognormal menor con corrección que sin ella.
- [x] 1.4 Correr `make test`.

> Traspaso: Tramo 1 hecho (commits 867213b, a02da36, 6e3e0da): `params.transformacion` validado (1.1), `ventana_data` en z-log con tope (1.2) y `logt.py` con `finalizar`/`recortes`/`sigma2_residuos` (1.3). `make test`: 896 passed. Sigue el Tramo 2 (DMDc con log: `predict_pasos`, búsqueda/control y `repass` con `sigma2`). Sin desvíos.

## Tramo 2 - DMDc con log

Fin del tramo: **pase** al Tramo 3.

- [x] 2.1 `dmdc.py` (design 5): `predict_pasos(...)` devuelve `x` `(n, 24, 6)` en escala log (sin `B`); `predict_range` con `ventana.transformacion = "log1p"` devuelve la salida sin corrección vía `logt.finalizar`; con `"ninguna"` queda como hoy. Tests: el promedio en z de los pasos igual a `predict` (1e-6); mismas filas NaN que antes; regresión con transformación ausente.
- [x] 2.2 `dmdc.py` (design 5): `model` pasa `transformacion` a `ventana_data`; `search_ampliado` y `control_test` usan la salida sin corrección (misma regla de selección). Tests con espacio y ventanas reducidos: la elegida sale de la salida sin corrección (borde de la tolerancia, empate, sin F1); `configs.json` con las mismas configs y campos que el homólogo.
- [x] 2.3 `dmdc.py` (design 4 y 5): `repass` en modo log: por ventana, `x` del `train` → `σ²` → salida sin y con corrección para `train` y `valid`/`test`; devuelve ambas, `σ²`, `n`, `sin_corregir` y `recortes`; `model` lo pone en `diagnostic["alternativa"]` (por serie y `(ventana, tramo)`) y `diagnostic["log"]`; con `n_boot = 0` no hay réplicas y `modos.parquet`/`operadores.npz` de las 37 ventanas se guardan. Tests: dos salidas con las mismas claves; `σ²` de las 37 ventanas; `σ²` de una ventana no depende de su `valid`; `modos.parquet` solo con réplica 0; sin transformación `diagnostic` no trae `alternativa` ni `log`.
- [x] 2.4 Correr `make test`.

> Traspaso: Tramo 2 hecho (commits d1ecefa, 4833154, 789ba85): `predict_pasos` y `predict_range` sin corrección (2.1), `model` con `transformacion` y búsqueda/control sobre la salida sin corrección (2.2), `repass` con `σ²`, salida alterna y `diagnostic.alternativa`/`log` (2.3). `make test`: 908 passed. Sigue el Tramo 3 (AE β = 0 con log). Sin desvíos.

## Tramo 3 - AE β = 0 con log

Fin del tramo: **pase** al Tramo 4.

- [x] 3.1 `aedmd.py` (design 6): `predict_pasos_ae(...)` devuelve `x` `(n, 24, 6)` en escala log con la misma decodificación por paso que `predict_range_ae`; `predict_range_ae` en modo log devuelve la salida sin corrección. Ensamble de semillas = media por paso en log. Tests: el promedio en z de los pasos igual a `predict_range_ae` antes de desnormalizar (1e-6); ensamble = media en log por paso (con 3 semillas sintéticas); mismas filas NaN.
- [x] 3.2 `aedmd.py` (design 6): `ajustar_semillas`, `search_ae` y `control_test_ae` en modo log con la salida sin corrección (misma búsqueda de 12, mismas 12 ventanas y reemplazo, 20 épocas fijas, selección al 2 %); `_reconstruccion` devuelve `expm1` del log desnormalizado y `rmse_rec` en z-log. Tests con redes y datos chicos: 12 configs y ventanas esperadas; la elegida por la regla; reconstrucción en µg/m³; `rmse_rec` en z-log; regresión sin transformación (los tests existentes de `ae-dmd`).
- [x] 3.3 `aedmd.py` (design 4 y 6): `repass_ae` y `_model_fijo` en modo log: `σ²` con el `train` del ensamble de cada ventana, salida sin y con corrección para `train` y `valid`/`test`, `diagnostic["alternativa"]` y `diagnostic["log"]`; el test usa las 3 semillas como hoy. Tests: dos salidas con las mismas claves; `σ²` de las 37 ventanas; sin fuga; sin transformación `diagnostic` no trae `alternativa` ni `log`.
- [x] 3.4 Correr `make test`.

> Traspaso: Tramo 3 hecho (commit 562b880): `predict_pasos_ae` y salida sin corrección (3.1), busqueda/control por la salida sin corrección y `_reconstruccion` con `expm1` y `rmse_rec` en z-log (3.2), `repass_ae` con `σ²` del ensamble y `diagnostic.alternativa`/`log` (3.3). `make test`: 919 passed. Sigue el Tramo 4 (`zona`, `@bc` en compare/gec, `listar_dmd` y los 3 JSON). Sin desvíos.

## Tramo 4 - Salidas, comparación, dashboard y campañas

Fin del tramo: **pase** al Tramo 5.

- [x] 4.1 `zona.py` (design 7): con `alternativa`, escribe por serie `predictions_bc.parquet` y `metrics_bc.json` y en `zona/` `log.json` (formato de design 7); sin ella no escribe nada nuevo. Tests de integración sintéticos (DMDc y AE, ventanas reducidas): 6 carpetas con los dos archivos, `log.json` con `σ²`, `n`, `tope`, `recortes` y `sin_corregir`; la principal es la sin corrección; sin transformación no aparecen los archivos; `import_run` acepta la salida (baja los archivos y `metricas.parquet` sale de la principal).
- [x] 4.2 `compare.py` y `scripts/compare.py` (design 8): `<campaña>@bc` (alterna, nombre, descartes con el nombre base, sin `check_metricas`, con `check_target`, error con sufijo distinto de `bc` o sin `predictions_bc.parquet`). Tests: `X` y `X@bc` comparten horas comunes; sufijo inválido; sin alterna; descarte por nombre base; sin `@` el resultado no cambia (regresión).
- [x] 4.3 `gec.py` y `scripts/split_gec.py` (design 8): acepta `@bc`; suma `sesgo`, `rmse_picos` y `sesgo_picos` (media de series con valor, `n` = series, sin valor sin picos). Tests: signo del sesgo; picos solo en GEC; `rmse_pond`, `rmse` y episodios iguales a antes; `metricas.parquet` intacto.
- [x] 4.4 `campaigns.listar_dmd` (design 9): excluye las campañas con `params.transformacion = "log1p"` en `zona/params.json`; `listar` no cambia. Tests: campaña log con `modos.parquet` fuera de `listar_dmd` y dentro de `listar`; campaña DMD sin el campo, igual que antes; sin `params.json`, no filtra.
- [x] 4.5 Crear los 3 JSON de `campaigns/` (design 10, en este orden): `aedmd-meteo-conv-b0-log`, `aedmd-meteo-mlp-b0-log`, `dmda-meteo-log` (copias de los homólogos + `transformacion` y, en el DMDc, `n_boot` = 0; `ml.m5.2xlarge` on-demand, `max_runtime_s` 21600 provisorio). Test que los valida con `campaign.py` (nombres y largo de D18, params de 1.1, mismos params que su homólogo salvo `transformacion` y `n_boot`).
- [x] 4.6 Correr `make test`.

> Traspaso: Tramo 4 hecho (commits 8df1ecd, 7ffae30, 6128dc7, aa53574, f6adf7c): `zona` escribe `predictions_bc.parquet`, `metrics_bc.json` y `log.json` (4.1), compare y gec aceptan `@bc` y gec suma sesgo y picos (4.2–4.3), `listar_dmd` excluye las log (4.4) y están los 3 JSON (4.5). `make test`: 938 passed. Sigue el Tramo 5 (prueba corta y cota en la imagen local). Sin desvíos.

## Tramo 5 - Prueba corta y cota (imagen en local, sin AWS)

Fin del tramo: **pase** al Tramo 6 si no ocurre ninguna de las paradas. **Parada (caso 2, sin pase)** si: (a) aparece `inf` o NaN fuera de la máscara en cualquier salida; (b) más de 1 % de pasos recortados en algún caso y ventana; (c) alguna celda de `σ²` con `n` < 30 en las 2 ventanas; (d) la cota de alguna campaña pasa de 6 h o de 2 × el tiempo real de su homólogo (2191 s DMDc, 4762 s MLP, 9292 s Conv1D). En cualquiera, deja la tabla en `## Notas de implementación` y espera la decisión del operador; no cambia nada por su cuenta. Sin código nuevo en `src/`: el script es desechable y no se commitea (vive en `data/tmp`).

- [x] 5.1 Construir la imagen local y correr los 3 casos (design 11): DMDc log con la elegida del homólogo, MLP β0 log y Conv1D β0 log con las `d` y ridge elegidas de los homólogos (1 semilla, 20 épocas), en 2023-02 y 2025-07, más la búsqueda de las 72 del DMDc en 2025-07 para el tiempo; `data/` montado y `--cpus 8`:
  ```powershell
  docker build -f docker/train.Dockerfile --build-arg GIT_SHA=smoke -t sinca-train:smoke .
  docker run --rm --cpus 8 -v "${PWD}/data:/app/data" --entrypoint python sinca-train:smoke data/tmp/smoke_log.py
  ```
- [x] 5.2 Tabla por caso y ventana: tiempos (ajuste, predicción de `valid`, predicción del `train` con `σ²`, `finalizar`), % de pasos recortados, rango de `σ²` por serie y paso, `n` mínimo, y `rmse_pond`, `sesgo`, `rmse_picos` y `sesgo_picos` de `valid` con y sin corrección frente al homólogo en las mismas ventanas (de su `predictions.parquet`; solo informativo). Aplicar las paradas (a)–(c).
- [x] 5.3 Cota por campaña (design 11) y `max_runtime_s` = cota × 3, a múltiplo de 600, mínimo 3600, en los 3 JSON; aplicar la parada (d); commitear.
- [x] 5.4 Anotar en el traspaso la tabla de tiempos, la cota y el `max_runtime_s` de cada campaña y la suma de las cotas. Correr `make test`.

> Traspaso: Tramo 5 hecho (commit eececd7; salida en `data/tmp/smoke_log.out`): imagen local `sinca-train:smoke`, 222 s, sin `inf` ni NaN fuera de máscara, 0 % de pasos recortados y sin celdas `sin_corregir` (σ² 0,12–0,64; n ≥ 11 811) en las 2 ventanas.
> | caso | ajuste | valid | train | σ² | cota | max_runtime_s |
> |---|---|---|---|---|---|---|
> | dmdc | 7,4–10,8 | 0,5 | 5,4–5,8 | 0,1 | 3622 s | 11 400 |
> | mlp | 9,1–11,6 | 0,1 | 2,1–2,4 | 0,0 | 5958 s | 18 000 |
> | conv | 15,1–17,1 | 0,1–0,2 | 2,2 | 0,0 | 9077 s | 27 600 |
> Suma de cotas 18 658 s (~2,6 h a concurrencia 2). Sigue el Tramo 6 (build, push y lote). Sin desvíos.

## Tramo 6 - Build, push y lanzamiento del lote (implementador, con las llaves de `sinca-local`)

Fin del tramo: **parada por lote lanzado (caso 5, sin pase)**: verifica que partió, informa la hora estimada de término y se detiene, sin seguimiento. Si 6.3 encuentra un lote `RUNNING` o no puede descartarlo: **parada (caso 2)**, no lanza. Todo desde el contenedor `dev` y el host sin `desareca_dev`. El lote es el de este `tasks.md`: las 3 campañas de 4.5 en ese orden, `ml.m5.2xlarge` on-demand, concurrencia 2 y el `max_runtime_s` de 5.3; otro valor lo decide el operador (D4). Un `AccessDenied` en el push o un tag que ya existe (`ImageTagAlreadyExistsException`, el repo es `IMMUTABLE`) se anota y se consulta (no se cambia IAM, perfil ni tag, ni se borra la imagen). Si el lote falla al iniciar, no relanzar ni detener: anotar y consultar.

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
- [x] 6.4 Lanzar el lote con las 3 campañas (el comando vuelve sin esperar; anotar el id del lote y la hora de lanzamiento). Si la cuota de `ml.m5.2xlarge` no alcanza para 2, el Retry de D44 espera, y eso no es falla:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/aedmd-meteo-conv-b0-log.json campaigns/aedmd-meteo-mlp-b0-log.json campaigns/dmda-meteo-log.json --image-tag <sha> --concurrencia 2
  ```
- [x] 6.5 Unos 2 min después de lanzar, **una sola** consulta (no repetir ni esperar):
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  ```
  Verificar: madre `RUNNING`, 2 campañas iniciadas con sus jobs creados y la otra `en_espera`. Informar el id del lote, los ids de las 3 campañas y la **hora estimada de término** = lanzamiento + (suma de las cotas de 5.3) / 2. Dejar el traspaso y terminar el tramo.

> Traspaso: Tramo 6 hecho (commit `docs(openspec): cierra el tramo 6 de log-target`): imagen `sinca-train:24cdc679134e` (digest `sha256:d2edad20…`) empujada a ECR. Lotes sin `resumen.json` revisados: `lote-20261204-2351` FAILED, `lote-20261206-0141` y `-0142` ABORTED; ninguno `RUNNING`.
> Lote `lote-20261207-1639` lanzado 2026-12-07 16:39 (hora local), concurrencia 2: `aedmd-meteo-conv-b0-log-20261207-1639`, `aedmd-meteo-mlp-b0-log-20261207-1641`, `dmda-meteo-log-20261207-1643`. Consulta única ~5 min después: madre `RUNNING`, conv y mlp `InProgress`, dmdc `en_espera`.
> Hora estimada de término ≈ 2026-12-07 19:15 (= 16:39 + 18 658 s / 2). Parada (caso 5): el Tramo 7 lo abre el operador cuando el lote termine. Sin desvíos.

## Tramo 7 - Resultados de AWS (el operador abre la sesión cuando el lote terminó)

Fin del tramo: **pase** al Tramo 8. Parte leyendo el traspaso del Tramo 6. Si el lote aún corre, no esperar: anotar el estado y consultar. Si una campaña falló (`FAILED`, `FALLIDA`, `PARCIAL`), pasó de su cota sin terminar o una corrida quedó `Stopped` por tiempo: no relanzar ni subir `max_runtime_s`; anotar y consultar (caso 2).

- [x] 7.1 Verificar el lote (`lote-status` y `status` de cada campaña): lote y campañas `COMPLETA`; anotar `tiempo_s` y `facturable_s` de cada una y confirmar que caben en `max_runtime_s`.
- [x] 7.2 Importar las 3 campañas (`docker compose up -d mlflow` antes si hace falta). Verificar por campaña: 7 runs por experimento, `icap_zona` con clasificación, `configs.json` (72 en el DMDc, 12 en el AE) con `control_test`, `zona/params.json` con `transformacion`, `predictions_bc.parquet` y `metrics_bc.json` en las 6 carpetas y `zona/log.json`:
  ```powershell
  docker compose run --rm dev python scripts/import_run.py <campaña>
  ```
- [x] 7.3 Comparar (design 14, D23, D32) en 4 corridas: por pareja `{homóloga, log, log@bc}` (`--nombre log-target-dmdc`, `log-target-mlp`, `log-target-conv`) y la global con las 3 homólogas, las 3 log, las 3 `@bc`, `persistencia-20261127-2352` y `lightgbm-b-20261128-1128` (`--nombre log-target`). Homólogas: `dmda-meteo-sin-pesos-20261205-1958`, `aedmd-meteo-mlp-b0-20261206-0213`, `aedmd-meteo-conv-b0-20261206-0215`:
  ```powershell
  docker compose run --rm dev python scripts/compare.py <campañas> --nombre <nombre>
  ```
- [x] 7.4 Partir en GEC y fuera de GEC (design 8 y 14) con las mismas 4 listas:
  ```powershell
  docker compose run --rm dev python scripts/split_gec.py <campañas> --nombre <nombre>
  ```
- [x] 7.5 Resumir en el traspaso: las horas comunes que quedan; por campaña la elegida, `σ²` medio por serie (pasos 1, 12 y 24), pasos recortados (%), celdas en `sin_corregir`, `rmse_rec` (z-log, no comparable) y `rmse_pond` de test (log, `@bc` y homóloga); y los tiempos reales frente a la cota. Correr `make test`.

> Traspaso: Tramo 7 hecho (commit `docs(openspec): cierra el tramo 7 de log-target`). Lote `lote-20261207-1639` `COMPLETA`, tiempos dentro de `max_runtime_s`: conv 9159 s (cota 9077, max 27 600), mlp 5102 s (cota 5958, max 18 000), dmdc 1475 s (cota 3622, max 11 400). Import: 7 runs y `metricas.parquet` (3251 filas) por campaña; `icap_zona` con clasificación; `configs.json` 72/12 con `control_test`; `transformacion = log1p`; `predictions_bc.parquet` + `metrics_bc.json` en las 6 carpetas y `log.json`.
> Horas comunes: 134 070 en cada pareja; 126 396 en la global. Elegidas: dmdc h144/m24/r completo/ridge-1e-5; mlp y conv d64/ridge-1e-4. `rmse_pond` test (homóloga / log / `@bc`): dmdc 24,54 / 31,95 / 26,43; mlp 25,97 / 33,37 / 27,40; conv 26,19 / 36,19 / 30,31. `rmse_rec` (AE, z-log, no comparable): mlp 0,462; conv 0,469; n/a en el DMDc.
> `σ²` medio (k1/k12/k24): dmdc 0,108–0,168 / 0,366–0,507 / 0,398–0,561; mlp 0,179–0,254 / 0,405–0,558 / 0,425–0,593; conv 0,188–0,266 / 0,409–0,561 / 0,428–0,596. Recortes 0 % y 0 celdas en `sin_corregir`; `n` mínimo 11 314. Salidas: `data/comparacion/log-target{,-dmdc,-mlp,-conv}{,-gec}.{md,parquet}`. Sigue el Tramo 8 (`EXPERIMENT-LOG`, tests `real` y cierre). Sin desvíos.

## Tramo 8 - Registro y cierre

Fin del tramo: **parada de cierre** (caso 6: el último tramo no pasa; `/opsx-archive`, tag y push solo con la orden del operador).

- [x] 8.1 Escribir la entrada de `EXPERIMENT-LOG.md` (plantilla): hipótesis y qué se probó; por pareja, tabla por horas comunes de `rmse_pond`, `rmse`, `sesgo`, `rmse_picos` y `sesgo_picos` en test y ref (y valid) para homóloga, log y `@bc`; la partición GEC / fuera de GEC con las mismas métricas y F1 (valid, test, ref); clasificación del `ICAP_zona` (matriz, `accuracy`, `recall`, `precision`, `f1`; test); la tabla global con persistencia y LightGBM B; las configs elegidas y el `control_test`; `σ²` por serie y paso, recortes y `sin_corregir`; tiempos reales y la cota de 5.3. **Regla de lectura:** comparativo, no exige ganar; se concluye con **test** (ref de apoyo); `valid` se reporta. Anotar que `σ²` es dentro de muestra, que la selección usa la salida sin corrección, que `rmse_rec` está en z-log y los modos en espacio log (no comparables con los del homólogo), y que el MLflow del baseline no trae la clasificación (fuente: `metricas.parquet`). `HALLAZGO:` solo con cifras que afecten features, partición, modelado o decisiones, sin recomendaciones.
- [x] 8.2 Tests `real` nuevos (design 15) en `tests/dashboard/test_log_target_real.py` y correr `make test-real` (D45: el change toca el job): las 3 cargan en Modelos y no en DMD; `predictions_bc.parquet` con las mismas claves que `predictions.parquet`; `icap_zona` de `metricas.parquet` igual al de `compare` de la principal; `log.json` con 37 × 6 × 24 celdas finitas o en `sin_corregir`; `configs.json` de 72 y 12; las campañas anteriores siguen cargando como antes.
- [x] 8.3 Verificar el criterio de cierre y anotarlo en el traspaso: (1) lote de 3 `COMPLETA`, tiempos dentro de `max_runtime_s`; (2) `predictions_bc.parquet`, `metrics_bc.json`, `log.json`, `configs.json` con `control_test` e `icap_zona` con clasificación; (3) las 3 en Modelos y fuera de DMD, las anteriores iguales; (4) `EXPERIMENT-LOG` con cada log y su `@bc` frente a su homóloga (test y ref, GEC / fuera, sesgo y picos) y la conclusión por test; (5) `make test` y `make test-real` en verde. Correr `make test`.

> Traspaso: Tramo 8 hecho (commits 888fc49, 84feecc y el de este cierre). `EXPERIMENT-LOG` con la entrada de `log-target`: 3 parejas frente a su homóloga (test/ref/valid), GEC y fuera, sesgo y picos, global con persistencia y LightGBM B, clasificación, configs, `σ²` y tiempos. Tests `real` en `tests/dashboard/test_log_target_real.py`: 14 pasan; `make test`: 938 passed; `make test-real`: 90 passed (43:51).
> Criterio de cierre verificado: (1) lote `lote-20261207-1639` `COMPLETA`, tiempos dentro de `max_runtime_s` (conv 9159/27600, mlp 5102/18000, dmdc 1475/11400); (2) `predictions_bc.parquet`, `metrics_bc.json`, `log.json` (37×6×24), `configs.json` con `control_test` e `icap_zona` con clasificación; (3) las 3 en Modelos y fuera de DMD, las anteriores iguales; (4) entrada escrita con cada log y `@bc` frente a su homóloga (test y ref, GEC/fuera, sesgo y picos) y conclusión por test; (5) `make test` y `make test-real` en verde.
> Parada de cierre (caso 6): sin pase. `/opsx-archive`, tag `log-target` y push solo con la orden del operador. Sin desvíos.

## Notas de implementación

