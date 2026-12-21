Tag al cierre: `calibracion-offline`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test` y `docker compose run --rm dev pytest -q -m real` como `make test-real`. Detalle en `design.md` (numeración de los puntos) y en D67 de `decisions.md`. Todo es local: sin S3, AWS, job ni dashboard. No tocar `calibracion.py` ni los ajustes (se reutilizan); de `compare.py` solo se tocan las 3 líneas de `ALTERNAS` (tarea 1.2). Un commit por tarea. Durante un tramo, correr solo los tests de lo que se tocó y `make test` completo al final.

**Pase automático.** Cada tramo termina con `make test` en verde y su `> Traspaso:`, y pasa al siguiente con `siguiente_tramo` si se cumplen las condiciones de AGENTS. Las cifras de las corridas van en el `> Traspaso:` (una línea); a `## Notas de implementación` solo va un desvío o un `HALLAZGO:`. Paradas previstas: Tramo 5 (cierre, caso 6). **Parada (caso 2)** si la reconstrucción de una DMD/DMDc no reproduce su predicción guardada (≤ 1e-3 µg/m³), si `a`, `b` o `n` de V0 de `dmda-meteo-cal-sin-pesos` difieren de `cal-dmdc/zona/calibracion.json` (1e-6), si un `ρ` de control difiere de `rho-dmdc.parquet`, o si una campaña pasa de ~1 h. No hay tareas `[OPERADOR]`: todo corre en local.

## Tramo 1 — Núcleo puro y sufijos

Fin del tramo: **pase** al Tramo 2.

- [x] 1.1 `src/sinca/train/calibracion_offline.py` (numpy y pandas, sin `torch`): ajustar y aplicar V0 y V2+V4+V1 por (ventana, serie) con `calibracion.ajustar`/`aplicar` y `ajustar_v241`/`aplicar_v241` (design 2), `max(0, ·)` en las dos, `n` de filas finitas. Tests: identidad `(0,1)` y `(0,1,0)`; recorte a 0; filas NaN fuera del ajuste; sin GEC da `(0,1,0)`; mismos valores que llamar a `calibracion.py` a mano.
- [x] 1.2 `compare.ALTERNAS` suma `v0`, `x5v0` y `x5v241` (design 4; única edición a `compare.py`). Tests: `<campaña>@v0` y `@x5v241` cargan con `compare.load_campaign` en una campaña sintética con métricas al vuelo; regresión de `split_alterna` y `ALTERNAS` anteriores (`bc`, `ridge`, `pre`, `v241`, `x5`) y del mensaje de sufijo inválido.
- [x] 1.3 Lectura de filas de bloques de `hp_predicciones.parquet` (`tramo = bloques`, `semilla = −1`, corte final, `variante = aprendida`, por `combo` o nulo) con filtro de pyarrow, alineadas con `target`, `x_t`, `mask_gec` y `umbrales` de la ventana; filas NaN descartadas (design 3). Test sintético con AE (`combo` nulo) y Koopman (`x1`/`x5`).
- [x] 1.4 Escritura de alternas y JSON (design 4): por serie `predictions_<v>.parquet` con las claves y el `y_true` de la base; `zona/calibracion_v0.json` y `calibracion_v241.json` (`combo` solo en Koopman). Test: mismas claves que la base y JSON con una fila por ventana y serie; con `(0,1,0)` la alterna es igual a la base.
- [x] 1.5 Test de reimport (design 8): `import_run.fetch` con un almacén falso sobre una copia con archivos calibrados los deja intactos y sobrescribe solo lo del job. Correr `make test`.

> Traspaso: Tramo 1 listo (núcleo V0/V2+V4+V1, lectura de bloques, alternas y JSON, `ALTERNAS` con v0/x5v0/x5v241, test de reimport); `make test` 1825 passed. Sigue Tramo 2 (script etapa `hp`). Sin desvíos.

## Tramo 2 — AE y Koopman: script y corrida

Fin del tramo: **pase** al Tramo 3.

- [x] 2.1 `scripts/calibracion_offline.py` (design 7), etapa `hp`: resuelve las 5 `rl-*` (carpeta más nueva no descartada), arma las ventanas con `zona_frame` y llama al núcleo del Tramo 1; `--campana <nombre>` opcional; escribe solo sus archivos. Test de integración sintético (una campaña AE y una Koopman mínimas, 2 ventanas): salidas esperadas, `@x5v0` y `@x5v241` solo en Koopman y dos corridas iguales.
- [x] 2.2 Corrida real de las 5 (local, Docker): `docker compose run --rm dev python scripts/calibracion_offline.py --campana rl-ae-mlp` y las otras 4. Anotar en el traspaso tiempo y tamaño de lo escrito.
- [x] 2.3 Tests `real` nuevos (marca `real`; `tests/train/test_calibracion_offline_real.py`), solo lectura de las 5: cada alterna carga con `compare.load_campaign` (`@v0`, `@v241`; `@x5v0`, `@x5v241` en las 2 Koopman), con las mismas claves y `y_true` que su base; JSON con 37 ventanas × 6 series (× 2 combos en Koopman); `a ≤ 0` y `b ≥ 1` en V2+V4+V1; sin valores negativos ni NaN.
- [x] 2.4 Correr `make test`.

> Traspaso: Tramo 2 listo: script etapa `hp` con `--campana`, corrida real de las 5 (`rl-ae-*` 47-97 s y 5,7 MB cada una; `rl-khp-*` 107-112 s y 11,5 MB cada una) y tests `real` de las 5 (10 passed). `make test` 1828 passed. Sigue Tramo 3 (DMD/DMDc). Sin desvíos.

## Tramo 3 — DMD/DMDc: reconstrucción, verificación y calibración

Fin del tramo: **pase** al Tramo 4. **Parada (caso 2)** en las condiciones de la cabecera.

- [x] 3.1 Resolución de las 10 DMD/DMDc (design 1; descartadas fuera) y predicción del train por ventana desde `operadores.npz`, según `campaign.json.modelo`: `dmd` → `dmd.predict_range(ventana, K, U, h, ini, fin)`; `dmd_entradas` → `dmdc.predict_range` (`transformacion`, `meteo_test`; design 3). Test sintético de cada ruta: operadores conocidos dan la predicción de `dmd.predict` / `dmdc.predict`.
- [x] 3.2 Puerta de verificación: la predicción reconstruida de `valid` y `test` reproduce `predictions.parquet` (≤ 1e-3 µg/m³); si no, la campaña queda sin calibrar y se reporta. Test con una campaña sintética que cumple y otra alterada que falla.
- [x] 3.3 Etapa `dmd` del script: ajusta con el train y escribe las alternas `@v0` y `@v241` y los JSON (`ajuste = "dmdc"`, sin `combo`). Test de integración sintético.
- [x] 3.4 Corrida real de las 10 (local), una por una (`--campana`). Control: `a`, `b` y `n` de V0 de `dmda-meteo-cal-sin-pesos` contra `cal-dmdc/zona/calibracion.json`, por ventana y serie, tolerancia 1e-6 (`n` exacto). Si una campaña no reproduce su predicción (3.2), parada (caso 2).
- [x] 3.5 Tests `real` de las DMD/DMDc que quedaron calibradas (mismo contrato que 2.3). Correr `make test`.

> Traspaso: Tramo 3 listo: las 10 DMD/DMDc pasan la puerta de reconstrucción y quedan calibradas (`@v0`, `@v241`, JSON `ajuste = "dmdc"`); corrida real 94-211 s y 5,4-6,4 MB por campaña; control V0 de `dmda-meteo-cal-sin-pesos` contra `cal-dmdc` en 222 filas: `a`/`b` dif 0 y `n` exacto; tests `real` 31 passed y `make test` 1842 passed. Sigue Tramo 4 (ρ y tabla). Sin desvíos.

## Tramo 4 — ρ y tabla de comparación

Fin del tramo: **pase** al Tramo 5.

- [x] 4.1 ρ (design 5): `rho-dmd-offline.parquet` de las DMD/DMDc incluidas, con `medir_tramo` de `scripts/rho_dmdc.py` y las columnas de `rho-dmdc.parquet`. Test sintético de columnas y de la carga por ruta.
- [x] 4.2 Corrida real de ρ y control: las filas de `dmda-meteo-cal-sin-pesos` y `dmda-meteo-sin-pesos` igualan las de `rho-dmdc.parquet`. Test `real` del control.
- [x] 4.3 Tabla (design 6): `calibracion-offline.parquet` y `.md` con `compare.build` sobre `[base, base@v0, base@v241]` por modelo y horas comunes de las tres versiones. Test sintético: 3 modelos, columnas, `sin` igual a `compare` de la base y sin texto de recomendación.
- [x] 4.4 Corrida real de la tabla; verificar 17 filas (incluidos `rl-khp-modal@x5` y `rl-khp-ridge@x5`) y que las cifras del `md` salen del `parquet`. Si una DMD quedó sin calibrar (3.2), su fila lleva las cifras de `sin` y las otras vacías.
- [x] 4.5 Correr `make test`.

> Traspaso: Tramo 4 listo: `rho-dmd-offline.parquet` 10 campañas/5698 filas, corrida 403 s, control 1120 filas igual a `rho-dmdc`; tabla `calibracion-offline.*` 17 filas (47 s, incluye `rl-khp-modal@x5` y `rl-khp-ridge@x5`), md sale del parquet. `make test` 1847 passed. Sigue Tramo 5 (registro y cierre). Sin desvíos.

## Tramo 5 — Registro y cierre

Fin del tramo: **parada de cierre** (caso 6: `/opsx-archive`, tag y push solo con la orden del operador).

- [x] 5.1 Entrada `calibracion-offline` en `EXPERIMENT-LOG.md`: modelos, archivos escritos y tamaños, tiempos de corrida, resultados de los controles (reconstrucción, `a`/`b`/`n` de V0 contra `cal-dmdc`, ρ) y la tabla pegada como cifras, sin lectura ni recomendaciones. `HALLAZGO:` solo con cifras.
- [x] 5.2 Test `real` de reimport: `import_run.fetch` con un almacén falso sobre una copia temporal de una campaña real calibrada deja intactos los archivos calibrados (sin tocar S3 ni `data/training`). Correr `make test-real` completo.
- [x] 5.3 Verificar el criterio de cierre de `proposal.md` punto por punto y anotarlo en el traspaso. Correr `make test`.

> Traspaso: Tramo 5 listo: 5.1 log con modelos, tamaños, tiempos, controles y tabla en cifras; 5.2 test `real` de reimport sobre copia de `dmda-meteo-cal-sin-pesos` (calibrados intactos); `make test-real` 280 passed, 0 failed, 47:25; `make test` 1847 passed, 7:31. Criterio de cierre: 1) regresión `compare` (solo 3 líneas de `ALTERNAS`) y `calibracion.py` intacto, identidad ok; 2) 17 modelos en 15 carpetas con alternas y JSON y mismas filas que la base; 3) 10/10 reconstrucción ≤1e-3 µg/m³, control V0 222 filas `a`/`b` dif 0 y `n` exacto; 4) ρ 10 campañas/5698 filas, control 1120 filas iguales; 5) tabla 17 filas sin recomendación; 6) reimport real no pisa calibrados; 7) `make test` y `make test-real` en verde. Parada de cierre: espera orden del operador para `/opsx-archive`, tag `calibracion-offline` y push.

## Notas de implementación
