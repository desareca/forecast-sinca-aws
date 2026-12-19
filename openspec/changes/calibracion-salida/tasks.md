Tag al cierre: `calibracion-salida`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test` y `docker compose run --rm dev pytest -q -m real` como `make test-real`. Detalle en `design.md` (numeración de los puntos) y en D65 de `decisions.md`. DMDc, AE, `koopman_hp` y el dashboard no cambian de resultado sin `params.calibracion`: todo cambio a código compartido (`config`, `aedmd`, `dmdc`, `koopman_hp`, `campaigns`) lleva test de regresión con los defaults. Durante un tramo, correr solo los tests de lo que se tocó y `make test` completo al final (D45). Un commit por tarea. El build, el push, los lotes y el import son del implementador (D4); las paradas son consultas. Sin `terraform apply`. Los lotes se lanzan con timeout de ~20 min, sin `--forzar`, y con una sola consulta `lote-status` a los ~2 min.

**Pase automático.** Cada tramo termina con `make test` en verde y su `> Traspaso:`, y pasa al siguiente con `siguiente_tramo` si se cumplen las condiciones de AGENTS. Paradas previstas: Tramo 4 (lote del Grupo 1 lanzado, caso 5; antes, consulta `[OPERADOR]` por jobs, cotas y gasto), Tramo 5 (el operador decide si va el Grupo 2), Tramo 8 (lote del Grupo 2 lanzado, caso 5) y Tramo 10 (cierre). Los Tramos 5 y 9 los abre el operador cuando el lote terminó; **parada (caso 2)** solo si una campaña queda `FAILED` o se pasa de su `max_runtime_s`: no relanzar ni subir el tope; anotar y consultar. Pasarse de la cota estimada se anota y sigue. **Si el operador decide no correr el Grupo 2**, los Tramos 6 a 9 se marcan "no corre (decisión del operador)" y se pasa al Tramo 10. Cualquier otra duda es el caso 2 (anotar en `## Notas de implementación` y consultar).

## Tramo 1 — Módulo de calibración y params

Fin del tramo: **pase** al Tramo 2.

- [x] 1.1 `src/sinca/train/calibracion.py` (design 1, puro, sin `torch`): `pesos`, `ajustar`, `aplicar`, `actualizar`. Tests del spec "Fórmula de calibración" y "Actualización suave y acotada": igual a `lstsq` con pesos √w (1e-9), salida ≥ 0, caso degenerado `(0, 1)`, filas no finitas ignoradas, épocas 1 a 3 en identidad, `b` en [0,5; 2].
- [x] 1.2 `bloques(ventana, h)` (design 2): bloques de 2 semanas por ciclo de 14 (`i % 14` ∈ {6, 7}), máscara de pares de entrenamiento (sin cruce con `[t−h+1, t+24]`), rangos de calibración y registro por ventana (% de pares perdidos, filas de calibración, días con episodio por serie en los bloques). Tests de "Bloques apartados" con una ventana sintética: fracción de bloques ~14 %, ningún par cruza, filas de calibración solo en bloques, registro igual al calculado a mano.
- [x] 1.3 `config.py` (design 3): `params.calibracion` (`modo`, `alpha`, `control`) en `dmd_entradas`, `ae_dmd` y `koopman_hp`, y `config_fija` en `ae_dmd`; rechazos con `params.calibracion` antes de leer datos (incluido `log1p`); `torch` sigue sin importarse. Tests de "Param `calibracion`".
- [x] 1.4 Regresión (design 12): sin `calibracion`, `config` valida igual que antes y los tests existentes de los tres modelos pasan sin cambios. Correr `make test`.

> Traspaso: Tramo 1 listo: `calibracion.py` con `pesos`, `ajustar`, `aplicar`, `actualizar` y `bloques` (mascaras, rangos y registro); `config.py` valida `params.calibracion` en `dmd_entradas`, `ae_dmd` y `koopman_hp`, rechaza `log1p` y valida `config_fija` en AE GEC; `torch` no se importa. Tests nuevos de formula, bloques y param; regresion sin `calibracion` en verde (1586 passed). Sigue el Tramo 2 (Grupo 1 en DMDc y AE). Sin desvios.

## Tramo 2 — Grupo 1 en DMDc y AE

Fin del tramo: **pase** al Tramo 3.

- [x] 2.1 `dmd_entradas` con `calibracion = {modo: final}` (design 4): `a`, `b` por serie con la predicción del tramo train de la config elegida de cada ventana; predicción calibrada como salida y la sin calibrar por `alternativa`; `calibracion.json`. Tests sintéticos: `a`, `b` finitos por ventana y serie; la calibrada difiere de la otra donde `b ≠ 1`; sin `calibracion`, igual que antes.
- [x] 2.2 `ae_dmd` GEC con `config_fija` (design 3): `search_ae_gec` recibe solo esa config; `elegida` = `config_fija`; el control de test usa la misma. Test: con `config_fija` la búsqueda entrena solo ese `d` y la red de una ventana iguala la que daría esa config en la búsqueda completa (semilla fija).
- [x] 2.3 `ae_dmd` GEC Grupo 1 (design 5): `train_pairs` sin los pares de los bloques (búsqueda, reajuste y test), entrenamiento y parada sin cambios, `a`, `b` por ajuste con la red final sobre los bloques en `_predice_ajustes`, ensamble de las salidas calibradas, `alternativa` sin calibrar, `a`, `b` y registro de bloques en `calibracion.json` y `a`, `b` en la meta de la red guardada. Tests: sin fuga, `a`, `b` guardados y recargados, sin `calibracion` idéntico a antes.
- [x] 2.4 `verificar_salidas` exige `calibracion.json` solo con `calibracion` (design 9). Test de salidas con y sin el param. Correr `make test`.

> Traspaso: Tramo 2 listo: DMDc calibra al final con todo el train (`alternativa` sin calibrar y `calibracion.json`); AE GEC acepta `config_fija`, aparta los bloques y calibra cada ajuste en `_predice_ajustes` con `alternativa`, `calibracion.json`, registro de bloques y `a`, `b` en la meta de la red. `verificar_salidas` exige `zona/calibracion.json` solo con `calibracion`. `make test` en verde (1593 passed). Sigue el Tramo 3 (Grupo 1 en Koopman).

## Tramo 3 — Grupo 1 en Koopman

Fin del tramo: **pase** al Tramo 4.

- [x] 3.1 `koopman_hp`, pares sin bloques (design 2 y 5): el ajuste (`ajustar_hp`, precalentado incluido) usa solo los pares fuera de los bloques; sin `calibracion` no cambia nada. Test de regresión con los defaults (red, historial y búsqueda sintética idénticos) y test de que el ajuste no ve los bloques.
- [x] 3.2 Calibración por corte (design 5): en cada corte, con la red y la dinámica del corte, predecir los bloques (`predecir_filas_hp`), `ajustar`, `aplicar` y guardar `a`, `b` por (ventana, semilla, corte, serie); variante sin calibrar en `hp_predicciones`. Tests: valor a mano en una red sintética; la variante calibrada difiere de la otra; `a`, `b` finitos.
- [x] 3.3 Salidas de `koopman_hp` (design 5 y 9): `calibracion.json`, `a` y `b` en la meta de `serializar_red` (y `cargar_red` los devuelve), `verificar_salidas` y `configs.json`. Test de integración sintético de `zona.run` con `fase = busqueda`, `calibracion` final, un combo y un corte: carpetas, `calibracion.json`, redes y `verificacion.json` sin faltantes; sin `calibracion`, las salidas no cambian.
- [x] 3.4 `cota_horas_hp` considera la predicción de bloques y la variante extra (sumar al tiempo de corte). Test: sin `calibracion` da lo mismo que antes. Correr `make test`.

> Traspaso: Tramo 3 listo: `koopman_hp` aparta los bloques en precalentado/ajuste, calibra la salida de cada corte (variante sin calibrar `sin_calibrar` en `hp_predicciones`), guarda `calibracion.json` con `a`, `b`, `n` por ventana/semilla/combo/corte/serie, `a` y `b` en la meta de las redes, y `cota_horas_hp(calibracion=True)` suma `bloques` al corte. Tests nuevos de sin fuga, valor a mano, integración de `zona.run` y cota; `make test` en verde (1601 passed). Sigue el Tramo 4 (smoke, cotas y lote del Grupo 1).

## Tramo 4 — Smoke, cotas y lote del Grupo 1

Fin del tramo: **parada por lote lanzado (caso 5, sin pase)**: verifica que partió, informa la hora estimada de término y se detiene. **Parada (caso 2)** si el smoke da inf/NaN o `verificar_salidas` con faltantes, si la suma de las 4 cotas pasa de 24 h, o si `lote` se niega o da `AccessDenied` (no usa `--forzar`).

- [x] 4.1 `campaigns/cal-dmdc.json`, `cal-ae-b0.json`, `cal-khp-lc.json` y `cal-khp-rid-c.json` (design 10) con `max_runtime_s` provisorio alto. Test que las valida con `campaign.py`.
- [x] 4.2 Smoke local por campaña (imagen `sinca-train:smoke`, `--cpus 8`, 1 ventana + test, 3 épocas, 1 semilla; scripts desechables en `data/tmp`): anotar por campaña tiempo por época y de predicción de bloques, tamaño de las redes, `a`, `b` por serie y el % de train perdido por los bloques con los días con episodio en ellos; sin inf/NaN; `verificacion.json` sin faltantes. Parada (caso 2) si el % perdido pasa de ~25 %.
- [x] 4.3 Cota por campaña con los tiempos de 4.2 (design 10): anotar las 4 cotas, su suma, `max_runtime_s` = cota × 3 (múltiplo de 600), gasto esperado y máximo; actualizar los JSON. Correr `make test`.
- [x] 4.4 **[OPERADOR]** Consulta antes de lanzar: el implementador deja la tabla (campaña, cota, `max_runtime_s`, gasto esperado y máximo) y pide el visto bueno. La referencia local de DMDc ya está fijada (D65, criterio a1): `dmda-meteo-cal-sin-pesos`, `a` y `b` con el train, α 0,02; valid 35 meses, 14 035 h, 116 días con episodio: sin calibrar 18,0 / F1 0,78 y calibrado 17,3 / 0,76; test sin calibrar 25,2 / 0,65 y calibrado 22,1 / 0,69. No hay que pedir más cifras. No sigue hasta que el operador confirme.
- [x] 4.5 Con el árbol limpio, construir la imagen, empujarla y lanzar el lote (anotar tag, digest, nombre y hora). Hecho: imagen `sinca-train:6d7a2071ac34`, digest `sha256:472943751da601e0e4d9b9818db6bbcabcb7be34d8311e5054feb8975b194bfe`; lote `cal-g1-20261217-2219` lanzado 22:19, `RUNNING` con `cal-khp-lc` y `cal-khp-rid-c` `InProgress` y las otras dos `en_espera`:
  ```powershell
  python scripts/campaign.py build
  pwsh -File scripts/push_image.ps1 <sha>
  docker compose run --rm dev python scripts/campaign.py lote campaigns/cal-khp-lc.json campaigns/cal-khp-rid-c.json campaigns/cal-ae-b0.json campaigns/cal-dmdc.json --image-tag <sha> --concurrencia 2 --nombre cal-g1
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  ```
  Verificar la ejecución `RUNNING` y los 2 primeros jobs creados. Informar nombre y hora estimada de término. Dejar el traspaso y terminar.

> Traspaso: Tramo 8 completo: 6 campañas `calep-*` (con `cortes [15]` en `khp-lc` y `-ctl` por orden del operador), smoke sin inf/NaN ni faltantes, cotas 4,26 h (máx 6,06 USD) y `max_runtime_s` fijados (47 400 s). Imagen `cd294aff5c91` empujada (digest `sha256:95646815…`). Lote `cal-g2-20261218-1458` lanzado 14:58 (`RUNNING`; `calep-khp-rid-c` y `calep-khp-rid-c-ctl` `InProgress`, el resto `en_espera`); término estimado ~17:12 (tope ~21:50). Tramo cerrado por lote lanzado (caso 5); el operador abre el Tramo 9 al terminar. Tramo 4 completo: consulta 4.4 aprobada y tabla corregida (gasto máximo por fila = `max_runtime_s` × 0,46 USD/h: 1,00 / 1,07 / 0,92 / 0,23; total 3,22 USD). Imagen `sinca-train:6d7a2071ac34` empujada (digest `sha256:47294375…`). Lote `cal-g1-20261217-2219` lanzado 22:19 (`RUNNING`; `cal-khp-lc` y `cal-khp-rid-c` `InProgress`, `cal-ae-b0` y `cal-dmdc` `en_espera`); término estimado ~23:45 (tope ~02:40); gasto máximo 3,22 USD. Tramo cerrado por lote lanzado (caso 5); el operador abre el Tramo 5 al terminar.

## Tramo 5 — Import, análisis y lectura del Grupo 1 (el operador abre la sesión cuando el lote terminó)

Fin del tramo: **parada** (decisión del operador sobre el Grupo 2). **Parada (caso 2)** antes si una campaña quedó `FAILED` o se pasó de su `max_runtime_s`.

- [x] 5.1 Verificar el lote (`lote-status`): por campaña `tiempo_s` y `facturable_s` frente a `max_runtime_s` y a la cota. Importar las 4 (`--con-redes` en AE y Koopman) y verificar `verificacion.json` sin faltantes y `calibracion.json` con `a`, `b` finitos por ventana, semilla y serie (lote `COMPLETA`; tiempos 2202/541/1770/2922 s, dentro de `max_runtime_s`; `khp-lc` 2202 s ≤ cota 2368,5, `ae` 1770 ≤ 2776,9, `dmdc` 2922 sobre cota 2595 y `khp-rid-c` 541 sobre cota 519,1 — se anota y sigue; 4 importadas con `--con-redes`, 7 runs nuevas cada una, `verificacion.json` de Koopman `{"faltan": [], "vacios": []}`, `calibracion.json` con 222/666/234/234 filas y 0 `a`/`b` no finitos):
  ```powershell
  docker compose run --rm dev python scripts/import_run.py <campaña> --con-redes
  ```
- [x] 5.2 `src/sinca/train/calibracion_analisis.py` (design 11), funciones puras: filas comunes, regla de D65 (i) / (ii), referencia y `alternativa`, bootstrap de semanas (semilla fija). Tests con valores a mano (bordes: −0,03 y +0,03 de F1, ±2 % de `rmse_pond`; filas comunes; intervalo reproducible).
- [x] 5.3 `scripts/analisis_calibracion.py`: escribe `data/comparacion/calibracion-salida-g1.md` con la tabla (`rmse_pond` y F1 primero; filas comunes; originales, `alternativa` y calibradas), la regla de D65 con el intervalo por bloques de semanas, los criterios (a1), (a2) y (b) para seguir (a1 con la referencia local de 4.4, mismas filas) y lo informado (test, `a`, `b` por serie, % de train perdido, días con episodio en los bloques, brecha, sesgo de picos, tiempos contra cota). Falla si falta una campaña. Control: la fila `alternativa` de `cal-dmdc` debe igualar a `dmda-meteo-cal-sin-pesos`; si no, parada.
- [x] 5.4 Correr el análisis y anotar en el traspaso, por campaña: (a1) en DMDc, (a2) en AE y Koopman, (b), el veredicto (i) / (ii) con su intervalo (informativo; no se exige mejora) y lo informado. Correr `make test`.
- [x] 5.5 Entrada de `EXPERIMENT-LOG.md` del Grupo 1 (hipótesis, campañas y params, cotas y tiempos reales, regla con cifras, informado y `HALLAZGO:` solo con cifras, sin recomendaciones).
- [x] 5.5b Variantes de calibración V0–V7 y V2+V4+V1 sobre el lote `cal-g1-r-20261218-0235`, en AE β0, `khp-lc` y `khp-rid-c` (DMDc como referencia). Sin reentrenar, sin otras variantes, no decide 5.6. Un commit por subpaso:
  - (a) Importar el lote: `docker compose run --rm dev python scripts/import_run.py <campaña> --con-redes` por campaña; verificar `verificacion.json` sin faltantes. Hecho: `cal-khp-lc-20261218-0235`, `cal-khp-rid-c-20261218-0236` y `cal-ae-b0-20261218-0238` importadas (7 runs nuevas cada una); `verificacion.json` de Koopman `{"faltan": [], "vacios": []}`, AE no lo escribe (igual que sus antecesoras); `zona/bloques_predicciones.parquet` presente en las 3 (0 claves duplicadas; 37/13 ventanas, semillas 0-2).
  - (b) Pasar `data/tmp/dmdc_variantes.py` a `scripts/calibracion_variantes.py` (exploratorio: todo en el script, sin tests y sin tocar `src/`; a `src/` solo va la variante ganadora, y eso lo decide 5.6), extendido a: DMDc por ventana (como hoy); AE por (ventana, semilla); Koopman por (ventana, semilla, corte, combo). Hecho: `scripts/calibracion_variantes.py` (autocontenido, sin tocar `src/`); DMDc por ventana, AE a nivel de ensamble, Koopman por (ventana, semilla, combo, corte) y aplicacion por semilla con promedio; `V2+V4+V1` = V4 (media movil 24 h de `raw`) y afin acotada (a <= 0, b >= 1) ajustados y aplicados solo en filas GEC. Control V0: DMDc 17,3059 y Koopman 19,1327 / 18,8224 igualan su calibrada; AE V0 18,6349 (ver 5.5b, control fuera de rango).
  - (c) AE a nivel de ensamble: promedio de semillas en los bloques y en valid/test, y la variante se ajusta y aplica sobre ese promedio. Control: V0 en AE β0 debe dar 19,09 ±1 % (18,90–19,28) de `rmse_pond` en valid (la fila calibrada de 5.4); fuera de ese rango, parada (caso 2). Hecho: V0 AE 18,6349, fuera del rango; el operador indica en 5.6 continuar y anotar que AE se evalúa sobre el promedio de semillas.
  - (d) Salida: tabla única `data/comparacion/calibracion-variantes.md`; filas = calibración (V0–V7, V2+V4+V1), columnas = DMDc, AE β0, `khp-lc`, `khp-rid-c`; celdas `rmse_pond` / F1 / fn / fp en valid, mismas filas comunes. `make test` solo si se tocó algo fuera del script. Hecho: tabla completa (9 variantes) escrita y registrada en `EXPERIMENT-LOG.md`.
- [x] 5.6 **[OPERADOR]** Decidir si va el Grupo 2 (Tramos 6 a 9) o se pasa al Tramo 10. El criterio para seguir es (a1) y (b) de D65, no una mejora del Grupo 1; (a2) solo se informa. El implementador deja (a1), (a2), (b) y la lectura en 3 líneas y espera la orden; si (a1) o (b) fallan, lo dice y no recomienda seguir. Decisión del operador (2026-12-18): **va el Grupo 2**, contra el criterio (b) de D65 (falla solo `cal-khp-rid-c`), con la calibración por época V2+V4+V1 y las redes AE β0, `khp-lc` y `khp-rid-c` (ver design y Tramos 6–9 ajustados).

> Traspaso: Tramo 5 (5.1–5.4 hecho): lote `cal-g1-20261217-2219` `COMPLETA`, 4 importadas (`--con-redes` en AE/Koopman), `calibracion.json` con `a`, `b` finitos por ventana/semilla/serie y `verificacion.json` sin faltantes; `analisis_calibracion.py --lote` escribió `data/comparacion/calibracion-salida-g1.md`; control `cal-dmdc` alternativa vs original dif 0 (133926 celdas). Valid (filas comunes, rmse/f1): `cal-dmdc` cal 17.31/0.7596 vs alt 18.07/0.7837 (orig 18.07/0.7837), (a1) sí (14035 h, 116 episodios; alt 18.07 vs 18.0 control sí), veredicto (i) dif rmse -0.7678 [-0.8401, -0.1898], F1 -0.02409 [-0.07176, 0.0156], (b) sí; test cal 22.02/0.7073 vs alt 24.88/0.6761; sesgo picos valid/test -20.98/-34.49; brecha train/valid 36.51/17.56; tiempo 2922 s sobre cota 2595 (1.126x). `cal-ae-b0` cal 19.09/0.7234 vs alt 17.52/0.7581 (orig 17.52/0.784), (a2) no baja, (b) sí, veredicto no (rmse +1.574 [0.7488, 1.93], F1 -0.03466 [-0.07829, 0.003458]); test cal 26.99/0.7397 vs alt 30.17/0.5667; sesgo -26.25/-45.14; bloques 20.24 % [13.92, 24.29] (37 vent.), días episodio mediana 26/3/11/0/18/0; brecha 43.88/19.38; tiempo 1770 s vs cota 2777. `cal-khp-lc` cal 19.13/0.7308 vs alt 18.63/0.7912 (orig 19.2/0.7826), (a2) no baja, (b) sí, veredicto no (rmse +0.5012 [0.06863, 0.9736], F1 -0.06044 [-0.1596, 0.006351]); test cal 25.04/0.675 vs alt 28.72/0.6557; sesgo -21.09/-44.02; bloques 21.21 % [18.73, 24.29] (13 vent.), días 26/4/12/0/18/2; brecha no disponible (modal sin `hp_corte`); tiempo 2202 s vs cota 2368. `cal-khp-rid-c` cal 18.82/0.7451 vs alt 19.06/0.814 (orig 18.03/0.809), (a2) baja, (b) no (alt 1.057x orig en rmse), veredicto no (rmse -0.2392 [-0.6698, 0.6029], F1 -0.06886 [-0.1718, 0.00524]); test cal 23.68/0.7013 vs alt 24.82/0.6154; sesgo -17.73/-41.99; bloques 21.21 % (13 vent.), días 26/4/12/0/18/2; brecha valid 15.72/10.33 (0.6567) y test 15.37/15.61; tiempo 541 s vs cota 519.1 (1.042x). Lectura: (a1) sí y (b) no (falla `cal-khp-rid-c`); `seguir` no. `make test`: 1621 passed. 5.5 hecho (`EXPERIMENT-LOG.md`). Parada 5.6 `[OPERADOR]`: (a1) sí, (a2) informado, (b) no; no se recomienda seguir. 5.5b hecho: `scripts/calibracion_variantes.py` escribió `data/comparacion/calibracion-variantes.md` (tabla V0–V7 y V2+V4+V1; AE β0 evaluado sobre el promedio de semillas; V0 AE 18,6349 vs rango 18,90–19,28, anotado) y quedó en `EXPERIMENT-LOG.md`. 5.6: el operador decide que va el Grupo 2 con calibración por época V2+V4+V1 (NNLS `a ≤ 0, b ≥ 1, c ≥ 0`) y redes AE β0, `khp-lc`, `khp-rid-c`; design y Tramos 6–9 ajustados y revisados: `c` solo en GEC, peso 1 de `L_cal` en AE β0 (ya no es β0 puro: comparación limpia contra el control; contra el Grupo 1 solo informa), `b` en [1; 2] en Grupo 2, `x_t` y `k` iguales a V4 de 5.5b, y `khp-rid-c` con corte 5 fijo sin elección en `calep` y su control. Sigue la implementación del Tramo 6 (Grupo 2 en AE).

## Tramo 6 — Grupo 2 en AE

Fin del tramo: **pase** al Tramo 7. Solo corre con orden del operador (5.6).

- [x] 6.1 `calibracion.py` V2+V4+V1 (design 1 y 6): `ajustar_v241(y, yhat, x_t, umbral, mask_gec, alpha)` por NNLS con `a ≤ 0`, `b ≥ 1`, `c ≥ 0` y pesos de α = 0,02 (`g_t` GEC, `x_t` media móvil 24 h de `raw` con `rolling(24, min_periods=1)` igual que V4, `k` = umbral por serie de `ventana.umbrales` igual que V4; `c` aplicado solo en GEC), `aplicar_v241` y `actualizar` para `(a, b, c)` (3 épocas en identidad, ρ 0,3, `b` en [1; 2], conserva las cotas). Tests con valores a mano: restricciones activas, identidad, caso sin exceso (`c = 0`), filas no finitas ignoradas, épocas 1 a 3 en identidad. `config.py`: `modo = epoca` en `ae_dmd` con β 0 (design 3).
- [x] 6.2 `fit_ae_es` y `fit_ae` con `calibracion = {modo: epoca}` (design 6 y 7): `L_cal` en lugar de `L_pred` con `ŷ_cal` V2+V4+V1 (tensor `ȳ` nuevo, pasos del entrenamiento, `a`, `b`, `c` sin gradiente; en AE β0 `L_red = L_rec + L_cal`), al final de cada época predicción de bloques con los 24 pasos, `ajustar_v241` y `actualizar`; en `fit_ae_es`, parada y elección de época sobre `rmse_pond` de valid con `ŷ_cal` y restauración de pesos y de `a`, `b`, `c`; `fit_ae` (test, épocas fijas) usa los `a`, `b`, `c` de la última. Tests de "Grupo 2": `a`, `b`, `c` constantes dentro de la época y sin gradiente; gradiente solo a la red; `a`, `b`, `c` ajustados con 24 pasos; época elegida = mínimo calibrado; con datos sintéticos la pérdida es finita.
- [x] 6.3 Control (design 8): `control = true` fija `a = 0`, `b = 1`, `c = 0`, misma pérdida, mismos bloques y semillas; elección sobre el `rmse_pond` sin calibrar. Test: `a`, `b`, `c` en identidad en todas las épocas y la pérdida de la época 1 iguala la del modo `epoca`.
- [x] 6.4 Integración (design 5, 7 y 9): `ae_dmd` GEC con `modo = epoca` (`search_ae_gec` y `repass_ae_gec` con `config_fija`); ventana de test con épocas = mediana de las mejores; `a`, `b`, `c` y `epoca` en `calibracion.json`, `configs.json` y meta de la red; salidas calibradas (o del control). Test de integración sintético de `zona.run` con y sin `control`; sin `calibracion`, igual que antes.
- [x] 6.5 Correr `make test`.

> Traspaso: Tramo 6 listo: V2+V4+V1 y `modo = epoca` en AE (`fit_ae_es`/`fit_ae` con `L_cal`, calibración al final de cada época con los 24 pasos y actualización suave; control en identidad con elección sin calibrar). `ae_dmd` GEC integrado con `config_fija`, `a`, `b`, `c`, `epoca` y `n` en `calibracion.json`, fila de `configs.json` y `redes`; test sintético de `zona.run` con y sin control; `make test` en verde (1633 passed). Sigue el Tramo 7 (Grupo 2 en Koopman). Sin desvíos.

## Tramo 7 — Grupo 2 en Koopman

Fin del tramo: **pase** al Tramo 8. Solo corre con orden del operador (5.6).

- [x] 7.1 `_tensores_fit` con `ȳ` (24 h a `t+24`) y pesos `w` de α = 0,02; `fit_hp` con `modo = epoca` (design 6): `L_cal` con `ŷ_cal` V2+V4+V1 en lugar de `L_pred`, `a`, `b`, `c` fijos por época y sin gradiente, `L_lin` y `L_rec` sin cambios. Tests: regresión sin `calibracion`; `a`, `b`, `c` sin gradiente; pérdida finita; con `a = 0`, `b = 1`, `c = 0` y `w = 1` el término es la media del error cuadrado normalizado a mano.
- [x] 7.2 Calibración por época en `fit_hp` (design 7): al final de cada época, red en `eval`, predicción de bloques con los 24 pasos, `ajustar_v241` y `actualizar`; en cada corte guardar el trío vigente y evaluar con `ŷ_cal`. Tests: épocas 1 a 3 en identidad; `b` acotado y cotas de `a`, `b`, `c`; el trío del corte es el de esa época; también con `dinamica = ridge_epoca` (`khp-rid-c`, corte 5 fijo).
- [x] 7.3 Control y elección (design 7 y 8): `control = true` con `a = 0`, `b = 1`, `c = 0`; elección del corte con valid y `ŷ_cal` por `search_hp` en `khp-mlp-lc`; en `khp-rid-c` corte 5 fijo sin elección de corte (config D64, x1 sigmoide c5), igual que en el Grupo 1; salidas y `calibracion.json` por época y corte. Test de integración sintético de `zona.run` con `modo = epoca`, cortes (1, 2) y `control` verdadero y falso.
- [x] 7.4 Correr `make test`.

> Traspaso: Tramo 7 listo: `koopman_hp` con `calibracion = {modo: epoca}` en `fit_hp` (`L_cal` V2+V4+V1 con `ȳ` y pesos de `_tensores_fit`, `a`, `b`, `c` sin gradiente por época, calibración de bloques con los 24 pasos y `actualizar_v241`), trío vigente en cada corte y `evaluar_corte` aplicándolo (variante `sin_calibrar`), control en identidad, `a/b/c/epoca/n` en `calibracion.json`, `configs.json` y meta de redes; `make test` en verde (1643 passed). Sigue el Tramo 8 (campañas, smoke, cotas y lote del Grupo 2). Sin desvíos.

## Tramo 8 — Smoke, cotas y lote del Grupo 2

Fin del tramo: **parada por lote lanzado (caso 5, sin pase)**. **Parada (caso 2)** si el smoke da inf/NaN o faltantes, si `L_cal` domina o diverge en el smoke, o si la suma de cotas pasa de 24 h (descontando lo ya gastado en el Grupo 1). Solo corre con orden del operador (5.6).

- [x] 8.1 `campaigns/calep-ae-b0.json`, `calep-ae-b0-ctl.json`, `calep-khp-lc.json`, `calep-khp-lc-ctl.json`, `calep-khp-rid-c.json` y `calep-khp-rid-c-ctl.json` (design 10). Test que las valida con `campaign.py`.
- [x] 8.2 Smoke local por campaña (imagen `sinca-train:smoke`, `--cpus 8`, 1 ventana + test, 4 épocas, 1 semilla): anotar tiempo por época con predicción de bloques, `a`, `b`, `c` por época, la diferencia entre `ŷ` de entrenamiento (pasos del entrenamiento) y de predicción (24 pasos), sin inf/NaN y `verificacion.json` sin faltantes.
- [x] 8.3 Cota por campaña con los tiempos de 8.2: anotar las 6 cotas, su suma, `max_runtime_s` (cota × 3, múltiplo de 600), gasto esperado y máximo; actualizar los JSON. Correr `make test`.
- [x] 8.4 **[OPERADOR]** Consulta antes de lanzar: tabla (campaña, cota, `max_runtime_s`, gasto esperado y máximo). Espera el visto bueno.
- [x] 8.5 Build, push de la imagen y lote (anotar tag, digest, nombre y hora). Verificar `RUNNING`, informar hora estimada de término, dejar el traspaso y terminar. Hecho: imagen `sinca-train:cd294aff5c91`, digest `sha256:9564681585206e1fa8c2324f90917d8ef234d26d19884d4da45e3e1b134d3e7e`; lote `cal-g2-20261218-1458` lanzado 14:58, `RUNNING` con `calep-khp-rid-c` y `calep-khp-rid-c-ctl` `InProgress` y las otras 4 `en_espera`:
  ```powershell
  python scripts/campaign.py build
  pwsh -File scripts/push_image.ps1 <sha>
  docker compose run --rm dev python scripts/campaign.py lote campaigns/calep-khp-rid-c.json campaigns/calep-khp-rid-c-ctl.json campaigns/calep-khp-lc.json campaigns/calep-khp-lc-ctl.json campaigns/calep-ae-b0.json campaigns/calep-ae-b0-ctl.json --image-tag <sha> --concurrencia 2 --nombre cal-g2
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  ```

> Traspaso:

## Tramo 9 — Import y análisis del Grupo 2 (el operador abre la sesión cuando el lote terminó)

Fin del tramo: **pase** al Tramo 10. **Parada (caso 2)** si una campaña quedó `FAILED` o se pasó de su `max_runtime_s`. Solo corre con orden del operador (5.6).

- [x] 9.1 Verificar el lote: `tiempo_s` y `facturable_s` frente a `max_runtime_s` y a la cota. Importar las 6 con `--con-redes` y verificar `verificacion.json` sin faltantes y `calibracion.json` con `a`, `b`, `c` por serie y época. Hecho: lote `cal-g2-20261218-1458` `COMPLETA`; 6 importadas con `--con-redes` (7 runs nuevas cada una); `verificacion.json` de Koopman `{"faltan": [], "vacios": []}` (AE no lo escribe, igual que sus antecesoras); `calibracion.json` con 234/234/234/234/666/666 filas (rid-c, rid-c-ctl, lc, lc-ctl, ae, ae-ctl) y 0 `a`/`b`/`c` no finitos; controles en identidad (`a=0, b=1, c=0`); tiempos contra cota: `rid-c` 576 s (1,066x), `rid-c-ctl` 572 s (1,156x), `khp-lc` 2259 s (0,881x), `khp-lc-ctl` 2267 s (1,012x), `ae-b0` 3382 s (0,745x), `ae-b0-ctl` 3223 s (0,649x); todos dentro de `max_runtime_s` (1800/1800/7800/7200/13800/15000), sin `FAILED`:
- [x] 9.2 Ampliar `calibracion_analisis.py` y el script: lectura del Grupo 2 contra su control (regla de D65), `a`, `b`, `c` por serie y época, contra el Grupo 1 con V2+V4+V1 del mismo modelo solo informado (en AE β0 con `L_cal` ya no es β0 puro; la comparación limpia es contra el control). Escribe `data/comparacion/calibracion-salida-g2.md`. Tests de la regla con el control como referencia. Hecho: `calibracion_analisis.py` agrega `evaluar_grupo2` y `resumen_parametros`; `analisis_calibracion.py --grupo 2` escribe la tabla en valid (original, control, calibrada, alternativa y Grupo 1 V2+V4+V1 en las mismas filas comunes), la regla D65 contra el control con bootstrap de semanas, test, `a`, `b`, `c` por serie y época, controles en identidad, bloques, días, brecha y tiempos; tests de la regla con el control como referencia y del resumen.
- [x] 9.3 Correr el análisis y anotar en el traspaso, por campaña: veredicto (i) / (ii) contra su control y lo informado. Correr `make test`. Hecho: `calibracion-salida-g2.md` escrito con `--lote cal-g2-20261218-1458`; `calep-ae-b0` no cumple (i) ni (ii) (rmse 16,00 vs ctl 16,19; F1 0,7454 vs 0,7407; dif rmse -0,1958 [-0,3111, 0,1851], F1 +0,0046 [-0,0137, 0,0235]); `calep-khp-lc` mejora (i y ii) (rmse 22,12 vs ctl 22,58; F1 0,6383 vs 0,5517; dif rmse -0,4636 [-0,9536, 1,188], F1 +0,0866 [-0,0152, 0,1897]); `calep-khp-rid-c` mejora (i) (rmse 20,47 vs ctl 21,41; F1 0,6939 vs 0,6800; dif rmse -0,9335 [-1,256, 0,1906], F1 +0,0139 [-0,0161, 0,0446]); test cal/ctl/alt: AE 23,58/0,6562, 24,35/0,6250, 25,45/0,6129; lc 31,57/0,5763, 35,28/0,5000, 56,64/0,1702; rid-c 24,45/0,6575, 25,86/0,6494, 27,59/0,5974; G1 V2+V4+V1 solo informa 17,73/0,7519, 17,81/0,7957, 17,78/0,8182; sesgo picos valid/test -22,86/-32,75, -32,86/-55,88, -28,51/-44,29; brecha AE 0,62, rid-c valid 0,52 y test 0,85, lc sin `hp_corte`; bloques/días y `a`, `b`, `c` por serie y época en el md; `make test`: 1658 passed.
- [x] 9.4 Entrada de `EXPERIMENT-LOG.md` del Grupo 2 (mismo formato que 5.5, con tiempos reales contra cota). Hecho: entrada `2026-12-18 - calibracion-salida: calibración de salida D65 (Grupo 2)` con hipótesis, campañas y params, cotas y tiempos reales, regla con cifras, informado (test, `a`/`b`/`c`, bloques, días, brecha, sesgo, G1 V2+V4+V1) y `HALLAZGO:` solo con cifras.

> Traspaso: Tramo 9 listo: lote `cal-g2-20261218-1458` `COMPLETA`, 6 campañas importadas con `--con-redes` (7 runs nuevas cada una); `verificacion.json` de Koopman sin faltantes (AE no lo escribe), `calibracion.json` con 234/234/234/234/666/666 filas de `a`, `b`, `c` finitos y controles en identidad (`a=0, b=1, c=0`); tiempos dentro de `max_runtime_s` (ae 3382 s, ae-ctl 3223, lc 2259, lc-ctl 2267, rid-c 576, rid-c-ctl 572; sobre cota rid-c 1,066x, lc-ctl 1,012x y rid-c-ctl 1,156x, se anota). `analisis_calibracion.py --grupo 2` escribió `calibracion-salida-g2.md`; veredictos contra su control: `calep-ae-b0` no (16,00 vs 16,19; F1 0,7454 vs 0,7407), `calep-khp-lc` i y ii (22,12 vs 22,58; F1 0,6383 vs 0,5517), `calep-khp-rid-c` i (20,47 vs 21,41; F1 0,6939 vs 0,6800); test 23,58/0,6562, 31,57/0,5763, 24,45/0,6575; G1 V2+V4+V1 (solo informa) 17,73/0,7519, 17,81/0,7957, 17,78/0,8182; bloques 20,24 % (AE) y 21,21 % (Koopman); entrada del Grupo 2 en `EXPERIMENT-LOG.md`; `make test`: 1658 passed. Sigue el Tramo 10 (registro y cierre).

## Tramo 10 — Registro y cierre

Fin del tramo: **parada de cierre** (caso 6: `/opsx-archive`, tag y push solo con la orden del operador).

- [x] 10.1 Resumen de ambos grupos al inicio de las entradas de `EXPERIMENT-LOG.md` (o la nota de que el Grupo 2 no corrió por decisión del operador) y `HALLAZGO:` solo con cifras.
- [x] 10.2 Tests `real` nuevos (lectura de las campañas importadas y de `calibracion.json`) y `make test-real` (D45: el change toca el job). Hecho: `tests/dashboard/test_calibracion_salida_real.py` (56 tests: `calibracion.json`, controles en identidad, bloques, `verificacion.json`, salidas calibrada/alternativa, `configs.json` del Grupo 2 y los dos `calibracion-salida-g*.md`); `pytest -q -m real`: 230 passed, 1658 deselected (33:43).
- [ ] 10.3 Verificar el criterio de cierre de `proposal.md` punto por punto y anotarlo en el traspaso. Correr `make test`.

> Traspaso:

## Notas de implementación

**Tramo 4, 4.2 (smoke local; `sinca-train:smoke` reconstruida, `--cpus 8`, 2023-07 + test, 3 épocas, 1 semilla; DMDc sin épocas y `n_boot` 100; script desechable `data/tmp/smoke_cal_g1.py`).** Sin inf/NaN en JSON ni en `predictions*.parquet` (DMDc/AE 0/0; Koopman `hp_predicciones` 0 inf y NaN solo en filas sin estado completo, mismo patrón que smokes anteriores); `verificacion.json` de Koopman `{"faltan": [], "vacios": []}`; DMDc y AE no escriben `verificacion.json` (igual que sus antecesoras). `a`, `b` finitos por serie en las 4 (`calibracion.json`).

| campaña | total | tiempo por época / bloques | redes |
|---|---|---|---|
| cal-dmdc | 337.6 s | búsqueda 47.28 s (1 ventana), fits 4.89 s, repaso 3.11 s, modos 3.22 s, calibrar 0.06 s, bootstrap 228.18 s (100 réplicas sobre test) | `operadores.npz` 8.56 MB |
| cal-ae-b0 | 61.8 s | `fit_ae_es` 4.44 s en 3 ép. (1.48 s/ép), `fit_ae` 0.73 s en 2 ép. (0.36 s/ép), bloques 0.56 s en 2 llamadas (0.28 s), `_predice_ajustes` 5.04 s | MLP d 64 ~4.74 MB (sin `.pt`) |
| cal-khp-lc | 94.4 s | pre 3.26 s en 2 ventanas (0.54 s/ép); fit 22.73 s en 6 ép. (3.79 s/ép; neto sin corte 2.76); corte 6.18 s en 2 (3.09 s), bloques 0.52 s (0.26 s/corte) | 2 `.pt` de 5.00 MB |
| cal-khp-rid-c | 79.3 s | pre 1.01 s en 2 ventanas (0.17 s/ép); fit 11.25 s en 6 ép. (1.87 s/ép; neto sin corte 1.32); corte 3.30 s en 2 (1.65 s), bloques 0.17 s (0.08 s/corte) | 2 `.pt` de 1.04 MB |

Bloques (AE y Koopman): pares de train perdidos 19.58 % (2023-07) y 19.80 % (test); filas de calibración 2023-07 `2176/2166/2251/2255/2004/1871` y test `2139/2111/2173/2174/2195/2220`; días con episodio por serie (orden `pm25-plc2`, `pm10-plc2`, `pm25-nie`, `pm10-nie`, `pm25-enc`, `pm10-enc`): 2023-07 `26/4/8/0/14/3`, test `27/0/15/0/21/0`. No pasa de ~25 %: sin parada.

`a`, `b` por serie (2023-07 / test):
- `cal-dmdc`: 2023-07 `pm25-plc2 -1.720/1.198; pm10-plc2 -3.896/1.125; pm25-nie -2.794/1.196; pm10-nie -1.359/1.039; pm25-enc -2.555/1.181; pm10-enc -1.954/1.055`; test `-1.689/1.156; -1.578/1.055; -0.929/1.106; -0.036/1.002; -1.396/1.165; -0.560/1.032`.
- `cal-ae-b0`: 2023-07 `6.844/0.934; 4.708/0.843; -0.893/0.902; 1.425/0.774; 6.057/0.915; 6.237/0.734`; test `-4.433/1.310; -0.870/1.099; -3.807/1.349; 1.548/1.115; -3.383/1.169; 0.863/0.982`.
- `cal-khp-lc`: 2023-07 `-0.580/1.163; -4.121/1.056; -4.656/1.219; -5.833/1.085; 1.652/1.059; 2.728/0.828`; test `-6.981/1.528; -3.222/1.186; -3.957/1.289; 6.174/0.864; -8.100/1.404; -3.966/1.173`.
- `cal-khp-rid-c`: 2023-07 `-0.751/1.174; -5.157/1.064; -3.997/1.254; -6.345/1.179; 0.796/1.046; 0.512/0.936`; test `-1.635/1.138; 2.984/0.886; -2.700/1.273; 2.088/1.038; -2.328/1.097; 2.087/0.927`.

**Tramo 4, 4.3 (cotas).** DMDc = 36·búsqueda(1 ventana) + 37·(fits + repaso + modos + calibrar)/ventana + 3·bootstrap(100 réplicas). AE = 105·16·t_es_ép + 6·5·t_fijo_ép + 111·t_pred_neta + 111·t_bloques (16 ép. media del homólogo `aedmdg-mlp-b0` y 5 ép. `E`; 111 = 37 ventanas × 3 semillas). Koopman = `cota_horas_hp(..., epocas=15/5, n_combos=1, n_semillas=3, n_cortes=1, calibracion=True)` con pre extrapolado a `E0=30` y `ent` neto de corte.

| campaña | cota (h) | cota (s) | `max_runtime_s` | gasto esperado | gasto máximo |
|---|---|---|---|---|---|
| cal-dmdc | 0,7208 | 2 595,0 | 7 800 | 0,33 USD | 1,00 USD |
| cal-ae-b0 | 0,7714 | 2 776,9 | 8 400 | 0,35 USD | 1,07 USD |
| cal-khp-lc | 0,6579 | 2 368,5 | 7 200 | 0,30 USD | 0,92 USD |
| cal-khp-rid-c | 0,1442 | 519,1 | 1 800 | 0,07 USD | 0,23 USD |

Suma de cotas 2,2943 h (<24 h); suma de `max_runtime_s` 25 200 s (7,00 h); gasto esperado 1,06 USD y máximo 3,22 USD (0,46 USD/h). `campaigns/cal-*.json` actualizados y `tests/train/test_cal_campaigns.py` fija los 4 valores.

**Tramo 8, 8.2 (smoke local; `sinca-train:smoke` reconstruida, `--cpus 8`, 2023-07 + test, 4 épocas, 1 semilla; script desechable `data/tmp/smoke_cal_g2.py`).** Sin inf/NaN en JSON; `verificacion.json` de Koopman `{"faltan": [], "vacios": []}` y AE no lo escribe (igual que sus antecesoras); `hp_predicciones` 0 inf y 61 740 NaN solo en filas sin estado completo (mismo patrón que smokes anteriores); `a`, `b`, `c` finitos, en identidad las épocas 1–3 (control en identidad todas las épocas) y `L_cal` no domina ni diverge.

| campaña | total | tiempo por época / bloques / corte | `a`, `b`, `c` época 4 (2023-07) | dif `ŷ` train vs 24 pasos (MAE / rel / máx) |
|---|---|---|---|---|
| calep-ae-b0 | 84,1 s | `fit_ae_es` 10,08 s en 4 ép. (2,52/ép), `fit_ae` 2,35 s en 1 ép., bloques 1,37 s en 5 (0,27), `_predice_ajustes` 4,25 s en 2 (2,12) | `a` 0; `b` 1,02–1,07; `c` 0 salvo pm25-nie 0,05 y pm10-nie 1,44 | 0,16–0,54 µg/m³ / 0,5–1,8 % / 8,6 |
| calep-ae-b0-ctl | 87,0 s | `fit_ae_es` 11,00 s en 4 ép. (2,75/ép), `fit_ae` 3,18 s en 1 ép., bloques 1,55 s en 5 (0,31), `_predice_ajustes` 4,49 s en 2 (2,25) | identidad | 0,16–0,54 / 0,5–1,8 % / 8,6 |
| calep-khp-lc | 112,4 s | pre 4,20 s en 2 vent. (0,53/ép), `fit_hp` 31,35 s en 8 ép. (3,92/ép), corte 6,41 s en 2 (3,21), bloques 1,98 s en 8 (0,25) | `a` −4,30–0; `b` 1,00–1,16; `c` 0,03–0,27 | 0,79–1,32 / 2,6–4,8 % / 22,5 |
| calep-khp-lc-ctl | 115,4 s | pre 2,60 s (0,32/ép), `fit_hp` 29,95 s en 8 ép. (3,74/ép), corte 6,17 s en 2 (3,09), bloques 1,78 s en 8 (0,22) | identidad | 0,79–1,32 / 2,6–4,8 % / 22,5 |
| calep-khp-rid-c | 103,0 s | pre 1,01 s (0,13/ép), `fit_hp` 16,59 s en 8 ép. (2,07/ép), corte 2,46 s en 2 (1,23), bloques 1,22 s en 8 (0,15) | `a` −2,64–0; `b` 1,00–1,06; `c` 0,09–1,67 | 0,78–1,59 / 3,1–5,0 % / 28,3 |
| calep-khp-rid-c-ctl | 99,1 s | pre 0,88 s (0,11/ép), `fit_hp` 15,49 s en 8 ép. (1,94/ép), corte 2,30 s en 2 (1,15), bloques 1,05 s en 8 (0,13) | identidad | 0,78–1,59 / 3,1–5,0 % / 28,3 |

La diferencia entre `ŷ` de entrenamiento y de predicción (24 pasos) es pequeña (la mayor, 5,0 % de MAE relativo en `khp-rid-c`); se anota sin cambiar el diseño. Sin paradas.

**Tramo 8, 8.3 (cotas).** AE = 105·16·t_es_ép + 6·5·t_fijo_ép + 111·t_pred_ajuste (bloques por época ya incluidos en `fit_ae_es`/`fit_ae`; 16 ép. media del homólogo `aedmdg-mlp-b0` y 5 ép. `E`, como en 4.3). Koopman = `cota_horas_hp(..., epocas=30/5, n_combos=1, n_semillas=3, n_cortes=4/1, calibracion=False)` con pre extrapolado a `E0=30` y `ent` por época incluyendo bloques (neto de `evaluar_corte`).

| campaña | cota (h) | cota (s) | `max_runtime_s` | gasto esperado | gasto máximo |
|---|---|---|---|---|---|
| calep-ae-b0 | 1,2613 | 4 540,5 | 13 800 | 0,58 USD | 1,76 USD |
| calep-ae-b0-ctl | 1,3794 | 4 965,8 | 15 000 | 0,63 USD | 1,92 USD |
| calep-khp-lc | 0,7121 | 2 563,4 | 7 800 | 0,33 USD | 1,00 USD |
| calep-khp-lc-ctl | 0,6220 | 2 239,1 | 7 200 | 0,29 USD | 0,92 USD |
| calep-khp-rid-c | 0,1501 | 540,3 | 1 800 | 0,07 USD | 0,23 USD |
| calep-khp-rid-c-ctl | 0,1374 | 494,7 | 1 800 | 0,06 USD | 0,23 USD |

Suma de cotas 4,2623 h (15 343,8 s < 24 h; con las del Grupo 1, 6,5566 h); suma de `max_runtime_s` 47 400 s (13,17 h); gasto esperado 1,96 USD y máximo 6,06 USD (0,46 USD/h). `campaigns/calep-*.json` actualizados y `tests/train/test_calep_campaigns.py` fija los 6 valores. `make test`: 1650 passed. Corrección del operador antes de lanzar: `calep-khp-lc` y `-ctl` con `cortes [15]` (igual que `cal-khp-lc` del Grupo 1); design 10 ajustado, cotas de esos dos recalculadas con `epocas=15`, `n_cortes=1` (filas de la tabla ya corregidas).

