Tag al cierre: `relanzamiento`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test` y `docker compose run --rm dev pytest -q -m real` como `make test-real`. Detalle en `design.md` (numeración de los puntos) y en D66 de `decisions.md`. Todo lo nuevo se activa solo con `calibracion = {modo: "apartar"}` y el flujo `fija`: todo cambio a código compartido (`config`, `calibracion`, `aedmd`, `koopman_hp`, `zona`) lleva test de regresión con los defaults. Durante un tramo, correr solo los tests de lo que se tocó y `make test` completo al final (D45). Un commit por tarea. El build, el push, el lote y el import son del implementador (D4); las paradas son consultas. Sin `terraform apply`. No tocar el dashboard ni las campañas anteriores (no se descartan ni se reimportan); de `compare.py` solo se toca la línea `x5` de `ALTERNAS` (tarea 2.5).

**Pase automático.** Cada tramo termina con `make test` en verde y su `> Traspaso:`, y pasa al siguiente con `siguiente_tramo` si se cumplen las condiciones de AGENTS. Para no bloquear el pase, las cifras del smoke y de las cotas van en el `> Traspaso:` (una línea con lo clave); a `## Notas de implementación` solo va un desvío o un `HALLAZGO:`. Paradas previstas: Tramo 8 (lote lanzado, caso 5), Tramo 9 (lo abre el operador cuando el lote terminó) y Tramo 10 (cierre). **Parada (caso 2)** si el smoke da inf/NaN, `verificar_salidas` con faltantes o vacíos, `ridge_epoca` + aumentado diverge (|λ| ≥ 1 o `z[:, :64]` ≠ `V_rᵀx`), un % de pares perdidos por bloques sobre 30 % (esperado ~14–24 %), una cota sobre 8 h, la suma de las 5 cotas sobre 15 h, las redes de una campaña sobre 1,5 GB, o `lote` se niega o da `AccessDenied` (sin `--forzar`). Si una campaña queda `FAILED` o se pasa de su `max_runtime_s`: no relanzar ni subir el tope; anotar y consultar.

## Tramo 1 — Bloques sin calibrar y params

Fin del tramo: **pase** al Tramo 2.

- [x] 1.1 `calibracion.bloques` suma las fechas de cada bloque al registro (`rangos` → `[{inicio, fin}]`) y `doc_bloques(ventanas, h)` arma el documento de `bloques.json` (design 1). Tests del spec "Bloques apartados sin calibrar": fechas y registro iguales a lo calculado a mano en una ventana sintética; las mismas fechas con `h` = 144 en dos construcciones.
- [x] 1.2 `config.py`: `calibracion = {modo: "apartar"}` (design 1): sin `alpha` ni `control`; solo con `fija`; rechazado en `dmd_entradas`, con `log1p` y con otro flujo. Tests de "Modo rechazado". `torch` no se importa.
- [x] 1.3 `config.py` AE: `busqueda = "fija"` con `config_fija`, `epocas`, `cortes` (creciente y `< epocas`), `entradas` meteo o meteo + calendario, `beta` 0 y `calibracion apartar` obligatorios; rechaza `paso_ventanas`, `epocas_min`, `epocas_max` y `log1p` (design 2). Tests de aceptación y de cada rechazo.
- [x] 1.4 `config.py` Koopman: `fase = "fija"` (design 3) con sus params, `redes = "final"`, `w_lin_base` opcional y `calibracion apartar` obligatorio; rechaza `elegida`, `semillas`, `paso_ventanas` y `redes_busqueda`. Se quita el rechazo de `ridge_epoca` + `aumentado` (design 4). Tests de aceptación y rechazos.
- [x] 1.5 Regresión (design 11): las campañas anteriores (`campaigns/*.json`) siguen validando igual. Correr `make test`.

> Traspaso: Tramo 1 hecho (1.1–1.5). `make test` 1752 passed (`docker compose run --rm dev pytest -q`). Commits 37c31ed (1.1) y 3d00e52 (1.2–1.4 juntos: config.py se editó de una vez, no un commit por tarea). Sigue Tramo 2 (Koopman: pares sin bloques y ridge aumentado).

## Tramo 2 — Koopman: flujo `fija` y bloques

Fin del tramo: **pase** al Tramo 3.

- [x] 2.1 Pares sin bloques con `apartar` en `koopman_hp` (design 1): precalentado y ajuste usan solo los pares fuera de los bloques; sin `apartar` no cambia nada. Test de regresión con los defaults y test de "Sin fuga y sin calibrar".
- [x] 2.2 `ridge_epoca` con `aumentado` (design 4): `A` por ridge sobre el latente completo, `V_r` fijo. Tests de "Aumentado con ridge" en un caso sintético (`z[:, :64] = V_rᵀx`, |λ| < 1, red guardada y recargada reproduce el corte a 1e-5).
- [x] 2.3 Flujo `fija` (design 3): 36 valid + test sin el reemplazo 2023-01 → 2023-02, combos, semillas, cortes, precalentado compartido por (ventana, semilla), sin `choose_elegida`; archivos por serie con la convención de "elegida" y `"sin_eleccion": true` en `configs.json`; `predictions.parquet` por serie (×1; el `predictions_x5.parquet` es la 2.5). Test de integración sintético de `zona.run` con `fase = "fija"`, 2 combos, 2 semillas y cortes (1, 2): ventanas, semillas y cortes esperados; sin búsqueda.
- [x] 2.4 `hp_predicciones` en `fija` (design 5): tramos `valid`, `test` y `bloques`, variante `aprendida`, por semilla y ensamble (−1), por corte; sin variantes calibradas. Test de "Semillas y ensamble" (el ensamble es la media).
- [x] 2.5 Salida alterna `@x5` (design 3): por serie `predictions_x5.parquet` (combo ×5, aprendida, ensamble, corte final) además de `predictions.parquet` (×1); `x5` en `compare.ALTERNAS` (una línea, único cambio a `compare.py`). Tests: `<campaña>@x5` de una campaña sintética `fija` con `factores_w_lin` [1, 5] carga con `compare.load_campaign`, sus métricas se calculan al vuelo y `predictions.parquet` sigue siendo ×1; regresión de `compare` (sufijos anteriores y `split_alterna` sin cambio).
- [x] 2.6 Correr `make test`.

> Traspaso: Tramo 2 hecho (2.1–2.6); 2.1–2.2 ya tenían implementación y tests de commits previos. Koopman `fija`: 36 valid + test sin reemplazo, 2/3 combos y semillas, cortes, sin `choose_elegida`; `hp_predicciones` con `valid`/`test`/`bloques` (aprendida, semillas y ensamble); `predictions_x5.parquet` y `x5` en `compare.ALTERNAS`. `make test` 1761 passed. Sigue Tramo 3 (Koopman: época 0, hp_corte, reconstrucción, bloques.json).

## Tramo 3 — Koopman: curvas, corte, reconstrucción y bloques

Fin del tramo: **pase** al Tramo 4.

- [x] 3.1 Época 0 en `fit_hp`, opcional y solo con `fija` (design 7): pasada sin paso del optimizador, en el mismo modo que `medir_w_lin_hp` (`eval`, sin dropout, sin gradiente, mismos lotes y semilla) y con la A de esa medición, con las 5 pérdidas (`rec`, `pred`, `lin`, `num_lin`, `den_lin`); `curva_pre` de 30 épocas en `hp_curvas.json`. Tests de "Época 0" (pesos iguales antes y después), de "Época 0 reproduce `w_lin_base`" (`rec`/`lin` = `medir_w_lin_hp` sobre el mismo precalentado, en `modal` y `ridge_epoca`) y de regresión (sin `fija`, `historial` igual).
- [x] 3.2 `hp_corte` en cualquier dinámica con `fija` (design 7), con `rmse_train` solo de filas fuera de bloques. Test con `modal` y con `ridge_epoca`; el de `n_train` descuenta los bloques.
- [x] 3.3 `hp_reconstruccion.parquet` en `fija` (design 7): salida del decoder en el instante `t` (µg/m³), valid y test, por combo, corte, semilla y ensamble. Test: coincide con `decode(encode(x))` desnormalizado de una red sintética.
- [x] 3.4 `bloques.json` en `fija` (design 1) y comprobar que `hp_modos` y `hp_linealidad` salen en cada corte guardado. Test sintético de las dos cosas.
- [x] 3.5 Correr `make test`.

> Traspaso: Tramo 3 hecho (3.1–3.5): Koopman `fija` con época 0 y `curva_pre` en `hp_curvas.json` (reproduce `w_lin_base` en `modal` y `ridge_epoca`, centrada y z2), `hp_corte` en modal y ridge_epoca excluyendo filas de bloques, `hp_reconstruccion.parquet` (valid/test, combo, corte, semilla y ensamble), `bloques.json` y `hp_modos`/`hp_linealidad` en cada corte. `make test` 1772 passed (`docker compose run --rm dev pytest -q`). Sigue Tramo 4 (`w_lin_base` medido, redes del corte final, `verificar_salidas` y `cota_horas_hp`).

## Tramo 4 — Koopman: `w_lin_base`, redes, verificación y cota

Fin del tramo: **pase** al Tramo 5.

- [x] 4.1 `w_lin_base` medido por el job (design 8): antes de la primera ventana, `L_rec⁰/L_lin⁰` con el precalentado (pares sin bloques) de 2023-07, 2024-01, 2024-10 y 2025-04, mediana como valor único, `zona/w_lin_base.json`; los precalentados quedan en el caché. Test de "Mediana y archivo" con valores sintéticos y de que con `params.w_lin_base` numérico no mide.
- [x] 4.2 Redes del corte final con `V_r` (`redes = "final"`, design 7): una por ventana, combo y semilla. Test: una red cargada reproduce el corte a 1e-5 y `V_r` está en el archivo.
- [x] 4.3 `verificar_salidas` con `fija` y `zona/verificacion.json` (design 9): 222 redes, `predictions_x5.parquet` por serie, `w_lin_base.json` si se midió y las tablas `hp_*`. Tests de "Salida faltante" y "Salida vacía".
- [x] 4.4 `cota_horas_hp` con número de ventanas y las 4 mediciones de `w_lin_base` (design 10). Test: sin los argumentos nuevos da lo mismo que antes.
- [x] 4.5 Correr `make test`.

> Traspaso: Tramo 4 hecho (4.1–4.5): `w_lin_base` medido en fija (mediana de 4 ventanas, `w_lin_base.json`, precalentados en caché), redes finales con `V_r` (222), `verificar_salidas` de fija con `verificacion.json` y `cota_horas_hp` con `n_ventanas` y `n_w_lin_base` (cada medición suma un `ent`). `make test` 1782 passed (`docker compose run --rm dev pytest -q`). Sigue Tramo 5 (AE: flujo `fija` y predicciones).

## Tramo 5 — AE: flujo `fija` y predicciones

Fin del tramo: **pase** al Tramo 6.

- [x] 5.1 `fit_ae` con `cortes` y gancho `en_corte(epoca, red)` (design 2): copia los pesos tras esas épocas; sin `cortes`, igual que antes. Test de regresión (pesos e historial idénticos con la misma semilla) y test de que el corte guarda la red de esa época.
- [x] 5.2 Flujo `fija` (design 2): 37 ventanas × 3 semillas, `fit_ae` de `epocas` fijas con pares sin bloques, A y B por ridge `config_fija.ridge` en cada corte y en el final con el encoder de ese corte; sin búsqueda, sin `control_test`, sin parada; `predictions.parquet` por serie del corte final (ensamble). Test de integración sintético de `zona.run` con `busqueda = "fija"`, 2 semillas, 4 épocas y corte 2, con y sin calendario (`B`).
- [x] 5.3 `hp_predicciones.parquet` de AE (design 5): `valid`, `test` y `bloques`, variante `aprendida`, `combo` nulo, por semilla y ensamble en cada corte. Test de "Semillas y ensamble" y de que el ensamble del corte final es `predictions.parquet`.
- [x] 5.4 `bloques.json` de AE y `hp_curvas.json` con el `historial` de las 37 ventanas × semillas (design 6). Test: 37 ventanas con historial de `epocas` épocas.
- [x] 5.5 Correr `make test`.

> Traspaso: Tramo 5 hecho (5.1–5.5): AE `fija` con cortes, A/B por ridge en cada corte, `hp_predicciones`, `bloques.json` y `hp_curvas.json`; tests de 37 ventanas y calendario. `make test` 1789 passed (`docker compose run --rm dev pytest -q`). Commits 31bfd08 (5.1, incluye el flujo fija) y 263e1a0 (tests 5.2–5.4). Sigue Tramo 6 (AE: operadores, redes, linealidad, corte, reconstrucción y verificación).

## Tramo 6 — AE: salidas de diagnóstico

Fin del tramo: **pase** al Tramo 7.

- [x] 6.1 `operadores.npz` (design 6): A, y B con calendario, `media`, `desv`, `cmedia` y `cdesv`, por ventana y semilla, del corte final. Test: claves esperadas y A igual a la del ridge en una red sintética.
- [x] 6.2 Redes del corte final (encoder y decoder y meta), 111 por campaña (design 6). Test de "Red guardada": recargada reproduce la predicción del ensamble de esa semilla a 1e-5.
- [x] 6.3 `hp_linealidad.parquet` con `_diagnosticos_hp` de `koopman_hp` (import perezoso) sobre el latente del AE, valid y test, por corte. Test: columnas del formato de Koopman y `num_lin`, `den_lin`, `quieto` a mano en un caso sintético.
- [x] 6.4 `hp_corte.parquet` y `hp_reconstruccion.parquet` de AE (design 6), con `rmse_train` solo de filas fuera de bloques. Test de "Brecha sin bloques" y de la reconstrucción (valid de 2023-01 vacío sin error).
- [x] 6.5 `verificar_salidas` de AE con `fija` y `zona/verificacion.json` (design 9). Tests de faltante y vacío. Correr `make test`.

> Traspaso: Tramo 6 hecho (6.1–6.5): AE `fija` escribe `operadores.npz`, redes finales (`<ventana>_s<k>_c<corte>.pt` con encoder/decoder y meta), `hp_linealidad`, `hp_corte` (rmse_train sin bloques), `hp_reconstruccion`, y `verificacion.json` (faltan/vacíos vacíos; `verificar_salidas` con `modelo="ae_dmd"` y 111 redes). `make test` 1803 passed (`docker compose run --rm dev pytest -q`). Commits 01c1462 (código, 6.1–6.5 juntos: un solo archivo aedmd) y f5e47c0 (tests). Sigue Tramo 7 (campañas y smoke local; termina en parada).

## Tramo 7 — Campañas y smoke local

Fin del tramo: **parada** al terminar el Tramo. **Parada (caso 2)** en las condiciones de la cabecera.

- [x] 7.1 `campaigns/rl-ae-mlp.json`, `rl-ae-mlp-cal.json`, `rl-ae-conv.json`, `rl-khp-modal.json` y `rl-khp-ridge.json` (design 10) con `max_runtime_s` provisorio 21600. Test que las valida con `campaign.py` (sin `w_lin_base`).
- [x] 7.2 Test de que el import (`import_run`, sobre una carpeta local sintética) acepta la salida de cada flujo `fija` (metricas, `predictions.parquet` y `predictions_x5.parquet` por serie, y archivos `hp_*` sin tocarlos). Si exige algo propio de las campañas anteriores, ajustar lo mínimo y anotar.
- [x] 7.3 Smoke local de AE (3 campañas; imagen `sinca-train:smoke`, `--cpus 8`, 2023-01, 2023-07 y test, 1 semilla, 4 épocas con corte 2; script desechable en `data/tmp`): `verificar_salidas` sin faltantes ni vacíos, sin inf/NaN, % de pares perdidos por bloques (esperado ~14–24 %; parada sobre 30 %), segundos por época, tamaño de las redes y de `hp_predicciones`.
- [x] 7.4 Smoke local de Koopman (2 campañas; mismas ventanas, 1 semilla, cortes 1, 2 y 3, `w_lin_base` con 2023-07 y 2024-01): lo mismo que 7.3 más época 0, |λ| < 1, `z[:, :64] = V_rᵀx`, `w_lin_base.json`, la época 0 de 2023-07 y 2024-01 (semilla 0) igual a `por_ventana` de `w_lin_base.json`, y `<campaña>@x5` cargable con `compare.load_campaign`.
- [x] 7.5 Correr `make test`. Dejar en el traspaso las cifras clave del smoke.

> Traspaso: Tramo 7 hecho (7.1–7.5): 5 JSON `campaigns/rl-*` (max_runtime_s 21600 provisorio), test de import de salida fija (sin ajustes), smoke local en `sinca-train:smoke` `--cpus 8` (scripts desechables `data/tmp/smoke_rl_ae.py`, `smoke_rl_khp.py`; resúmenes `data/tmp/smoke_rl_{ae,khp}.json`). `make test` 1812 passed. AE (2023-01, 2023-07, test; 4 épocas, corte 2): s/época mlp 0,55 / mlp-cal 0,42 / conv 0,80; bloques 20,5 %; redes 111~531/557/584 MB; hp_predicciones 1,91 MB (65 768 filas); cota provisoria ~1,38/1,26/1,62 h. Koopman (2023-01, 2023-07, 2024-01, test —2024-01 sumada para `w_lin_base`—; cortes 1,2,3): modal pre 0,64 s/ép, ent 1,60 s/ép, corte 1,4 s, v 5,9 s → cota ~3,98 h; ridge pre 0,35, ent 2,18, corte 1,4, v 6,0 → cota ~4,81 h; suma 5 cotas ~13,0 h; bloques 20,5 %; redes 222~362 MB; hp_predicciones 6,69 MB (234 756 filas); `w_lin_base` 3,4865 (2023-07 3,6677, 2024-01 3,3054), época 0 = `por_ventana` en los 2 combos; |λ|≤0,9982; V_r exacto; `@x5` carga con `compare` (42 695 filas); sin inf ni faltantes; NaN solo en filas sin estado completo (2023-01 valid vacío). NaN smoke (hp_predicciones/hp_reconstruccion, 5 campañas, parcial=0, solo filas sin estado completo): 2023-01 valid 744 h (todo); 2023-07 valid 152 h (desde 07-07 07:00); 2024-01 valid 140 h (solo Koopman, desde 01-19 16:00); test 1318 h (desde 2026-01-13 10:00); bloques 2023-01/2023-07/2024-01/test = 284/517/718/1029 h (AE sin 2024-01). Aceptado por el operador: huecos reales de MP en las 144 h previas (meteo completa), misma regla `dmd.state_mask`; sigue Tramo 8.

## Tramo 8 — Cotas, build y lote

Fin del tramo: **parada por lote lanzado (caso 5, sin pase)**: verifica que partió, informa la hora estimada de término y se detiene. **Parada (caso 2)** en las condiciones de la cabecera. El operador aprobó el lote en D66: no pide autorización aparte si el smoke pasó.

- [x] 8.1 Cota por campaña con los tiempos de 7.3 y 7.4 (design 10), `max_runtime_s` = cota × 3 (múltiplo de 600, mínimo 3600); actualizar los 5 JSON y fijar los valores en el test de 7.1. Dejar en el traspaso las 5 cotas, su suma, el gasto esperado y el máximo (Σ `max_runtime_s` × 0,46 USD/h). Correr `make test`.
- [x] 8.2 Con el árbol limpio, construir la imagen y empujarla (anotar tag y digest):
  ```powershell
  python scripts/campaign.py build
  pwsh -File scripts/push_image.ps1 <sha>
  ```
- [x] 8.3 Lanzar el lote (anotar nombre y hora), de más a menos caro, concurrencia 2, sin `--forzar`:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py lote campaigns/rl-khp-modal.json campaigns/rl-khp-ridge.json campaigns/rl-ae-conv.json campaigns/rl-ae-mlp-cal.json campaigns/rl-ae-mlp.json --image-tag <sha> --concurrencia 2 --nombre rl
  docker compose run --rm dev python scripts/campaign.py lote-status <lote>
  ```
- [x] 8.4 Verificar `RUNNING` y los 2 primeros jobs creados (una sola consulta `lote-status` a los ~2 min). Informar el nombre del lote y la hora estimada de término (~5 h) y terminar.

> Traspaso: Tramo 8 hecho (8.1–8.4): cotas por campaña ae-mlp 1,38 h (max 15000 s), ae-mlp-cal 1,26 h (13800), ae-conv 1,62 h (18000), khp-modal 3,98 h (43200), khp-ridge 4,81 h (52200); suma 13,04 h; gasto esperado 13,04 × 0,46 ≈ USD 6,00; máximo Σ max_runtime_s = 142 200 s (39,5 h) × 0,46 ≈ USD 18,17. `make test` 1814 passed. Imagen `sinca-train:5d2c78d715f2` empujada, digest `sha256:5060a1581e3d2d73a6bbf5a088183117e5298180f7411f7eb661f3f8655e5daa`. Lote `rl-20261219-2354` lanzado 2026-12-20 00:01:07 (concurrencia 2): `RUNNING`, `rl-khp-modal` y `rl-khp-ridge` `InProgress`, las 3 AE `en_espera`; término estimado ~05:00. Parada (caso 5): el operador abre Tramo 9 cuando el lote termine.

## Tramo 9 — Import y verificación (el operador abre la sesión cuando el lote terminó)

Fin del tramo: **pase** al Tramo 10. **Parada (caso 2)** si una campaña quedó `FAILED` o se pasó de su `max_runtime_s`.

- [x] 9.1 Verificar el lote (`lote-status`): por campaña `tiempo_s` y `facturable_s` frente a `max_runtime_s` y a la cota.
- [x] 9.2 Importar las 5 con redes y verificar `verificacion.json` sin faltantes ni vacíos:
  ```powershell
  docker compose run --rm dev python scripts/import_run.py <campaña> --con-redes
  ```
- [x] 9.3 Tests `real` nuevos (marca `real`; `tests/train/test_relanzamiento_real.py`), solo lectura de las 5 importadas: 111 redes por campaña AE y 222 por Koopman; `bloques.json` con 37 ventanas y las mismas fechas en las 5; `w_lin_base.json` con 4 valores y su mediana igual a la usada; época 0 y `curva_pre` de 30 épocas en `hp_curvas.json`, y la mediana de `rec`/`lin` de la época 0 (semilla 0) de 2023-07, 2024-01, 2024-10 y 2025-04 igual al `valor` de `w_lin_base.json` (en las 2 Koopman); `predictions_x5.parquet` en las series de las 2 Koopman y `<campaña>@x5` cargable con `compare.load_campaign` con métricas al vuelo; `hp_predicciones` con los tramos `valid`, `test` y `bloques`, semillas 0–2 y −1, y los cortes 20/30 (AE) y 10/20/30 (Koopman); sin columnas calibradas.
- [x] 9.4 Cargar el dashboard con las 5 campañas nuevas (solo carga de cada página: verificar que las 5 campañas no rompan las páginas). Si una página falla por ellas, anotar `HALLAZGO:` sin corregirlo (es de un change posterior). Correr `make test`.

> Traspaso: Tramo 9 hecho (9.1–9.4): lote `rl-20261219-2354` `COMPLETA`; tiempos (s) khp-modal 14191 (cota 14328, max 43200), khp-ridge 12809 (17316, 52200), ae-conv 2786 (5832, 18000), ae-mlp-cal 1560 (4536, 13800), ae-mlp 1474 (4968, 15000), todos dentro de cota y `max_runtime_s`. Las 5 importadas con `--con-redes`; `verificacion.json` sin faltantes ni vacíos. `tests/train/test_relanzamiento_real.py` nuevo: 17 reales en verde (5,7 s); `w_lin_base` 2,0757 (por ventana 1,8792 / 1,6080 / 2,2721 / 2,5289); 111/222 redes; `@x5` carga y da métricas al vuelo. Dashboard: las 21 páginas cargan sin error (en Modelos, grupo 2026-12-19 con las 5 nuevas) con script desechable `data/tmp/rl_dash_pages.py`; sin `HALLAZGO`. `make test` 1814 passed (`docker compose run --rm dev pytest -q`). Sigue Tramo 10 (registro y cierre; parada de cierre).

## Tramo 10 — Registro y cierre

Fin del tramo: **parada de cierre** (caso 6: `/opsx-archive`, tag y push solo con la orden del operador).

- [x] 10.1 Entrada en `EXPERIMENT-LOG.md`: campañas y params, cotas y tiempos reales, tamaño de las salidas, `w_lin_base` medido (valor y por ventana), % de pares perdidos por bloques y `rmse_pond` y F1 de `metricas.parquet` (valid y test) solo como dato, sin lectura ni recomendaciones. `HALLAZGO:` solo con cifras.
- [x] 10.2 `make test-real` (D45: el change toca el job).
- [x] 10.3 Verificar el criterio de cierre de `proposal.md` punto por punto y anotarlo en el traspaso. Correr `make test`.

> Traspaso: Tramo 10 hecho (10.1–10.3). 10.1: entrada `2026-12-20 - relanzamiento` en `EXPERIMENT-LOG.md` (commit b3e2122; params, cotas, tiempos reales, tamaños, `w_lin_base` 2,0757 / por ventana, bloques 20,24 %, `rmse_pond` y F1 de `metricas.parquet` valid/test como dato, `HALLAZGO:` solo cifras). 10.2: `make test-real` 247 passed en 44m33s (`data/tmp/test_real_relanzamiento.log`; 1814 deselected; 79 warnings). Criterio de cierre verificado punto por punto: 1) regresión con defaults cubierta por los tests (1814 passed en `make test`); 2) smoke 5: `verificacion.json` `{"faltan": [], "vacios": []}`, sin inf/NaN (NaN solo filas sin estado completo, aceptado en Tramo 7), bloques 20,5 % ≤ 30 % (importadas 20,24 %, 13,92–24,29 %); 3) lote `rl-20261219-2354` `COMPLETA`, tiempos dentro de `max_runtime_s` y de cota: khp-modal 14 191 ≤ 43 200 (cota 14 328), khp-ridge 12 809 ≤ 52 200 (17 316), ae-conv 2 786 ≤ 18 000 (5 832), ae-mlp-cal 1 560 ≤ 13 800 (4 536), ae-mlp 1 474 ≤ 15 000 (4 968); 4) importadas con `--con-redes`: 111 redes AE ×3 y 222 ×2, `bloques.json` 37 ventanas y mismas fechas en las 5, `w_lin_base.json` 2,0757 y época 0 en `hp_curvas.json` con mediana `rec`/`lin` igual a `w_lin_base` (17 reales de `test_relanzamiento_real.py` verdes), `@x5` de las 2 Koopman carga con `compare.load_campaign` con métricas al vuelo; 5) `make test` 1814 passed (6m41s) y `make test-real` 247 passed en verde; `EXPERIMENT-LOG.md` con tiempos reales contra cota. Parada de cierre (caso 6): `/opsx-archive`, tag `relanzamiento` y push solo con orden del operador.

## Notas de implementación

