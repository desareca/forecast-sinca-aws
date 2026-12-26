# Tareas — diagnostico-redes

Solo cálculo local en Docker y dashboard. Sin entrenar, sin S3, sin tocar las salidas de los jobs. Cada tramo termina con `make test` en verde y un commit por tarea.

- [x] [OPERADOR] Revisar tramos, paradas y criterio de cierre (ver `proposal.md`).

## Tramo 1 — Atribución: cálculo y script

- [x] 1.1 `calc/atribucion.py`: gradientes integrados (senda recta, base `x=0, c=0`, 32 pasos midpoint; solo `x` si no hay control), decoder recortado a las 6 primeras salidas, grupos de `dmd_shap` según `h`, `m`, `meteo` y `control` de la campaña (MP serie × retardo, meteo por serie, calendario por grupo), media de 3 semillas firmada, tabla `APORTES_COLUMNS` y error de completitud. Tests sintéticos: control lineal exacto (`w·x + v·c`, ≤ 1e-6), Σ aportes = `f(x) − f(base)` y caso AE con control (`m` propio y grupos de calendario).
- [x] 1.2 Carga de las redes del corte final (`koopman_hp.cargar_red` con `dinamica`/`V`/`B`; `aedmd.cargar_red_ae` + `operadores.npz` con `A` y `B`), de `h`, `m`, `entradas`, `meteo`, `control` y `retardos_meteo` de cada campaña (`zona/params.json`; estado `6·h + 5·m`, p. ej. 1104 en `rl-ae-mlp-cal`), y de la ventana `test` desde `validated` (mismo `zona_frame`/`ventana_data` que el job); `B·c` y calendario atribuido cuando hay control (Koopman y `rl-ae-mlp-cal`); guardia de reconstrucción del ensamble del test contra `predictions.parquet` / `predictions_x5.parquet` (≤ 1e-3 µg/m³). Test sintético de la guardia y de AE con calendario.
- [x] 1.3 `scripts/precalc_redes.py [campaña...] [--forzar]` y target `make precalc-redes`: por modelo visible (`<carpeta>` y `<carpeta>@x5`), `precalc.temporal`, `fuentes.json`, solo si falta, frame compartido entre modelos, escribe `atribucion.parquet` y `atribucion.json` (método, pasos, horas, completitud, reconstrucción). Tests sintéticos del script (solo si falta, `--forzar`, fuentes, error de un modelo no corta al resto).
- [x] 1.4 `make test` en verde y commit.

> Traspaso: Tramo 1 listo: `atribucion.py` (IG 32 pasos, 3 semillas, grupos como `dmd_shap`, decoder recortado), carga de redes Koopman/AE con `h`/`m` de `params.json`, guardias de reconstrucción/completitud y `scripts/precalc_redes.py` + `make precalc-redes`. `make test` (vía `docker compose run --rm dev pytest -q`, no hay `make` en el host) 1916 passed. Prueba real en Docker: 6482 h usables, recon ≤ 1,6e-4 µg/m³ y completitud de 32 filas ≤ 0,41 (Koopman) y ≤ 0,13 (AE-cal/conv). Sigue Tramo 2: dinámica de redes; nota: `retardos_meteo` se lee en `info_campana` pero el estado y los grupos meteo usan `m` (`params.m`), iguales en las 7.

## Tramo 2 — Dinámica de redes en formato DMD

- [x] 2.1 `calc/redes_dinamica.py`: Koopman `λ, W = eig(A)` ordenados con `train_modos.ordered_indices`, `Im(λ) ≥ 0`, `Φ = V_r·w[:64]` (984 filas), pesos por serie con `train_modos.pesos_serie(Φ, 6)`; AE sin Φ; ventanas/pares/formas con `familias.*`. Test sintético con sistema lineal conocido (autovalores, Φ y pesos esperados).
- [x] 2.2 Amplitudes sobre `dmdc.train_pairs` (sin quitar bloques de D65), `b = W⁻¹ z0` con `modos.amplitudes`, `|b|²` GEC/resto con `modos.gec_flags` sobre `pos − 1`; `energia.parquet`, `reparto.parquet` y `condicion.json` (Koopman y AE) con las funciones de `calc/modes.py`. Tests comparan contra el cálculo directo.
- [x] 2.3 Integrar en `scripts/precalc_redes.py`: semilla 0 y corte 30, artefactos Koopman (`ventanas`, `pares`, `formas`, `energia`, `reparto`, `condicion`) y AE (`energia`, `reparto`, `condicion`), fuentes con los `.pt` usados. Test: los artefactos se leen con `familias`/`modes` y `reparto` suma 100 por ventana.
- [x] 2.4 `make test` en verde y commit.

> Traspaso: Tramo 2 listo: `redes_dinamica.py` (Koopman λ/W/Φ/pesos, AE sin Φ, amplitudes sobre `dmdc.train_pairs` con `m` de la campaña —48 en `rl-ae-mlp-cal`—, `energia`/`reparto`/`condicion` con `calc/modes.py`) y `scripts/precalc_redes.py` escribe semilla 0 / corte 30 (Koopman: `ventanas`, `pares`, `formas`, `energia`, `reparto`, `condicion`; AE: `energia`, `reparto`, `condicion`) con fuentes de los `.pt` usados. `make test` (docker compose run --rm dev pytest -q): 1922 passed, 282 deselected. Sigue Tramo 3: precálculo real de los 7, cobertura y lectores.

## Tramo 3 — Precálculo real, cobertura y lectores

- [x] 3.1 Correr `make precalc-redes` real sobre los 7 visibles (local, Docker) en **segundo plano, sin timeout**, con la salida a `data/tmp/precalc_redes.log`; no relanzar si se corta (ver AGENTS). Verificar artefactos, `fuentes.json`, completitud/reconstrucción guardadas y `data/precalc/` < 2 GB; poner en el traspaso el resumen (tiempos, completitud y reconstrucción por modelo). Si una guardia falla, anotar y consultar.
- [x] 3.2 `campaigns.zona_info`: leer `h`, `m`, `entradas`, `meteo` y `retardos_meteo` de `zona/params.json` de los `rl-*` (`params.h`, `params.m`, campos de arriba) cuando falten arriba. Tests sintéticos y `real`.
- [x] 3.3 `calc/cobertura.py`: secciones `FAMILIAS` (DMD/DMDc; Koopman con precálculo; AE excluido con motivo `AE: sin V_r, sin Φ por serie`) y `ENERGIA` (DMD/DMDc, Koopman y AE); `DIAGNOSTICO` incluye Koopman y AE con redes. Tests.
- [x] 3.4 `models.py`: claves y `load_*` de `atribucion.parquet/json`, `energia`, `reparto`, `condicion`, `ventanas`, `pares`, `formas` en `data/precalc/<campaña>/` (con `@x5`), `avisar_precalc` con el comando. Tests sintéticos y test `real` de los 7.
- [x] 3.5 `make test` en verde y commit.

> Traspaso: Tramo 3 listo: precálculo real de los 7 en `data/precalc/` (925,8 MB), `zona_info` lee `params.h/m` de los `rl-*`, cobertura con `FAMILIAS`/`ENERGIA` y `DIAGNOSTICO` con redes, y `models.py` con `load_atribucion*`/`ventanas`/`pares` y `comando_precalc`. Precalc real: `rl-ae-mlp` 327 s, `rl-ae-mlp-cal` 457 s, `rl-ae-conv` 262 s, `rl-khp-modal` 82 s y `@x5` 83 s, `rl-khp-ridge` 89 s y `@x5` 83 s; recon ≤ 2,7e-4 µg/m³ y completitud media ≤ 0,235 / máx ≤ 1,801 en los 7, `fuentes.json` presente. `make test` (docker compose run --rm dev pytest -q): 1930 passed, 284 deselected. Sigue Tramo 4: Diagnóstico › Redes.

## Tramo 4 — Dashboard: Diagnóstico › Redes

- [x] 4.1 `pages/modelos/diagnostico.py`: tercera pestaña `Redes` con la tabla de `atribucion.parquet` y las mismas vistas que DMD (mapa salida × entrada, barras por grupo de retardo, propia vs otras, reparto), `avisar_precalc` si falta, caption del método (IG, 32 pasos, base 0, media de 3 semillas, horas del test).
- [x] 4.2 `diagnostico_sidebar` y cobertura: los 7 `rl-*` elegibles en Redes; LightGBM y DMD sin cambios. Tests sintéticos de página y `real` smoke de los 7.
- [x] 4.3 `make test` en verde y commit.

> Traspaso: Tramo 4 listo: pestaña `Redes` en Diagnóstico (tabla de `atribucion.parquet`, mapa salida × entrada, barras por retardo, propia vs otras, reparto y caption del método); DMD mantiene "no es DMD" para los `rl-*`. `make test` (docker compose run --rm dev pytest -q): 1934 passed, 285 deselected; smoke `real` de los 7 en verde con `pct` = 100 por salida. Sigue Tramo 5: Dinámica › Familias y Energía.

## Tramo 5 — Dashboard: Dinámica › Familias y Energía

- [x] 5.1 `filters.dmd_sidebar` y selección para `rl-khp-*` y `rl-ae-*` en Familias y Energía: solo grupo, campaña y (Energía) banda y modo desde `energia.parquet`; sin semilla, corte, momento ni ventana; `@x5` lee `<carpeta>@x5`. DMD/DMDc sin cambios.
- [x] 5.2 `pages/dmd/familias.py`: Koopman con el precálculo en formato DMD (mapa, detalle, forma); AE no aparece (motivo en cobertura) y, si se abre, aviso de que no aplica; caption de semilla 0 y por qué no se promedian semillas.
- [x] 5.3 `pages/dmd/energia.py`: Koopman y AE con Energía del modo, Condición de W y Reparto por banda; sin Empuje del calendario en `rl-*`; captions de semilla 0 y de AE en latente (sin Φ por serie, no comparable en µg/m³).
- [x] 5.4 Tests sintéticos (selector, AE sin `V_r`, sin empuje, semilla 0, `@x5`) y `make test` en verde y commit.

> Traspaso: Tramo 5 listo: selector de redes en Familias y Energía (sin semilla, corte, momento ni ventana; banda y modo desde `energia.parquet`; `@x5` lee su carpeta), Familias con Koopman precargado y AE fuera con aviso, Energía con Koopman/AE en latente y sin empuje, captions de semilla 0. `make test` (docker compose run --rm dev pytest -q): 1940 passed, 285 deselected. Sigue el Cierre: C.1 `make test-real` y smoke real de los 7.

## Cierre

- [x] C.1 `make test-real` en segundo plano (salida a `data/tmp/test_real_diagnostico_redes.log`, sin relanzar si corta) y smoke `real` de las páginas con los 7; anotar completitud y reconstrucción de los 7 en el traspaso.
- [x] C.2 [OPERADOR] Revisar en pantalla (`make dashboard`): Diagnóstico › Redes (7), Dinámica › Familias (4 Koopman) y Energía (4 Koopman + 3 AE en latente), y el criterio de cierre.
- [x] C.3 Con la orden: `/opsx-archive diagnostico-redes`, tag `diagnostico-redes` y push.
- [x] C.4 Arquitecto: actualizar `decisions.md` (D69) y `README.md` con `make precalc-redes`.

> Traspaso: C.1 listo: `make test-real` en segundo plano 286 passed, 1940 deselected (log `data/tmp/test_real_diagnostico_redes.log`); smoke real de Familias (4 Koopman, AE fuera con motivo) y Energía (4 Koopman + 3 AE en latente) en verde, más Diagnóstico › Redes de los 7; actualicé dos tests reales viejos de cobertura (Koopman en Diagnóstico, commit `99a6ec8`). Completitud medio/máx y recon máx (µg/m³): `rl-ae-conv` 0,042/0,527/3,7e-5; `rl-ae-mlp` 0,065/0,820/5,1e-5; `rl-ae-mlp-cal` 0,065/0,836/4,3e-5; `rl-khp-modal` 0,136/1,157/1,6e-4; `rl-khp-modal@x5` 0,041/0,712/2,7e-4; `rl-khp-ridge` 0,120/0,906/5,8e-5; `rl-khp-ridge@x5` 0,235/1,801/4,4e-5. C.2 aprobado y C.4 hecho (arquitecto): MODIFIED "Familias de modos" en el delta de `dashboard-dmd` (persistencia 3/5/10/20/30/37, aviso con la persistencia máxima, Φ = V_r·W[:64] en `rl-khp-*`), D69 en `decisions.md`, `make precalc-redes` en `README.md` y pendiente previo a producción O12 (torch dev/train y test de hash). Falta C.3: `/opsx-archive diagnostico-redes` con la orden del operador.

## Notas de implementación
