# Tareas — dashboard-relanzamiento

Solo dashboard, en local. Sin entrenar, sin S3, sin tocar las salidas de los jobs. Cada tramo termina con `make test` en verde y un commit por tarea.

- [x] [OPERADOR] Revisar tramos, paradas y criterio de cierre (ver `proposal.md`).

## Tramo 1 — Lista de visibles, cobertura y precálculo

- [x] 1.1 `config/dashboard-modelos.json` (20 `visibles` y 6 `sin_selector`) y `calc/visibles.py`: carga, resolución nombre → carpeta más nueva no descartada, `Modelo` (con `familia`), tabla selector → sufijo (`""`, `v0`, `v241`, `x5`, `x5v0`, `x5v241`), etiqueta y avisos de nombres sin carpeta. Tests sintéticos.
- [x] 1.2 `calc/cobertura.py`: reglas por página sobre `Modelo` (design 4); quitar P5, `MOTIVO_CONTROL` y `MOTIVO_ALTERNA*`; la regla DMD que usa `scripts/precalc_dmd.py` no cambia. Tests.
- [x] 1.3 Verificar el precálculo de las 10 DMD/DMDc: cada `data/precalc/<campaña>/` trae los `ARTEFACTOS` de `calc/precalc.py` (SHAP y empuje pueden faltar en log1p o sin calendario). Si falta algo, `make precalc-dmd`. Anotar el resultado en Notas.
- [x] 1.4 Test `real`: los 20 se resuelven a carpeta y traen los archivos de cada versión (`predictions*.parquet` según el sufijo; `zona/calibracion_v0.json` y `calibracion_v241.json` en los 14).
- [x] 1.5 `make test` en verde y commit.

> Traspaso: Tramo 1 listo: `config/dashboard-modelos.json` (20 visibles, 14 con selector), `calc/visibles.py`, cobertura por página sobre `Modelo` y test `real` de los 20; precálculo de las 10 DMD/DMDc verificado sin correr `precalc-dmd`. `make test` 1853 passed. Sigue Tramo 2 (selector y Modelos).

## Tramo 2 — Selector y Modelos

- [x] 2.1 `filters.models_sidebar`: grupo, multiselect de los visibles, selector de calibración bajo cada modelo elegido con selector, radio `Horas` (defecto `Comunes`), memoria entre páginas; devuelve `Seleccion` con `<carpeta>[@sufijo]`. Quitar `Calibrados`, `CALIBRADOS`, `filtrar_calibrados` y las notas Koopman búsqueda / AE `v241`.
- [x] 2.2 Grupos = familias (AE, Koopman, DMD, DMDc, Referencias), sin fecha (`etiqueta_grupo`); la calibración elegida va en la etiqueta de cada modelo en tablas y gráficos (`etiquetas_tabla`, p. ej. `rl-khp-modal · V2+V4+V1`). Sin `@bc` en listados ni etiquetas.
- [x] 2.3 `models.cache_key` y los `load_*` de Modelos aceptan los 6 sufijos; Ventanas con `connectgaps` y sin reindexar a 36 ventanas.
- [x] 2.4 Tests sintéticos de Modelos (Resumen, Ventanas, Test, Época, Episodios, Diagnóstico) con `@x5`, `@v0` y `@x5v241`.
- [x] 2.5 `make test` en verde y commit.

> Traspaso: Tramo 2 listo: selector de visibles con familias y calibración por modelo (memoria entre páginas), etiquetas `modelo · calibración`, `@bc`/`@v241` fuera de listados, Ventanas con `connectgaps` y sin rehacer 36. Tests sintéticos de `@x5`/`@v0`/`@x5v241` en las 6 páginas de Modelos. `make test` 1875 passed. Sigue Tramo 3, que abre en 3.0 `[OPERADOR]`.

## Tramo 3 — Calibración: Resumen

- [x] 3.0 [OPERADOR] Revisar Modelos en pantalla (`make dashboard`): los 20, el selector y las etiquetas. Si hay ajustes, se anotan antes de seguir; el operador puede decir "sigue".
- [x] 3.1 `calc/calibracion.py` por (modelo, versión): 14 modelos, 3 versiones, cifras de `compare` en horas comunes de las tres (`rmse_pond`, F1, `fn`, `fp`, `rmse`, `sesgo`, `sesgo_picos`, `recall`, `precision`; valid y test) y Δ con IC (`bootstrap_diferencia`, semilla 0, 1000 réplicas). Retirar roles, G2 y veredicto D65.
- [x] 3.2 `filters.calibracion_sidebar`: multiselect de los 14 con memoria propia.
- [x] 3.3 Página `calibracion/resumen.py` con la tabla por versión y los Δ con IC.
- [x] 3.4 Tests sintéticos (versiones, horas comunes, Δ = 0 con IC que incluye 0, métricas) y un test `real` de `rmse_pond` y F1 contra `calibracion-offline.parquet` (±0,01).
- [x] 3.5 `make test` en verde y commit.

> Traspaso: Tramo 3 listo: `calc/calibracion.py` por (modelo, versión) con cifras de `compare` en horas comunes de las tres y Δ con IC; selector de los 14 con memoria; página Resumen con tabla por versión y Δ; test `real` contra `calibracion-offline.parquet` (±0,01) en verde. `make test` 1873 passed. Sigue Tramo 4 (Coeficientes, Bloques y Series).

## Tramo 4 — Calibración: Coeficientes, Bloques y Series

- [x] 4.1 `calc/coeficientes.py` y página: `a`, `b`, `c` desde `zona/calibracion_v0.json` y `calibracion_v241.json`; un bloque por modelo con ventana, serie y semilla/combo propios (claves por modelo); `@x5` fija `x5_sigmoide`. Sin G2 ni épocas.
- [x] 4.2 `calibracion/bloques.py`: desde `zona/bloques.json`; DMD/DMDc con `no aplica: calibra con todo el train`; altura de tabla según filas.
- [x] 4.3 `calc/series_calibracion.py` y `calibracion/series.py`: observado, sin calibrar, V0 y V2+V4+V1 por modelo, con controles propios; observado claro sobre el fondo oscuro (hoy `#111827`).
- [x] 4.4 Tests sintéticos (combo por entrada, controles por modelo, DMD sin bloques, cuatro trazas, color del observado) y retiro de los tests de roles.
- [x] 4.5 `make test` en verde y commit.

> Traspaso: Tramo 4 listo: Coeficientes por modelo (V0/V2+V4+V1, controles propios, combo fijo por `@x5`/`x1_sigmoide`), Bloques desde `zona/bloques.json` con altura por filas, Series con observado claro, sin calibrar, V0 y V2+V4+V1 y controles por modelo; roles, G2 y tests viejos retirados. `make test` 1873 passed. Sigue Tramo 5 (Dinámica: AE en Espectro y Estabilidad).

## Tramo 5 — Dinámica: cobertura, AE en Espectro y Estabilidad

- [x] 5.1 `filters.dmd_sidebar` sobre los visibles (sin selector de calibración; `@x5` como combo); Espectro y Estabilidad abren en el corte final y su momento.
- [x] 5.2 `calc/ae_modos.py`: autovalores de la `A` de `operadores.npz` por ventana y semilla en el formato de `hp_modos`, vía `hp_modos.preparar`; rama AE del selector (semilla, sin familia, corte ni momento).
- [x] 5.3 Espectro y Estabilidad aceptan AE con aviso de que no hay peso por serie ni bootstrap; cobertura por página y motivos de Resumen, Energía y Familias (solo DMD/DMDc).
- [x] 5.4 Resumen de Dinámica con altura según el número de filas.
- [x] 5.5 Tests sintéticos (A diagonal 0,9 y 0,5; corte final; `@x5`; cobertura) y `make test` en verde y commit.

> Traspaso: Tramo 5 listo: `dmd_sidebar` sobre los visibles con `@x5` como combo fijo y corte final por defecto; AE en Espectro y Estabilidad desde `operadores.npz` (semilla, aviso sin peso ni bootstrap); Resumen con altura por filas. Tests sintéticos de autovalores, corte final, `@x5`, AE en páginas y cobertura; `make test` 1881 passed. Sigue Tramo 6 (Linealidad).

## Tramo 6 — Dinámica: Linealidad

- [x] 6.1 `calc/linealidad.py`: referencia `Σ quieto / Σ den_lin` en lugar de `den_lin` crudo.
- [x] 6.2 ρ de las 10 DMD/DMDc desde `data/comparacion/rho-dmd-offline.parquet` (`√(Σ num / Σ quieto)` por `version`, tramo, zona y `k`), sin referencia `den_lin`.
- [x] 6.3 Página Linealidad con los 17 modelos (DMD/DMDc, `rl-khp-*` con `@x5`, `rl-ae-*`): selector propio y brecha de `hp_corte` donde exista.
- [x] 6.4 Tests sintéticos (referencia 0,5 con `quieto` 2 y `den_lin` 4; ρ de DMD; `@x5`) y test `real` de carga de los 17.
- [x] 6.5 `make test` en verde y commit.

> Traspaso: Tramo 6 listo: Linealidad con los 17 modelos (10 DMD/DMDc desde `rho-dmd-offline` por versión, Koopman `@x5` y AE desde `hp_linealidad`); referencia Σ quieto / Σ den_lin; `@x5` filtra combo en `hp_linealidad` y `hp_corte`; brecha donde exista `hp_corte`. Tests sintéticos (referencia 0,5, DMD, `@x5`) y real de los 17; `make test` 1884 passed. Sigue Tramo 7 (AE: lectores, selector y Reconstrucción).

## Tramo 7 — AE: lectores, selector y Reconstrucción

- [x] 7.1 `calc/ae.py`: lectores de `hp_reconstruccion.parquet` (corte final y ensamble por defecto; combo en `@x5`), `hp_curvas.json` y `configs.json`; eliminar los del formato viejo con sus tests.
- [x] 7.2 Selector de AE: 7 entradas (3 `rl-ae-*` y 4 `rl-khp-*`), cobertura `sin hp_curvas`, memoria de grupo y campañas.
- [x] 7.3 Página Reconstrucción sobre `hp_reconstruccion` (valid y test, error mensual); abre con todas las campañas del grupo.
- [x] 7.4 Tests sintéticos (corte y ensamble por defecto, combo `@x5`, grupo completo) y `make test` en verde y commit.

> Traspaso: Tramo 7 listo: `calc/ae.py` lee `hp_reconstruccion` (corte final y ensamble, combo `@x5`), `hp_curvas.json` y `configs.json`, y se retiraron los lectores viejos con sus tests; selector AE con los 7 visibles, cobertura `sin hp_curvas`, memoria y Reconstrucción con valid/test y grupo completo. Entrenamiento y Configs ya leen los formatos nuevos (pulido en Tramo 8). `make test` 1881 passed (pytest en Docker). Sigue Tramo 8.

## Tramo 8 — AE: Entrenamiento y Configs

- [x] 8.1 `ae/entrenamiento.py` desde `hp_curvas.json`: pérdidas por época, época 0 y `curva_pre` de Koopman; `pred` vacío con β 0.
- [x] 8.2 `ae/configs.py` desde `configs.json` (`elegida`, `configs`, `sin_eleccion`), sin campos de la búsqueda GEC.
- [x] 8.3 Tests sintéticos (31 entradas con época 0 y `curva_pre`; 30 sin época 0; configs de una fila) y test `real` de carga de los 7.
- [x] 8.4 `make test` en verde y commit.

> Traspaso: Tramo 8 listo: Entrenamiento con combo fijo por entrada (`@x5` → `x5_sigmoide`), épocas 1..30 en AE y 0..30 con `curva_pre` en Koopman, `pred` vacío con β 0; Configs ya leía `configs.json` sin campos GEC desde 7.1 (sin cambios). Tests sintéticos y `real` de carga de los 7 en verde (2 passed). `make test` 1881 passed. Sigue Cierre: C.1 `EXPERIMENT-LOG`, C.2 `make test-real` en segundo plano y C.3 `[OPERADOR]`.

## Cierre

- [x] C.1 Registrar en `EXPERIMENT-LOG.md` la lista de visibles, lo que queda oculto y cómo editarla (`config/dashboard-modelos.json`).
- [x] C.2 `make test-real` en segundo plano desde el inicio (`background`, sin timeout), con la salida a `data/tmp/test_real_dashboard_relanzamiento.log`; resumen del resultado en el traspaso (no relanzar si corta: ver AGENTS). Smoke `real` de los 20 en Modelos, Calibración, Dinámica (17) y AE (7); anotar las cifras vistas y comprobar los 7 arreglos de la revisión.

> Traspaso: `test-real` 282 passed en 40:43 (log `data/tmp/test_real_dashboard_relanzamiento.log`); los 16 fallos del primer intento eran tests `real` viejos con campañas ocultas/API previa y se actualizaron a los visibles. Smoke real 57/57 checks (`data/tmp/smoke_dashboard_relanzamiento.json`): 20 visibles (14 con selector, 14 etiquetas con calibración), Calibración 14×3 versiones vs offline dif máx 0,005, Dinámica 17 y AE 7, y los 7 arreglos verificados (connectgaps 20/20; observado `#f9fafb`; corte final 30; referencia quieto/den_lin; alturas por filas; grupo completo en Reconstrucción: 7/3/4). `make test` 1881 passed. Sigue C.3 `[OPERADOR]`.

- [x] C.3 [OPERADOR] Revisar en pantalla (`make dashboard`) y el criterio de cierre; ordenar `/opsx-archive` y el push.
- [x] C.4 Con la orden: `/opsx-archive dashboard-relanzamiento`, tag `dashboard-relanzamiento` y push.

## Notas de implementación

- 1.3: las 10 DMD/DMDc visibles (D67) traen completos los artefactos de `calc/precalc.py` según `plan`; SHAP y empuje faltan solo donde corresponde (log1p y sin calendario). No se corrió `make precalc-dmd`.
- C.3: Episodios solo cubre valid y su franja diaria parece mal dibujada; Test une huecos con rectas.
- C.3 pendientes para un change posterior (sin reentrenar, desde las redes guardadas del corte final): aportes por serie de Koopman/AE en Diagnóstico (atribución) y Familias/Energía de Koopman vía bloque lineal (Φ = V_r·w).

