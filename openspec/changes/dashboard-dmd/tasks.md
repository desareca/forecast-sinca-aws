Change exploratorio (D13): tramos base 1-6, `## Iteraciones` abierta, Tramo 7 (verificación inicial, hecho), Tramos 8-9 (página nueva "Familias", D37) y cierre (Tramo 10). Reglas en `AGENTS.md` ("Changes exploratorios"). Tag al cerrar: `010-dashboard-dmd`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test`. Solo lectura de `data/training/` y `data/validated/`; todo es local. Decisiones D33–D36 en `decisions.md`; detalle en `design.md`.

## Tramo 1 — Cálculo de modos y tests

- [x] 1.1 Campañas aptas: agregar `listar_dmd` a `dashboard/calc/campaigns.py` (las de `listar` con `zona/modos.parquet`; la pestaña DMD usa `zona/operadores.npz`). Fixture sintético de `zona/` en `tests/dashboard/conftest.py` (design 9): `modos.parquet` con pocas ventanas y una con réplicas, `modos_temporada.parquet`, `configs.json` y `operadores.npz` chico. Tests: campaña sin `modos.parquet` no aparece; descartada tampoco.
- [x] 1.2 Crear `dashboard/calc/modes.py` (design 3): banda por período (diario 22–26, semidiario 11–13, lento > 72 h o λ real, resto "otras"), marca `|λ| > 1` y modo k de la banda por `|λ|` descendente. Tests en los bordes (21.9, 22, 26, 26.1, 11, 13, 72.1, λ real) y orden 0.90 / 0.99 / 0.95.
- [x] 1.3 En `modes.py`: p5–p95 del bootstrap del modo elegido (misma regla por réplica, omite réplicas sin ese modo, devuelve `n`). Tests con réplicas conocidas y una réplica sin el modo.
- [x] 1.4 En `modes.py`: GEC/resto del modo elegido y reparto de energía por banda en % (solo Im ≥ 0; suma 100 % por ventana). Tests con energías conocidas.
- [x] 1.5 En `modes.py`: número de condición de `W` desde `operadores.npz` (`eig(K)` alineada con `modos.ordered_indices`). Test: `K` con autovectores ortogonales da 1. Cargas con `st.cache_data` en `dashboard/models.py` (clave: campaña y `mtime`).
- [x] 1.6 Crear `dashboard/calc/dmd_summary.py` (design 6): una columna por campaña con las cifras de la ventana `test` (configuración elegida, modo 1 diario: `|λ|`, vida media y período; nº de modos diarios, nº con `|λ| > 1`, condición, GEC/resto), más el rango mín–máx de `|λ|` del modo 1 diario en las 36 ventanas valid. Sin medianas. Test con el fixture: `|λ|` del test 0.97 y rango 0.90–0.99. `make test` en verde.

> Traspaso: Tramo 1 hecho (1.1-1.6): `listar_dmd` con `zona/modos.parquet` (o `operadores.npz`), fixture DMD en `training/` del conftest, `calc/modes.py` (bandas por período con Im ≥ 0, modo k por |λ|, p5-p95 del bootstrap, GEC/resto y reparto por banda, condición de W) y `calc/dmd_summary.py` (cifras del test por campaña, rango valid). `pytest -q`: 466 passed. Nota: el fixture DMD (`dmd-20260101-0000`) se sumó a `training/`, por eso `test_fixture_training_lista_el_baseline` ahora incluye esa campaña. Sigue el Tramo 2 (sección DMD, filtros y Resumen).

## Tramo 2 — Sección, filtros y Resumen

- [x] 2.1 Crear el paquete `pages/dmd/` con `resumen`, `espectro`, `estabilidad` y `energia` como esqueleto (`TITLE`, `RANGO = "completo"` y `render()` que llama a `dmd_sidebar()` y muestra el título). Registrarlas en la sección "DMD" (reemplazan el placeholder `fase4` y su "próximamente") y actualizar el test del registro. El smoke las recorre con el fixture.
- [x] 2.2 Agregar a `filters.py` `dmd_sidebar()` (design 8): selectbox de campaña, **banda** (diario, semidiario, lento) y modo de la banda (defecto 1), familia y semilla solo si hay más de un valor, con claves fijas. Espectro agrega el filtro de **ventana** (las 37). Sin campañas aptas: `st.info`.
- [x] 2.3 Página Resumen: tabla con las campañas aptas en columnas (`dmd_summary`), cifras del test y fila del rango valid.
- [x] 2.4 Tests: el selector solo ofrece campañas con `zona/modos.parquet`; familia y semilla aparecen solo con más de un valor; smoke de las 4 páginas. `make test` en verde.

> Traspaso: Tramo 2 hecho (2.1-2.4): sección "DMD" con las 4 páginas registradas (reemplaza Fase 4; se borró `proximamente.py`), `filters.dmd_sidebar()` (campaña, banda, modo, familia y semilla solo con más de un valor, ventana solo en Espectro; claves fijas con saneo de opciones) y Resumen con `dmd_summary` (una columna por campaña apta). `pytest -q`: 476 passed.
> Nota: los commits salieron 2.2 → 2.1 → 2.3 → 2.4 para que cada uno quedara con los tests en verde. Sigue el Tramo 3 (Espectro y Estabilidad).

## Tramo 3 — Espectro y Estabilidad

- [x] 3.1 Página Espectro: λ de la ventana elegida en el plano complejo, círculo unitario, color por banda y `|λ| > 1` marcado. Datos desde `calc/modes.py`.
- [x] 3.2 En Espectro: λ de las réplicas del bootstrap en gris, solo en `2023-01`, `2025-01` y `test`.
- [x] 3.3 Página Estabilidad: `|λ|` y período del modo elegido por ventana (línea sobre las 36 ventanas valid y el test), con banda GEC como en Ventanas de Modelos.
- [x] 3.4 En Estabilidad: p5–p95 del bootstrap en `2023-01`, `2025-01` y `test`, con el n usado. Tests de los cálculos nuevos y smoke. `make test` en verde.

> Traspaso: Tramo 3 hecho (3.1-3.4): Espectro con λ por banda, círculo unitario, inestables marcados y réplicas en gris (solo 2023-01/2025-01/test); Estabilidad con |λ| y período por ventana, franjas GEC y p5–p95 del bootstrap con n. `calc/modes.py` suma `ventanas`, `replicas`, `BOOTSTRAP_VENTANAS` y `estabilidad`. `pytest -q`: 481 passed. Sigue el Tramo 4 (Energía y método).

## Tramo 4 — Energía y método

- [x] 4.1 Página Energía y método: GEC y resto del modo elegido por ventana.
- [x] 4.2 Condición de la matriz de modos por ventana (escala log).
- [x] 4.3 Reparto de energía por banda (%), barras apiladas por ventana.
- [x] 4.4 Smoke de la página con el fixture y con `data/training/` real (se salta si no existe). `make test` en verde.

> Traspaso: Tramo 4 hecho (4.1-4.4): `calc/modes.py` suma `energia_modo` y `reparto_ventanas`; la página Energía y método grafica GEC/resto apilado por ventana, la condición de W en escala log y el reparto por banda (%). Smoke con fixture y con las 2 campañas reales (se salta si faltan). `pytest -q`: 485 passed. Sigue el Tramo 5 (SHAP lineal DMD).

## Tramo 5 — SHAP lineal DMD: cálculo, test y caché

- [x] 5.1 Crear `dashboard/calc/dmd_shap.py` (design 7): carga de la ventana `test` desde `data/validated/` con `Store` y la media y desviación de `operadores.npz`; matriz `A` y SHAP por grupo serie × retardo, con valor base en el estado 0 (z-score). Verificar primero que `sinca.train.dmd` y `zona_frame` se importan sin el extra `train`; si no, anotarlo y avisar.
- [x] 5.2 Test de suma: Σ SHAP + media de la serie = `y_pred` del test (`dmd.predict` sobre las mismas filas, tolerancia ≈ 1e-6), con el fixture y con la campaña real si existe en `data/` (se salta si no).
- [x] 5.3 Caché con `st.cache_data` (clave: campaña y `mtime` de `operadores.npz`); medir el tiempo con `data/` real y anotarlo en el traspaso. `make test` en verde.

> Traspaso: Tramo 5 hecho (5.1-5.3): `calc/dmd_shap.py` (`A = U(U[:6]·ΣK^n/24)^T`, SHAP por serie × retardo 0-5/6-23/24-47/48-71 h, base = media del train) y `models.load_shap` con `st.cache_data` (campaña + `mtime` de `operadores.npz`). Test: Σ SHAP + media = `dmd.predict` (atol 1e-6) con el fixture y las 2 campañas reales. Frío 26-28 s, cacheado 0,005 s; `pytest -q`: 491 passed. Sigue el Tramo 6 (agregados, pestañas y gráficos de importancia).

## Tramo 6 — Agregados, pestañas y gráficos de importancia

- [x] 6.1 En `dmd_shap.py`: agregados por salida × grupo (% por salida y µg/m³), por serie de entrada (suma de retardos), por retardo (0–5, 6–23, 24–47, 48–71 h) y tabla propia vs otras 5. Tests: el % suma 100 por salida y hay 4 grupos con `h = 72`.
- [x] 6.2 Pestañas LightGBM/DMD en `pages/modelos/diagnostico.py`: el contenido actual pasa sin cambios a LightGBM; DMD lista solo campañas con `zona/operadores.npz` y avisa si no hay. Test de regresión: LightGBM sigue igual con el fixture.
- [x] 6.3 Gráficos de DMD: heatmap salida × entrada (%), barras por retardo, tabla propia vs otras 5 y nota de una línea con las diferencias frente a LightGBM (SHAP exacto por grupo serie × retardo, sobre el test; LightGBM: ganancia por variable, por serie). Smoke con el fixture. `make test` en verde.

> Traspaso: Tramo 6 hecho (6.1-6.3): `calc/dmd_shap.py` suma `aportes` (mean|SHAP| por salida × entrada × retardo, % y µg/m³), `por_entrada`, `por_retardo` y `propia_vs_otras`; Diagnóstico tiene pestañas LightGBM/DMD (LightGBM intacto) y la pestaña DMD grafica heatmap salida × entrada, barras por retardo, tabla propia vs otras 5 y la nota frente a LightGBM. Sin `validated/` la pestaña avisa con `st.error`, no rompe. `pytest -q`: 498 passed.
> Sigue el Tramo 7 (cierre): 7.1 con las 2 campañas reales y luego las paradas `[OPERADOR]` 7.2 y 7.4.

## Iteraciones

> Reglas en `AGENTS.md` ("Changes exploratorios"). El operador agrega ítems abajo con el formato `- [ ] I<n> [<página o módulo>] <qué>`; el implementador toma 1 a 3 por sesión, en orden, un commit por ítem y `make test` en verde. Una página nueva, una fuente de datos o una dependencia nueva pasa por el arquitecto. Tras unos 4 ítems hechos, el implementador pregunta si seguir o cerrar. Las iteraciones no cambian el criterio de cierre.

- [x] I1 [espectro] Forma de los modos por serie: mostrar el peso por serie del modo elegido (`peso_<slug>` de `modos.parquet`, ya calculado; no se recalcula Φ). (`38126d2`)
- [x] I2 [estabilidad] Panel 3: similitud de forma del modo elegido con la ventana anterior (test vs 2025-12). Φ = U_r·W de eig(K) en operadores.npz, alineado con ordered_indices, Im ≥ 0. Similitud = |vdot(Φa,Φb)|/(‖Φa‖·‖Φb‖), eje 0–1. Calc en dashboard/calc con test. (`77631d4`)
- [x] I3 [espectro] Aspecto fijo del círculo unitario: se probó sin `scaleanchor` y salía elipse (Streamlit estira el gráfico al ancho del contenedor), así que queda como estaba. Solo se agrega un test que fija `scaleanchor`. (`8b650fe`)

## Tramo 7 — Verificación inicial (hecho)

- [x] 7.1 Correr las 4 páginas y la pestaña DMD con las 2 campañas DMD reales (`dmd-sin-pesos-20261129-0125` y `dmd-con-pesos-20261129-0127`, runner del smoke con `SINCA_DATA_DIR=data`) y anotar tiempos y errores.
- [x] 7.2 [OPERADOR] Levantar el dashboard, recorrer la sección DMD y la pestaña DMD de Diagnóstico y agregar a `## Iteraciones` los ítems que quiera:
  ```powershell
  docker compose up dashboard   # http://localhost:8501
  ```
- [x] 7.3 Verificar el criterio de cierre y dejarlo escrito en el traspaso: (1) las 4 páginas y la pestaña DMD cargan las 2 campañas sin error; (2) Σ SHAP + media = `y_pred` del test (con datos reales); (3) `make test` en verde.
- [x] 7.4 (movido al 10.4 por la página Familias) Confirmar el cierre.

> Traspaso: tramo 7 hecho; 7.4 pasa al 10.4 porque el operador sumó la página Familias (Tramos 8-9). Criterio de cierre: (1) las 4 páginas y la pestaña DMD cargan las 2 campañas sin error (Resumen 12,5/4,7 s, Espectro 0,4 s, Estabilidad 1,6 s, Energía 1,2–1,6 s, Diagnóstico DMD 27 s frío; solo avisos de `use_container_width`); (2) Σ SHAP + media = `y_pred` del test con las 2 campañas reales (test sin saltos); (3) `pytest -q`: 504 passed. Iteraciones I1 e I2 hechas (`38126d2`, `77631d4`): peso por serie del modo en Espectro y panel de similitud de forma con la ventana anterior en Estabilidad (test vs 2025-12 ≈ 1,00 en las 2 campañas). Falta que el operador confirme el cierre (ahora 10.4).

## Tramo 8 — Familias: cálculo y test

> Nota: "familia" ya existe en `modos.parquet` (familia de modelo, `dmd`). Aquí es otra cosa (cadena de modos entre ventanas): en código usar `cadena`/`Cadena`, y en pantalla "familia de modos". Detalle del método en `design.md` (10) y D37.

- [x] 8.1 Crear `dashboard/calc/familias.py`: Φ por ventana con `modes.formas_complejas`, solo los modos con Im ≥ 0 y cada columna normalizada a norma 1. Para cada par de ventanas consecutivas (las 37, `test` al final): similitud `|Φaᴴ·Φb|` de todos contra todos y emparejamiento 1 a 1 con `scipy.optimize.linear_sum_assignment` (maximiza; rectangular si los conteos difieren). Resultado independiente del umbral: pares `(ventana, i, j, similitud)`. scipy 1.18.1 ya está en la imagen (viene con lightgbm); como el código lo importa directo, **se declara en el extra `dashboard` de `pyproject.toml`** (`"scipy>=1.11"`). No instala nada nuevo: verificar que `import scipy` sigue andando en `dev` y `dashboard` (el rebuild de la imagen es opcional). Commit aparte: `chore(deps): declara scipy en dashboard`.
- [x] 8.2 En `familias.py`: armar las cadenas dado un umbral (par con similitud ≥ umbral continúa la familia; si no, el modo empieza otra). Por familia: miembros por ventana (`k`, |λ|, período), persistencia (nº de ventanas), |λ| medio, ángulo medio y serie dominante (mayor peso medio, `train.modos.pesos_serie` sobre las 6 filas del instante `t`). Filtros: persistencia mínima y |λ| medio mínimo. **Numeración estable:** `n` se asigna sobre la lista completa del umbral elegido (antes de los filtros), ordenada por persistencia descendente, luego |λ| medio descendente y, para desempatar, ángulo medio ascendente; así la misma familia conserva su `F<n>` al mover persistencia y |λ| medio (solo cambia con el umbral). Los filtros se aplican después, sin renumerar. Orden de presentación (Mapa y selector): de la más lenta a la más rápida (ángulo medio ascendente; λ real primero), con el `n` ya asignado. Etiqueta `F<n> · período · serie dominante` (λ real: "tendencia" en vez de período).
- [x] 8.3 En `familias.py`: salidas para las vistas. Mapa (familias × ventanas con |λ|, NaN si no existe y período para el hover); detalle (|λ|, período y peso por serie por ventana); forma (parte real de Φ con la fase alineada a su mayor componente, `Re(Φ·e^{-i·arg Φ[argmax|Φ|]})`, reshape `(filas/6, 6)` con el bloque de `t` primero, escala relativa dividiendo por el máximo absoluto común).
- [x] 8.4 Caché en `dashboard/models.py` (`st.cache_data`; clave: campaña y `mtime` de `operadores.npz`): Φ y emparejamientos. Umbral, numeración y filtros se aplican después, sin recalcular Φ ni los emparejamientos. Medir el tiempo en frío con `data/` real y anotarlo en el traspaso.
- [x] 8.5 Tests con fixture sintético armado en el propio test (K y U chicos a mano, no el de `conftest`): un modo que se mantiene en todas las ventanas y otro que cambia de forma en una ventana con similitud ≈ 0,85 (con umbral 0,8 sigue; con 0,9 y 0,95 se corta y nace otra familia). Además: el emparejamiento es 1 a 1; persistencia y |λ| medio filtran; orden lento → rápido; el `F<n>` de una familia no cambia al mover los filtros (sí con el umbral); desempate por |λ| medio y luego ángulo; la forma no cambia al multiplicar Φ por `e^{iθ}`; el reshape pone el bloque de `t` primero. `make test` en verde.

> Traspaso: Tramo 8 hecho (8.1-8.5): `calc/familias.py` (Φ normalizado con Im ≥ 0, pares 1 a 1 con scipy, cadenas por umbral con `F<n>` estable, mapa/período/detalle/forma) y `models.load_familias` cacheado por campaña y `mtime` de `operadores.npz`; scipy 1.18.1 ya estaba en `dev` y `dashboard` (se declara en el extra, sin rebuild). Con las 2 campañas reales: frío 1,0-1,1 s y cache 0,01 s; sin pesos 14/9/5 familias en las 37 con umbral 0,8/0,9/0,95 y con pesos 5 con 0,9 (calza con D37, ya verificado a mano). `pytest -q`: 521 passed. Sigue el Tramo 9 (página Familias).

## Tramo 9 — Familias: página

- [x] 9.1 Crear `pages/dmd/familias.py` (`TITLE = "Familias"`, `RANGO = "completo"`) y registrarla como 5ª de la sección DMD, entre Estabilidad y Energía y método; actualizar el test del registro y el smoke. Barra lateral: solo la campaña (`dmd_sidebar` sin banda ni modo: agregar un parámetro, sin duplicar el selector). Filtros en la página, con claves fijas: umbral (0,8 / 0,9 / 0,95; defecto 0,9), persistencia mínima (10 / 20 / 30 / 37; defecto 30) y |λ| medio mínimo (slider 0,50–1,00, paso 0,01, defecto 0,85). Sin familias tras los filtros: `st.info`.
- [x] 9.2 Vista Mapa: heatmap con familias en filas (de la más lenta a la más rápida, con su etiqueta), ventanas en columnas, color = |λ| y vacío si no existe; hover con el período.
- [x] 9.3 Vista Detalle: selector de familia (etiqueta `F<n> · período · serie dominante`); |λ| y período por ventana; peso por serie por ventana (barras apiladas, colores como en Datos → Series).
- [x] 9.4 En Detalle: Forma. Selector de ventana entre las de la familia (defecto: la última) y 6 curvas de 0 a 71 h atrás (el eje usa `filas/6` horas), escala relativa. Smoke de la página con el fixture y con `data/training/` real (se salta si no existe). `make test` en verde.

> Traspaso: Tramo 9 hecho (9.1-9.4): `pages/dmd/familias.py` registrada 5ª (entre Estabilidad y Energía y método), barra lateral solo con la campaña (`dmd_sidebar(con_modo=False)`), filtros en la página (umbral, persistencia y |λ| medio con claves fijas), Mapa (heatmap con período en el hover), Detalle (|λ|, período y peso por serie apilado) y Forma (6 curvas, ventana por defecto la última). Smoke con fixture y con las 2 campañas reales; `pytest -q`: 525 passed. Sigue el Tramo 10 (10.1 contraste D37, 10.2 [OPERADOR], 10.3 criterio y 10.4 cierre).

## Tramo 10 — Cierre

- [x] 10.1 Con las 2 campañas DMD reales: cargar las 5 páginas y la pestaña DMD sin error; anotar tiempos. Contrastar los recuentos del hallazgo de D37, con persistencia 37 y el slider de |λ| medio **en 0,50** (sin filtro): sin pesos, familias presentes en las 37 ventanas con umbral 0,8 / 0,9 / 0,95 → 14 / 9 / 5 (con 0,9 y |λ| ≥ 0,85 también 9: las 9 tienen |λ| medio > 0,95); con pesos y 0,9 → 5 (con |λ| medio ≥ 0,85 → 3). Si no calzan, anotar las cifras obtenidas y la configuración usada como `HALLAZGO:`, sin cambiar el criterio ni el método.
- [x] 10.2 [OPERADOR] Levantar el dashboard, recorrer Familias (Mapa y Detalle) y agregar a `## Iteraciones` los ítems que quiera:
  ```powershell
  docker compose up dashboard   # http://localhost:8501
  ```
- [x] 10.3 Verificar el criterio de cierre y dejarlo escrito en el traspaso: (1) las 5 páginas y la pestaña DMD cargan las 2 campañas sin error; (2) Σ SHAP + media = `y_pred` del test (con datos reales); (3) `make test` en verde.
- [x] 10.4 [OPERADOR] Confirmar el cierre. Después, el arquitecto lleva los `HALLAZGO:` nuevos a `decisions.md`, actualiza `README.md` y el spec, y el implementador corre `/opsx-archive` y crea el tag `010-dashboard-dmd`.

> Traspaso: tramo 10 hecho salvo la confirmación del operador (10.4). Criterio de cierre: (1) las 5 páginas y la pestaña DMD cargan las 2 campañas reales sin error (10.1; Espectro re-verificado tras I3); (2) Σ SHAP + media = `y_pred` del test en las 2 campañas reales (`test_suma_con_datos_reales`, atol 1e-6); (3) `pytest -q`: 526 passed. I3 [espectro] revertida (`8b650fe`): Streamlit estira el gráfico al ancho del contenedor, así que sin `scaleanchor` el círculo se ve elipse; queda el zoom con aspecto fijo y un test que lo fija. Lo probado sin `scaleanchor` y el área cuadrada se borró. Recuentos de D37 calzan (notas).

## Notas de implementación

- HALLAZGO: `sinca.train.dmd` se importa sin el extra `train`; `sinca.train.zona_frame` no, porque importa `train.config` y este importa `lgbm` (lightgbm). El dashboard ya usaba `train.config` y la imagen dev instala `train`, así que no bloquea.
- El SHAP del test da 6966 horas con `h = 72` en las 2 campañas reales (fuera quedan las filas con estado no finito o `t` interpolada).
- El fixture DMD subió `r` de 4 a 7 (K y U con 7 modos) para que el `k` de `modos.parquet` calce con las columnas de Φ en el panel de similitud; actualiza la fila de configuración del Resumen ("r=7").
- `modes.formas_complejas` castea `U` a complex (antes a float): con `U` real el resultado no cambia; permite que los tests de familias armen Φ exacto con `U = Φ·W^-1`.
- Familias no recalcula Φ ni los pares al mover umbral, persistencia o |λ| mínimo: solo el umbral cambia las cadenas y, con eso, el `F<n>`.
- Recuentos de D37 con `data/` real (persistencia 37, |λ| medio 0,50): sin pesos, umbral 0,8/0,9/0,95 → 14/9/5 familias en las 37 ventanas; con pesos y 0,9 → 5. Calza con el hallazgo; el contraste formal queda en 10.1.
- El fixture DMD trae 4 ventanas y la página Familias ofrece persistencia mínima 10/20/30/37: con el fixture siempre queda el `st.info` de "sin familias". El smoke con fixture cubre la barra lateral y los filtros; Mapa, Detalle y Forma se ejercitan en el smoke con `data/training/` real (se salta si no existe).
- 10.1 con `data/` real (AppTest, `SINCA_DATA_DIR=data`), sin errores en las 2 campañas: Resumen 5,3/3,1 s, Espectro 0,5/0,4 s, Estabilidad 2,2/2,2 s, Familias 1,9/1,7 s, Energía 2,6/7,3 s, pestaña DMD de Diagnóstico 30,9/30,0 s (SHAP en frío).
- 10.1 recuentos de D37 con `data/` real (persistencia 37): sin pesos con |λ| ≥ 0,50 y umbral 0,8/0,9/0,95 → 14/9/5; con 0,9 y |λ| ≥ 0,85 → 9. Con pesos: 0,9 y |λ| ≥ 0,50 → 5; 0,9 y |λ| ≥ 0,85 → 3 (y 0,8/0,95 dan 7/3). Calza con el hallazgo; sin `HALLAZGO:` nuevo.

