Change exploratorio (D13): tramos base 1-5, `## Iteraciones` abierta y cierre (Tramo 6). Reglas en `AGENTS.md` ("Changes exploratorios"). Tag al cerrar: `012-dashboard-dmd-entradas`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test`. Solo lectura de `data/training/` y `data/validated/`; todo es local. Decisión D43 en `decisions.md`; detalle en `design.md`. Los tests con las 8 campañas reales (2 de 009 y 6 de 011) se saltan si no están en `data/training/`.

Las 8 campañas: `dmd-sin-pesos-20261129-0125`, `dmd-con-pesos-20261129-0127`, `dmd-base-sin-pesos-20261202-0014`, `dmd-meteo-sin-pesos-20261202-0015`, `dmd-meteo-con-pesos-20261202-0017`, `dmd-cal-sin-pesos-20261202-0027`, `dmd-cal-con-pesos-20261202-0031` y `dmd-meteo-cal-sin-pesos-20261202-0002`.

## Tramo 1 — Guardia fuera, params y Resumen

- [x] 1.1 `calc/campaigns.py` (design 1): quitar `_usa_meteo` y su filtro en `listar_dmd`; agregar `zona_info(folder) -> ZonaInfo(entradas, h, dim_estado, meteo, control)` desde `zona/params.json` (sin `entradas` = 009: `()` y `dim_estado` = 6·h; `h` de `elegida.h`; archivo ausente o ilegible = valores de 009). Tests: invertir el de meteo (ahora aparece), calendario, 009, ilegible mantiene la campaña, y `zona_info` de cada caso.
- [x] 1.2 Guardias provisorias (design 4): `dmd_shap.ENTRADAS_SOPORTADAS = ()`; `cargar` lanza `ValueError` si la campaña trae entradas fuera del conjunto (la pestaña ya muestra `st.error`); Familias → Forma avisa con `st.info` si `dim_estado` ≠ 6·h. Tests de ambas.
- [x] 1.3 Fixture sintético en `tests/dashboard/conftest.py` (design 2 y Riesgos): campaña con `entradas = ["meteo", "calendario"]`, `h` chico, `dim_estado`, `meteo`, `control`, con meteo y calendario sintéticos en `validated/` (pres, temp y wspd en las 3 estaciones). **`operadores.npz` generado con el fit del job sobre los datos sintéticos**, no inventado: `zona_frame.load` + `ventana_data(frame, "test")` + `dmdc.fit_ventana` / `operator` / `basis` con `r` = `DMD_R` (los `k` de `modos.parquet`); guarda `_K`, `_U` (D×r), `_B`, `_media`, `_desv`, `_cmedia` y `_cdesv` de la ventana `test` (las demás ventanas, si las páginas las piden, con el mismo método o copiando la del test). Escribe también `<slug>/predictions.parquet` (columnas `ventana`, `tramo` = `test`, `timestamp`, `y_true`, `y_pred`) con `dmdc.predict_range`, solo filas con target y `y_pred` finito, como el job. Variantes con la misma función: solo calendario y `h = 96` sin entradas (`B = None`). El fixture de 009 existente no cambia. Helper de test compartido `comparar_con_job(shap, carpeta, atol)` (design 2): une por `timestamp` con el `predictions.parquet` de cada serie, exige el **mismo conjunto de horas en ambos sentidos** (las horas de `shap.horas` con target finito de esa serie = las filas del job; si difieren, falla y lista las que sobran y las que faltan) y compara `Σ SHAP + media`. Test del helper: una fila de más y una de menos en el job hacen fallar cada caso. Ajustar los tests que cuentan campañas del fixture.
- [x] 1.4 Resumen (design 6): `Cifras` suma `info`; filas `Entradas`, `h` y `dim_estado` al inicio de `FILAS`. Tests: 009 muestra `ninguna` y 6·h; el fixture con entradas muestra `meteo + calendario` y su `dim_estado`.
- [x] 1.5 Resumen: `multiselect` de campañas a comparar (clave fija, defecto todas; vacío = aviso). Smoke de la página con el fixture. `make test` en verde.
> Traspaso: 1.1–1.5 hechos: `zona_info` y selector sin guardia de meteo, guardias provisorias (SHAP vacío y aviso de Forma), fixture 011 con `operadores.npz` del fit y `predictions.parquet` del job más `comparar_con_job`, y Resumen con Entradas/h/dim y multiselect. `docker compose run --rm dev pytest -q`: 671 en verde. Sigue el Tramo 2 (retardos según `h`). Desvíos: el fixture 009 pasa a `h=2`/`dim_estado=12` en `params.json` para calzar con su `U`; los datos sintéticos dan rango 5, así que `K` y `modos.parquet` traen 5 modos aunque se pida `r` = 7.

## Tramo 2 — Retardos según `h`

- [x] 2.1 `dmd_shap.RETARDOS` suma `(72, 95)`; `retardos(h)` sigue recortando con `ini < h`. `cargar` toma `h` de `zona_info` y valida `dim_estado == U.shape[0]` (design 1 y 2). Actualizar el test que fija `retardos(72) == RETARDOS` (ahora `h` = 72 da 4 grupos). Tests: `h` = 48 → 3, 72 → 4, 96 → 5 grupos.
- [x] 2.2 `ENTRADAS_SOPORTADAS` ya cubre `()` (sin entradas). Test de suma con el fixture `h` = 96 sin entradas y, si existe en `data/training/`, con `dmd-base-sin-pesos-20261202-0014` (se salta si no): Σ SHAP + media = `predicho` (atol 1e-6) **y** = `y_pred` de `predictions.parquet` del job (`comparar_con_job`; atol 1e-6 en el fixture, 1e-4 en la real).
- [x] 2.3 Regresión de 009: las cifras de SHAP de `dmd-sin-pesos-20261129-0125` y `dmd-con-pesos-20261129-0127` no cambian (comparar contra el cálculo anterior guardado como referencia en el test) y su suma iguala el `predictions.parquet` del job (atol 1e-4); se salta si no están.
- [x] 2.4 Diagnóstico → DMD: captions con los grupos de retardo reales de `h` (ya no "0-5, 6-23, 24-47 y 48-71 h" fijo); barras por retardo con 5 grupos si `h` = 96. Smoke con el fixture `h` = 96. `make test` en verde.

> Traspaso: Tramo 2 hecho: `RETARDOS` con 72-95 h, `cargar` toma `h` de `zona_info`, valida `dim_estado == U.shape[0]` y expone `target` (lo pide `comparar_con_job`); tests de suma con el fixture h=96, la base real y la regresión de 009 (referencia fija en el test) contra `predictions.parquet`. Caption de Diagnóstico → DMD con los retardos reales y smoke h=96. `pytest -q`: 678 en verde. Contra el job la diferencia real fue ~3e-13 (atol 1e-4 holgado). Sigue el Tramo 3 (calendario en SHAP).

## Tramo 3 — Calendario en SHAP

- [x] 3.1 `dmd_shap` (design 2): `Grupo` suma `tipo`; carga con `zona_frame.load(store, entradas=…)` y `ventana_data(frame, "test")`; `A` y `R_j = V[:6]·Q_j` con `dmdc.rollout_regressors`; 4 grupos de calendario por nombre en `control` (hora, día de la semana, feriado, GEC); `predicho` con `dmdc.predict_range` (con `B = None` equivale a `dmd.predict`). `ENTRADAS_SOPORTADAS = ("calendario",)`.
- [x] 3.2 Guardia de calce (design 3): `media` y `desv` de MP (y `cmedia`/`cdesv`) de `ventana_data` frente a `operadores.npz`, atol 1e-6; si no calzan, `ValueError("validated/ cambió desde el entrenamiento")`. Test con un `operadores.npz` alterado.
- [x] 3.3 Test de suma con el fixture solo con calendario y, si existen en `data/training/`, con `dmd-cal-sin-pesos-20261202-0027` y `dmd-cal-con-pesos-20261202-0031` (se salta si no): Σ SHAP + media = `predicho` (atol 1e-6) **y** = `predictions.parquet` del job (`comparar_con_job`). Regresión: 009 y `base` siguen iguales.
- [x] 3.4 Diagnóstico → DMD (design 5): heatmap con las columnas de calendario tras las series de MP; barras por retardo y propia vs otras solo sobre MP, con el % sobre el total de la salida; caption con el reparto MP / calendario y la nota de que el calendario es relativo a `c` = 0. Smoke con el fixture. Anotar el tiempo frío y con caché en el traspaso. `make test` en verde.

> Traspaso: Tramo 3 hecho: `dmd_shap` carga con `zona_frame`/`ventana_data`, suma MP + 4 grupos de calendario (hora, día, feriado, GEC) con `rollout_regressors` y `predict_range`, y guarda el tipo en `Grupo`/`aporte`; guardia de calce de media/desv y control; Σ SHAP + media = job en el fixture de calendario y en las 2 campañas reales (34 grupos). Diagnóstico → DMD muestra el calendario en el heatmap tras MP, filtra barras y propia vs otras a MP y agrega el caption del reparto. `pytest -q`: 686 en verde. Frío ≈ 29 s, con caché 0,03 s (SHAP 11 MB, 6804 h). Sigue el Tramo 4 (meteo en SHAP). Desvíos en Notas.

## Tramo 4 — Meteo en SHAP

- [x] 4.1 `dmd_shap`: con meteo, estados de `dmdc.states_in` con la meteo reimputada de `ventana_data` (`lo = max(h−1, 23)`, máscara de `predict_range`); 5 grupos de meteo, uno por serie, sumando los 24 retardos; orden MP, meteo, calendario. `ENTRADAS_SOPORTADAS = ("meteo", "calendario")`; se retira la guardia provisoria de SHAP.
- [x] 4.2 Test de suma con el fixture meteo + calendario y, si existen, con `dmd-meteo-sin-pesos-20261202-0015`, `dmd-meteo-con-pesos-20261202-0017` y `dmd-meteo-cal-sin-pesos-20261202-0002` (se salta si no): Σ SHAP + media = `predicho` (atol 1e-6) **y** = `predictions.parquet` del job (`comparar_con_job`; es lo que valida la meteo reimputada). Si una real pasa de 1e-4, detenerse (caso 2) y anotar la diferencia máxima, la serie y la hora. Anotar el tiempo frío de cada una y la memoria aproximada.
- [x] 4.3 Diagnóstico → DMD: heatmap con las 15 columnas (6 MP, 5 meteo, 4 calendario) y etiquetas legibles (`Nielol|pres` → `Ñielol · presión`, etc.); caption con el reparto MP / meteo / calendario. Smoke con el fixture.
- [x] 4.4 Test de que el % suma 100 por salida sumando todos los grupos y de que las tablas por retardo y propia vs otras solo usan MP. `make test` en verde.

> Traspaso: Tramo 4 hecho: `dmd_shap` reparte MP + meteo (5 grupos, 24 retardos) + calendario en ese orden, con la meteo reimputada por `ventana_data`; las 3 reales con meteo dan Σ SHAP + media = job (atol 1e-4 holgado, nunca se acercó) y `pytest -q`: 693 en verde. Frío ≈ 31 s por campaña con meteo (sin caché), ≈ 0,01 s con caché; arrays del SHAP ≈ 10–12 MB (estados y operadores aparte). Diagnóstico → DMD con etiquetas (`Ñielol · presión`), 15 columnas y el reparto por tipo. Sigue el Tramo 5 (Forma y páginas de modos con meteo).

## Tramo 5 — Páginas de modos con meteo

- [x] 5.1 `calc/familias.py` (design 7): `forma(ventana, j, h, n_meteo)` separa el bloque MP (`h × 6`) y el de meteo (`24 × n`); `Preparado`/`cargar` reciben `h` y `n_meteo` de `zona_info`. Sin meteo, igual que antes. Retirar la guardia provisoria de Forma. Tests: `h` = 96 con 5 meteo da 6 curvas de 96 y 5 de 24; 009 `h` = 72 da 6 de 72; la fase no cambia la forma.
- [x] 5.2 Página Familias: Forma con las curvas de MP y, si hay meteo, las 5 de meteo (colores distintos, misma escala relativa); pesos por serie sin cambios. Smoke con el fixture.
- [x] 5.3 Revisar Espectro, Estabilidad y Energía con el fixture y con campañas con meteo y `h` ≠ 72 (no deberían depender de D); corregir lo que falle. Anotar en el traspaso si Familias con meteo da otro resultado que 009 (`HALLAZGO:` si aplica, solo cifras).
- [x] 5.4 Smoke de todas las páginas DMD (Resumen, Espectro, Estabilidad, Familias, Energía) y de Diagnóstico → DMD con las 8 campañas reales (se salta si no están en `data/training/`). Test parametrizado de Σ SHAP + media = `y_pred` del test en las 8, contra `predicho` (atol 1e-6) y contra `predictions.parquet` del job (atol 1e-4); se salta si no están.
- [x] 5.5 [OPERADOR] Revisión visual: `docker compose up dashboard` y recorrer DMD y Diagnóstico → DMD con una campaña con meteo + calendario. Confirmar que se ve bien o listar ajustes como ítems de `## Iteraciones`.

> Traspaso: Tramo 5 hecho hasta 5.5: `forma` separa MP (`h × 6`) y meteo (`24 × 5`) con escala común y meteo punteada, sin el aviso de `6·h`; Espectro, Estabilidad y Energía cargan las 8 sin cambios; smoke de las 5 páginas y Diagnóstico → DMD con las 8 y Σ SHAP + media = job en las 8 (8/8, atol 1e-4). `pytest -q`: 717 en verde en ≈20 min con datos reales. HALLAZGO: con Φ completa la similitud media es 0,93 vs 0,78 solo MP (`dmd-meteo-cal-sin-pesos-20261202-0002`, h=48) y 0,87 vs 0,83 (`dmd-meteo-con-pesos-20261202-0017`, h=96); familias con umbral 0,9: 1287 vs 2745 y 1641 vs 2088. Sigue 5.5 [OPERADOR] (revisión visual).

## Iteraciones

Cada ítem: `- [ ] I<n> [<página o módulo>] <qué>`. El implementador toma 1 a 3 por sesión, en orden, un commit por ítem y `make test` en verde; marca `[x]` con el hash. Se detiene si un ítem pide una página nueva, una fuente de datos o una dependencia nueva.

- [x] I1 [Energía] Empuje del calendario (design 8): solo campañas con calendario, razón `‖B̃c_t‖ / ‖Ãx̃_t‖` en el estado reducido, con mediana y p5–p95 por ventana (36 valid + `test`) sobre las horas usables del tramo `valid` (el `test` para la 37ª). Con meteo usa la reimputación por ventana, con caché. Anotar el tiempo frío; si pasa de 2 min, detenerse (caso 2). Sin calendario, aviso. `325d745`.
- [x] I2 [Modelos / DMD] Selector `Grupo` en las barras laterales: fecha de creación del nombre (`-AAAAMMDD-`), ordenada, con `Todos` primero (decisión del operador: por fecha, que hoy coincide con el change). `84f0d1c`.
- [x] I3 [Modelos → Resumen] Transponer las tablas: campañas en las filas y métricas (tramo × serie; y en ICAP, campaña × tramo) en las columnas. `0203f4a`.
- [x] I4 [DMD → Resumen] Transponer la tabla: campañas en las filas y cifras en las columnas. `a577e1e`.
- [x] I5 [Modelos / DMD] Descripción manual de cada grupo (fecha → change) en `campaigns.DESCRIPCIONES`; el selector muestra `2026-12-02 · 011 DMD con entradas`. `b2a9bc3`.

## Tramo 6 — Cierre

- [ ] 6.1 Verificar el criterio de cierre y anotarlo en el traspaso: (1) las 5 páginas DMD y Diagnóstico → DMD cargan las 8 campañas sin error (smoke con `data/training/`); (2) Σ SHAP + media = `y_pred` del test en las 8, contra `predicho` y contra `predictions.parquet` del job; (3) `make test` en verde. Las iteraciones no cambian el criterio.
- [ ] 6.2 [OPERADOR] Confirma el cierre tras las iteraciones.
- [ ] 6.3 `/opsx-archive` y tag `012-dashboard-dmd-entradas`. El arquitecto revisa las notas y actualiza `decisions.md` (`HALLAZGO:`) y `README.md`.

> Traspaso:

## Notas de implementación

- Tramo 2: `cargar` ahora también expone `target` (las horas del test con target finito), que `comparar_con_job` ya pedía; sin eso los tests de suma contra el job no podían correr.
- Tramo 3: el fixture de 009 tenía media/desv inventadas en `operadores.npz`; con la guardia de calce eso lo rechazaba y `predict_range` usaba la media de los datos, así que la suma no igualaba a `predicho`. Se dejó `K` diagonal inventada como decía el fixture, pero la media y la desviación del `test` ahora salen de `window_stats` sobre los datos sintéticos (sin `validated/`, quedan las inventadas).
- Tramo 4: el caption de barras por retardo ahora lista solo los grupos de MP (`por_retardo`); antes incluía los nombres de calendario (y habría sumado el `0-23 h` de meteo).
- Tramo 5: `calc.forma` recibe `h` y `n_meteo` (antes deducía filas de `len(series)`) y nombra la meteo `meteo1…meteoN`; la página la etiqueta con `info.meteo` y `filters.meteo_label` (movido desde Diagnóstico). `dim_estado` que no calza con `h`, series y meteo da `ValueError`.
- Tramo 5: HALLAZGO: con Φ completa (meteo incluida) la similitud media y las familias cambian frente a usar solo el bloque MP. `dmd-meteo-cal-sin-pesos-20261202-0002` (h=48): similitud media 0,93 vs 0,78 y familias 1287 vs 2745 (umbral 0,9); `dmd-meteo-con-pesos-20261202-0017` (h=96): 0,87 vs 0,83 y 1641 vs 2088.
- 5.5: el operador confirmó la revisión visual el 2026-12-04; sus ajustes quedaron como I2–I5.
- I1: el empuje del calendario usa `ventana_data` por ventana (meteo reimputada) y `_K`/`_U`/`_B` de `operadores.npz`; la razón queda en 0,008–0,018 de mediana (el control pesa ~1 % frente al estado). Frío ≈29 s sin meteo y ≈35 s con meteo, bajo el tope de 2 min; caché por `mtime` de `operadores.npz`. En el fixture sintético solo el test tiene datos (las 3 valid quedan con 0 horas), así que el test del módulo cubre eso.

