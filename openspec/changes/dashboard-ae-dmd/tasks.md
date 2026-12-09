Change exploratorio (D13): tramos base 1–10, `## Iteraciones` abierta y cierre (Tramo 11). Reglas en `AGENTS.md` ("Changes exploratorios"). Tag al cerrar: `dashboard-ae-dmd`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test`. Solo lectura de `data/training/` y `data/validated/`; lo único que se escribe es `data/precalc/` (Tramos 5, 6 y 8). Sin cambios al job ni campañas nuevas. Decisión D53 en `decisions.md`; detalle en `design.md`.

Tests con datos reales (marca `real`, no corren con `make test`): 8.2, 8.3 y 11.1. `make test-real` solo al cerrar (11.1). Durante un tramo, correr solo los tests de lo tocado y `make test` completo al final.

Campañas reales de referencia: 26 visibles en Modelos (persistencia, LightGBM A y B, 11 DMD/DMDc con `modos.parquet` incluida `dmda-meteo-log-20261207-1643`, 12 AE de `ae-dmd`, `ae-dmd-gec` y `log-target`, y 3 `@bc`).

## Tramo 1 — Descriptivos y cobertura

- [x] 1.1 `calc/campaigns.py` (design 1): `descriptivo(folder)`, la opción `<nombre sin fecha> — <descriptivo>` y el descriptivo del grupo (`<fecha> · <familia> (<n>)`); se retira `DESCRIPCIONES`. Tests por modelo: persistencia, LightGBM A/B, DMD 009, DMDc base y ampliado (con pesos, calendario), AE fijo, AE GEC, log1p, sin `campaign.json` y campo desconocido.
- [x] 1.2 Fixtures sintéticos en `tests/dashboard/conftest.py`: una campaña AE fija (`zona/` con `params.json`, `configs.json`, `entrenamiento.json`, `reconstruccion.parquet` de 7800 filas × 6), una AE GEC (suma `curvas.json` con `busqueda`, `reajuste` y `test`), una DMDc log1p con `modos.parquet` y `operadores.npz` y una AE log1p, ambas con `predictions_bc.parquet` y `metrics_bc.json` en sus runs, y una LightGBM. Ajustar los tests que cuentan campañas del fixture.
- [x] 1.3 `calc/cobertura.py` (design 2): regla por sección (Modelos, DMD, Diagnóstico → DMD, AE) y `cobertura(seccion, folders) -> (incluidas, excluidas con motivo)`. `listar_dmd` deja de excluir por `transformacion`; el filtro log queda solo en la regla de Diagnóstico → DMD. Tests: partición completa (incluidas + excluidas = no descartadas y no `FALLIDA`, sin repetidas) con el fixture de todos los modelos; motivos exactos.
- [x] 1.4 Selectores (`filters.models_sidebar`, `dmd_sidebar`, Diagnóstico → DMD): `format_func` con la opción descriptiva (el valor sigue siendo el nombre completo; claves de sesión iguales), etiqueta de grupo nueva y `st.expander("Fuera de esta sección (n)")` con los motivos. Smoke de las páginas Modelos y DMD con el fixture.
- [x] 1.5 Aviso fijo en las 5 páginas DMD cuando la campaña es log1p ("modos y operadores en espacio log1p; no se comparan con los de su homóloga"). Smoke con la DMDc log del fixture. `make test` en verde.

> Traspaso: Tramo 1 hecho: descriptivo automático y de grupo, cobertura con motivo en Modelos/DMD/Diagnóstico/AE, selectores con "Fuera de esta sección" y aviso log1p en las 5 páginas DMD. Fixtures de AE fija/GEC/log y DMDc log con `@bc`; tests actualizados. `make test` 951 passed. Sigue: Tramo 2 (`@bc`).

## Tramo 2 — Variantes `@bc` como campañas

- [x] 2.1 `calc/campaigns.py` (design 3): `listar` suma `<c>@bc` si `predictions_bc.parquet` y `metrics_bc.json` están en todos los runs; estado de la base; descriptivo de la base más `corrección σ²/2`. Tests: aparece, no aparece sin salida alterna, estado heredado. (9efd165)
- [x] 2.2 `models.py`: `cache_key`, `_todas` y `_predictions` aceptan `<c>@bc` (en "todas" se calcula con `compare.campaign_rows` sobre las predicciones alternas; `cache_key` suma el `mtime` de `predictions_bc.parquet`). Tests: `@bc` sola en "todas", `@bc` con su base en "comunes", el resto igual. (a360b36)
- [x] 2.3 Revisar Resumen, Ventanas, Test y Episodios con `@bc` en la selección (estados, descartes, `sd`, picos) y la preselección por defecto sin cambios. Smoke de las 4 páginas con el fixture. (b8e6aac)
- [x] 2.4 Cobertura: la sección Modelos incluye las `@bc` y la partición completa sigue valiendo. `make test` en verde. (91722ec)

> Traspaso: Tramo 2 hecho: `@bc` se lista como campaña (estado de la base), `cache_key`/`_todas`/`_predictions` la aceptan, Modelos la incluye y las demás secciones la excluyen con motivo propio. `make test` 966 passed. Sigue: Tramo 3 (cálculos de Época y nivel, y Test por mes).

## Tramo 3 — Cálculos de Época y nivel, y de mes
- [x] 3.1 `models.load_gec(campanas)` con caché sobre `gec.build` (design 4). Test: los valores igualan a `gec.build` con las mismas campañas y a una sola campaña usa todas sus horas. (cdfb569)
- [x] 3.2 `calc/nivel.py` (design 5): niveles, `n`, `sesgo` en µg/m³, `sesgo_pct` y media `x (k/6)`. Tests: los 5 niveles con MP2.5 y MP10, sesgo −25 µg/m³ y −16,7 %, nivel sin horas. (7d07209)
- [x] 3.3 `calc/combinacion.py` (design 6): combinada, A sola y B sola sobre las horas comunes de A y B, con `gec.zone_mask`, y métricas con `compare.campaign_rows` y `gec.campaign_rows`. Tests: julio toma A y octubre B, horas distintas, A = B igual a la campaña sola, par con `@bc`. (f6f6f10)
- [x] 3.4 `calc/test_series.mensual` (design 7): serie o `zona`, métricas `rmse_pond`/`rmse`/`sesgo`/`f1`, `dias_episodio` (tp + fn) y días totales, marca `GEC`/`parcial`/`fuera`. Tests: F1 con 3 días de episodio (2 bien, 1 no), mes sin episodios, enero/mayo/septiembre, igual a la vista actual con `rmse_pond` de una serie. `make test` en verde. (5516b89)

> Traspaso: Tramo 3 hecho: `load_gec` cacheado, sesgo por nivel (5 niveles, sesgo y %), combinación A/B por GEC y vista mensual con F1, episodios y marca de época. `make test` 983 passed. Sigue: Tramo 4 (páginas Época y nivel y Test por mes).

## Tramo 4 — Páginas de Modelos

- [x] 4.1 Página "Época y nivel" en `pages/modelos/` y en `registry.py`, con tres pestañas: GEC y fuera de GEC (por campaña, zona y tramo), Nivel de concentración (µg/m³ por defecto, % alternativo, advertencia escrita) y Combinación (A en GEC y B fuera, cualquier par, aviso de contaminación por el test). (7bdb166)
- [x] 4.2 Test: vista por mes (serie o `zona`, métrica, tabla campañas × mes y barras, días de episodio junto al F1, marca de época). (b972287)
- [x] 4.3 Smoke de las dos páginas con el fixture, incluida una `@bc` y un par de combinación. (9b6ed5e)
- [x] 4.4 [OPERADOR] Revisión visual de Modelos con datos reales: `docker compose up dashboard`; recorrer Época y nivel (con las `@bc` y una combinación) y Test por mes. Confirmar o listar ajustes como ítems de `## Iteraciones`.

> Traspaso: Tramo 4 cerrado: 4.1–4.3 hechos (página Época y nivel con GEC por zona y tramo, sesgo por nivel en µg/m³ o %, combinación A/B con aviso; Test con vista por mes) y 4.4 aprobado por el operador. Iteraciones I1–I11 hechas salvo I7 e I9, que quedan para después del Tramo 8. `make test` 1004 passed. Sigue: Tramo 5 (precálculo DMD: base, SHAP, empuje y condición).

## Tramo 5 — Precálculo DMD: base, SHAP, empuje y condición

- [x] 5.1 `calc/precalc.py` (design 8): rutas de `data/precalc/<campaña>/`, escritura a temporal con renombrado, `faltantes`, `fuentes` / `cambiadas` (`mtime_ns` y tamaño), `PrecalcFaltante`. Tests: escritura atómica, cambio de `mtime`, archivo faltante. (45d3e99)
- [x] 5.2 `scripts/precalc_dmd.py` y `make precalc-dmd`: campañas por argumento o todas las de la sección DMD, `--forzar`, cada artefacto solo si falta, informa el total de `data/precalc/` y los tiempos por artefacto. Tests con el fixture: segunda corrida sin recalcular y sin cambiar `mtime`, retomar tras un corte, `--forzar`, sin escribir fuera de `data/precalc/`. (92d3f52)
- [x] 5.3 Artefactos `shap.npz` (no log1p) y `empuje.parquet` (con calendario): mismo código que hoy (`dmd_shap.cargar`, `empuje.calcular`), meteo reimputada compartida por ventana, guardia de calce que impide escribir. Tests: Σ SHAP + media = `predicho`, igual al cálculo directo (atol 1e-6), log1p sin SHAP, calce roto no escribe. (6b488fb)
- [x] 5.4 `condicion.json` (misma `modes.condicion` por ventana). Test de equivalencia con el cálculo directo. `make test` en verde. (eb90dac)

> Traspaso: Tramo 5 hecho: `calc/precalc.py` (rutas, escritura atómica, `fuentes`/`cambiadas`), script + target idempotente con `--forzar`, `shap.npz` (sin log1p) y `empuje.parquet` compartiendo un `ZonaFrame` por campaña, y `condicion.json`; el calce roto no escribe. `fuentes.json` queda para 6.4. `make test` 1019 passed. Sigue: Tramo 6 (familias, formas, espectro y `fuentes.json`).

## Tramo 6 — Precálculo DMD: familias, formas y resúmenes

- [x] 6.1 `ventanas.parquet`, `pares.parquet` y `formas.npz` (Φ con Im ≥ 0, columnas a norma 1, complex64) desde `familias.cargar`; `Preparado` se separa en lo liviano (ventanas y pares) y las formas (lectura por ventana). Tests: pares iguales al cálculo directo, norma 1 (atol 1e-5), complex64, familias iguales armadas sin formas. (edec210)
- [x] 6.2 `estabilidad.parquet` (incluye la similitud de forma, que usa Φ), `energia.parquet` y `reparto.parquet`, para todas las combinaciones (banda, modo). Tests de equivalencia con `modes.estabilidad`, `energia_modo` y `reparto_ventanas`. (80c7d11)
- [x] 6.3 `espectro.parquet` y `resumen.json` (las cifras de Resumen de la ventana `test` y el rango de |λ| en valid, con `dmd_summary`). Tests de equivalencia. (60e29d2)
- [x] 6.4 `fuentes.json` se escribe al final de la corrida con las fuentes leídas (`zona/` y `validated/`). Test: fuente tocada aparece en `cambiadas`. `make test` en verde. (c2a66a3)

> Traspaso: Tramo 6 hecho: artefactos `ventanas.parquet`, `pares.parquet`, `formas.npz` (complex64), `estabilidad.parquet` (con similitud), `energia.parquet`, `reparto.parquet`, `espectro.parquet`, `resumen.json` y `fuentes.json` (`zona/` + `validated/`); `Ventana` sin Φ y `familias.armar` rearma. `make test` 1029 passed. Sigue: Tramo 7 (las páginas DMD leen el precálculo).

## Tramo 7 — Las páginas DMD leen el precálculo

- [x] 7.1 `models.py`: lectores con `st.cache_data` (clave: `mtime` del archivo leído) de cada artefacto; un ayudante de página muestra el `st.error` con el comando exacto si falta y el `st.warning` con `--forzar` si cambió una fuente. Se retiran de las páginas las llamadas a `dmd_shap.cargar`, `empuje.calcular`, `modes.condicion` y `familias.cargar`. (6cc9690)
- [x] 7.2 Resumen, Espectro y Estabilidad leen `resumen.json`, `espectro.parquet` y `estabilidad.parquet`. (b760ae9)
- [x] 7.3 Familias (mapa y tabla con `ventanas` + `pares`; Forma lee `formas.npz` de la ventana) y Energía (`energia`, `reparto`, `condicion`, `empuje`). (4ed068d)
- [x] 7.4 Diagnóstico → DMD lee `shap.npz` (sin log1p, con el motivo para las excluidas). (7c4e20d)
- [x] 7.5 Test de "sin cálculo al abrir": con el precálculo del fixture, las 5 páginas y Diagnóstico → DMD cargan con `dmd_shap.cargar`, `empuje.calcular`, `modes.condicion`, `familias.cargar` y la imputación de meteo reemplazados por funciones que fallan. Tests de precálculo faltante y de fuente cambiada. `make test` en verde. (0e0f66a)

> Traspaso: Tramo 7 hecho: `models.py` lee cada artefacto con `st.cache_data` por `mtime` y `avisar_precalc` muestra el error con el comando o el aviso de fuente cambiada; las 5 páginas DMD y Diagnóstico → DMD ya no calculan (Familias lee las formas por ventana y Diagnóstico, el `shap.npz`). Fixture `precalc_dmd` en `conftest` y tests de "sin cálculo al abrir", faltante y fuente cambiada. `make test` 1032 passed, 1 skipped. Sigue: Tramo 8 (precálculo con datos reales).

## Tramo 8 — Precálculo con datos reales

- [x] 8.1 Correr `docker compose run --rm dev python scripts/precalc_dmd.py` sobre las campañas de la sección DMD (11, con `dmda-meteo-log`). Es local y el implementador lo lanza. Si una campaña pasa de 2 min por artefacto, correr en segundo plano; el script es idempotente y retoma. Anotar en el traspaso el tiempo por campaña y por artefacto y el tamaño de `data/precalc/`. **Si el total pasa de 2 GB, detenerse y consultar (caso 2).**
- [x] 8.2 Test `real` por campaña (sin log1p): Σ SHAP + media leídos de `data/precalc/` = `y_pred` del `predictions.parquet` del job (atol 1e-4) y el precálculo igual al cálculo directo en 2 campañas de referencia (una 009 y una ampliada con calendario). Se salta si no están en `data/`. (70224d9)
- [x] 8.3 Smoke `real` de las 5 páginas DMD y Diagnóstico → DMD con las 11 campañas (lectura sola) y de la lista de excluidas. Anotar el tiempo de apertura de Familias, Energía y Diagnóstico con una ampliada. (082d4e5)
- [x] 8.4 Si algo no calza (campaña real distinta del cálculo directo, `fuentes.json` avisando sin motivo), anotar en `## Notas de implementación` con cifras y detenerse (caso 2). `make test` en verde.

> Traspaso: Tramo 8 cerrado: precálculo de las 11 campañas DMD (822,8 MB; 1 a 20 min por campaña, ~56 min), 8.2 con SHAP real contra el job y equivalencia en 009 y en la ampliada con calendario. Se corrigieron `empuje` (no pasaba `m` de meteo) y `familias.forma` (24 fijo) para la ampliada con 48; su empuje se recalculó (47,3 s). Smoke `real` de las 5 páginas y Diagnóstico con las 11 (Familias 6,2 s, Energía 4,6 s, Diagnóstico 5,0 s con la ampliada) y `fuentes.json` sin avisos. Sigue: Tramo 9 (cálculos AE).

## Tramo 9 — AE: cálculos

- [x] 9.1 `calc/ae.py` (design 9): `listar_ae` por la regla de cobertura y lectores tolerantes de `configs.json`, `entrenamiento.json` y `curvas.json`. Tests con los fixtures AE fijo, AE GEC y log1p (sin `curvas.json`, `pred` con nulos). (886cd64)
- [x] 9.2 Reconstrucción: índice desde el inicio del test con `periods = filas`, verificación contra `predictions.parquet`, valor real de `validated/`, `rmse` y sesgo por mes y serie. Tests: 7800 filas desde el 2026-01-01 00:00 en pasos de 1 h, cubre el test, índice que no calza da error, error constante de 2 µg/m³. (f959719)
- [x] 9.3 Curvas: tablas de `entrenamiento.json`, curva de un (d, ventana, semilla) con mejor época, bajadas de lr y parada, histogramas de mejores épocas y de épocas totales (búsqueda y reajuste), E y bajada de lr del test. Tests con `epocas = 20`, `mejor_epoca = 15`, `baja_lr = [8]`. (3fe0b28)
- [x] 9.4 Configs: tabla de `configs.json` con la elegida marcada, `mejor_epoca_mediana` solo si existe y `control_test`. Tests de 9 configs (GEC) y 12 (fijas). `make test` en verde. (60b366d)

> Traspaso: Tramo 9 hecho: `calc/ae.py` con `listar_ae`, lectores tolerantes, reconstrucción verificada contra `predictions.parquet` y `mensual` (rmse/sesgo), curvas de entrenamiento y búsqueda con marcas e histogramas, y tablas de configs y `control_test`. El fixture `_ae_curvas` pasó `rmse_pond` a dict por ridge para calzar con los datos reales. `make test` 1051 passed. Sigue: Tramo 10 (páginas AE).

## Tramo 10 — AE: páginas y revisión

- [x] 10.1 Sección AE en `registry.py` (después de DMD) y selector de AE (grupo y campaña con descriptivo; varias en Reconstrucción, una en las otras; "Fuera de esta sección" con `no es AE`). Smoke del selector. (b7482af)
- [x] 10.2 Página Reconstrucción: real contra reconstruido por serie (rango deslizable), `rmse` y sesgo por mes, nota de que valid no está guardada y rotulado de las log (z-log). Smoke con el fixture. (b7482af)
- [x] 10.3 Página Entrenamiento: curvas del test por semilla y, en las GEC, curva elegida con marcas, histogramas y E. Smoke con AE fija, AE GEC y log1p. (b7482af)
- [x] 10.4 Página Configs: tabla y `control_test`. Smoke `real` de las 3 páginas con las 12 campañas AE (se salta si no están) y `make test` en verde. (7682b65)
- [x] 10.5 [OPERADOR] Revisión visual: `docker compose up dashboard`; recorrer las páginas DMD (Familias, Energía y Diagnóstico con una ampliada; una campaña log1p) y AE (una fija, una GEC y una log1p). Confirmar o listar ajustes como ítems de `## Iteraciones`.

> Traspaso: Tramo 10 cerrado y revisión del operador aprobada: sección AE con selector (varias en Reconstrucción, una en Entrenamiento y Configs, "Fuera de esta sección" con `no es AE`); Reconstrucción (real de `validated/` contra reconstruido, rango deslizable, RMSE y sesgo por mes, avisos de valid y z-log), Entrenamiento (curvas del test, búsqueda GEC con marcas, histogramas y E) y Configs (tabla con la elegida y `control_test`). Iteraciones I7, I9 e I12–I16 cerradas. `make test` 1069 passed. Sigue: Tramo 11 (11.1 criterio de cierre y `make test-real`, 11.2 confirmación, 11.3 archivo y tag).

## Iteraciones

Cada ítem: `- [ ] I<n> [<página o módulo>] <qué>`. El implementador toma 1 a 3 por sesión, en orden, un commit por ítem y `make test` en verde; marca `[x]` con el hash. Se detiene si un ítem pide una página nueva, una fuente de datos o una dependencia nueva.

- [x] I1 [Época y nivel] Nivel: las celdas salían todas vacías (valid/test/ref, µg/m³ y %); corregir. (870c22d)
- [x] I2 [Época y nivel] Nota de Nivel: `ref` es 2026-07-01 a 2026-10-04. (ec2643a)
- [x] I3 [Época y nivel] Combinación: `rmse_picos` y `sesgo_picos` salían en "–" en test y ref; promediar las series con valor. (790002b)
- [x] I4 [Modelos] La selección de campañas se pierde al cambiar de página; mantenerla. (9c20441)
- [x] I5 [Modelos] Tablas: el nombre de campaña se corta y la `@bc` no se distingue de su base; usar el nombre corto con `@bc` o el descriptivo. (1c82fc2)
- [x] I6 [Modelos] Etiqueta de grupo del 2026-12-07 demasiado larga; agrupar por change o acortar. (ee6d041)
- [x] I7 [Modelos/DMD] Usar el descriptivo en vez del nombre técnico en las tablas y en "Campañas a comparar" de DMD Resumen. (fd530c7)
- [x] I8 [Test] Con "Zona (media de las 6)", "Real contra predicho" dice sin horas; graficar `ICAP_zona` u ocultar la vista. (b00d08f)
- [x] I9 [Diagnóstico DMD] Los AE log deben salir como "sin operadores", igual que el resto de los AE. (24c7d99)
- [x] I10 [Ventanas] Colores de línea poco distinguibles. (6832d70)
- [x] I11 [Resumen] Tarjetas KPI: ancho máximo por tarjeta; las que no caben pasan a la fila siguiente. (29254d6)
- [x] I12 [AE → Reconstrucción] El multiselect y lo mostrado se desincronizan (al agregar o quitar campañas sigue la primera; al cambiar de grupo la página cambia y el selector no). Corregir key/default/`_opcionvalida` y test de selección. (4356245)
- [x] I13 [DMD → Familias → Forma] Invertir el eje x (de −(h−1) a 0, con 0 = t a la derecha). (f4845e7)
- [x] I14 [DMD] Aviso log1p en la página, no solo en la barra lateral. (b5b34a8)
- [x] I15 [Energía → Condición] Etiquetas del eje log legibles (1k, 2k, … o notación completa). (5d9a047)
- [x] I16 [AE] Mantener el grupo entre Reconstrucción, Entrenamiento y Configs. (4356245)

## Tramo 11 — Cierre

- [x] 11.1 Verificar el criterio de cierre y anotarlo en el traspaso: (1) test `real` de cobertura: en cada sección (Modelos, DMD, Diagnóstico → DMD, AE), toda campaña de `data/training/` no descartada y no `FALLIDA` está incluida o en la lista de excluidas con motivo; (2) las páginas DMD no calculan al abrirse y Σ SHAP + media = `y_pred` del test con el SHAP leído; (3) `make test` y `make test-real` en verde. Las iteraciones no cambian el criterio. (8d51a30)
- [x] 11.2 [OPERADOR] Confirma el cierre tras las iteraciones. (confirmado 2026-12-09)
- [x] 11.3 `/opsx-archive` y tag `dashboard-ae-dmd`. El arquitecto revisa las notas y actualiza `decisions.md` (`HALLAZGO:`) y `README.md`.

> Traspaso: criterio de cierre verificado: (1) test `real` nuevo en `test_cobertura.py` confirma la partición completa en Modelos, DMD, Diagnóstico → DMD y AE sobre `data/training/` real; (2) las páginas DMD leen el precálculo sin calcular y Σ SHAP + media = `y_pred` real (`test_precalc_real`); (3) `make test` 1069 passed y `make test-real` 106 passed. Se corrigió el test `real` de Resumen, que aún pedía la `key` del selector quitada en I4/I6. Sigue: 11.2, confirmación del operador; 11.3, archivo y tag.

## Notas de implementación

- Tramo 2: `design.md` no fija el motivo de exclusión de `<c>@bc` en DMD, Diagnóstico → DMD y AE; se agregó `MOTIVO_ALTERNA = "variante @bc: entra solo en Modelos"` en `calc/cobertura.py` para que la partición completa (criterio 1) siga valiendo. El operador aprobó la exclusión: sus modos, reconstrucción y curvas son los de su base.
- Iteraciones I4 e I6 (revisión): grupo y campañas de Modelos se dibujan sin `key` de widget, con `index`/`default` desde `modelos_grupo_memoria` y `modelos_campanas_memoria`, que sí sobreviven al cambio de página; la opción del grupo muestra solo su contenido (sin fecha ni cuenta).
- Tramo 8: precálculo real de las 11 campañas DMD en ~56 min y 822,8 MB. Por campaña, entre 1 y 20 min; lo más lento es `estabilidad.parquet` de las ampliadas (733 s la cal, 563 s la sin pesos). HALLAZGO (corregido): `empuje.razones` armaba los estados con `dmdc.states_in` sin `m` y usaba `METEO_DELAYS` = 24 en vez de `retardos_meteo` = 48 (estado 984 frente a `U` 1104), por lo que `dmda-meteo-cal-sin-pesos-20261205-1959` no escribía `empuje.parquet` y la página Energía ya fallaba con ese error antes del precálculo; es la única campaña DMD con 48. Con `m` pasado se escribió (47,3 s: 2023-02 con 507 h, mediana 0,0135; test con 6482 h, 0,0150) y su cálculo directo iguala al guardado. `familias.forma` tenía el mismo problema (`METEO_RETARDOS` fijo para el bloque de meteo): ahora toma `m` y la Forma de esa campaña da 144 retardos de MP y 48 de meteo.
