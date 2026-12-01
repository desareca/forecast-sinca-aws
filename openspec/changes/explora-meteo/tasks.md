Change exploratorio (D13): tramos base 1-6 (el 3 ya está hecho; 4-6 suman la imputación, D41), `## Iteraciones` abierta y Tramo 7 de cierre. Reglas en `AGENTS.md` ("Changes exploratorios"). Se intercala antes de retomar `dmd-entradas`, que queda pausado tras su Tramo 3 (D40); no tocar `openspec/changes/dmd-entradas/`. Tag al cerrar: `explora-meteo` (sin número, no cambia el plan). En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test`. Solo lectura de `data/validated/`; `train/` no cambia. Detalle en `design.md`.

## Tramo 1 — Cálculos y tests

- [x] 1.1 `dashboard/calc/quality.py` (design 3): `monthly_completeness(sinca, pollutants=None, span=None)`. Con `span` la grilla es la del rango y una serie sin datos sale con 0 %. Tests: sin parámetros nuevos da el resultado de hoy (regresión sobre el fixture de `test_quality.py`), `pollutants` lee otras columnas, `span` con una serie vacía y un mes sin datos.
- [x] 1.2 `quality.py`: `target_gaps(features, top=10, span=None)`. `top=None` no recorta, `span` cuenta el borde inicial y final, y las corridas se separan con `pd.Timedelta(hours=1)` (no con ns). Tests: regresión por defecto, `top=None`, borde de 10 h con `span`, y el mismo resultado con `datetime64[ns]` y `[us]`.
- [x] 1.3 Crear `dashboard/calc/meteo.py` (design 4): `huecos_meteo(sinca, span, min_horas=5)` y `resumen_huecos(huecos, series)`. Tests: hueco de 4 h no aparece y de 5 h sí (inicio, fin, horas), serie sin huecos con ceros, serie sin datos no rompe.
- [x] 1.4 `meteo.py`: `completo_mask`, `por_ventana` y `por_serie_ventana` solo meteo (design 4). Tests con `zona_frame.build` (interpolación real): hueco de 4 h → 0 h incompletas y de 5 h → 28; conjunto = Y entre series y quitar una serie no baja el %; denominador cuenta las horas fuera de la grilla; 37 ventanas (36 valid + test) con `eval` y con `train`.
- [x] 1.5 `meteo.py`: `mp_mask(values, observado, h)` y el parámetro `mp` de `por_ventana` y `por_serie_ventana` (design 4). Tests con `zona_frame.build`: hueco de MP de 5 h con `h = 48` deja 5 + 47 horas sin estado; hueco de 4 h interpolado: finito pero sus 4 horas no son usables (no observadas); una serie de MP no observada en `t` basta para descartarla; `mp_mask` igual a `dmd.state_mask` sobre `dmd.delay_states` en un frame sintético (mismas filas usables); con `mp` el % nunca supera al de solo meteo; sin `mp` el resultado no cambia.
- [x] 1.6 Correr `make test`.

> Traspaso: Tramo 1 hecho (1.1-1.6): `quality` con `pollutants`/`span`/`top` y `calc/meteo.py` con huecos, estado completo y máscara MP, todo con tests. `make test` en verde (593). Sin desvíos. Sigue: Tramo 2.

## Tramo 2 — Carga, página y registro

- [x] 2.1 `dashboard/data.py` (design 5): `load_meteo_zona()` con `st.cache_data` (clave: carpeta y `pull_stamp`). Devuelve el `ZonaFrame` de `from_validated(..., entradas=("meteo",))` (con `meteo`, `values` y `observado`). Test con el fixture (no falla; `meteo` es un DataFrame o `None`) y, con `data/validated/` real, que las columnas de `meteo` son las 9 de `entradas.series_meteo` (se salta si no existe).
- [x] 2.2 Crear `pages/datos/meteo.py` (design 1, 2 y 7): `TITLE = "Meteo"`, `RANGO = "completo"`, `render()` con aviso si no hay datos y la sección **Completitud mensual** (heatmap de todas las variables de meteo, rango fijo). Registrarla en Datos (`registry.py`) y actualizar `test_registry.py`. El smoke recorre la página con el fixture y, con `data/validated/` real, en un test aparte que se salta si no existe (como `test_energia_con_datos_reales`).
- [x] 2.3 En `meteo.py`: sección **Huecos de más de 4 h** (resumen por serie y lista con inicio, fin y horas; sin gráfico de línea de tiempo).
- [x] 2.4 En `meteo.py`: sección **Estado completo (24 retardos)** con el selector de series (design 6: `Todas`, `Sin Nielol|rhum`, `Elegir`; claves fijas `meteo_conjunto`, `meteo_series`, `meteo_tramo`), barras por ventana con línea en 60 % y heatmap serie × ventana. Conjunto vacío o sin series: `st.info`.
- [x] 2.5 En `meteo.py`: check **"Con MP (h)"** (`meteo_mp`, apagado por defecto) y selectbox `meteo_h` (48 / 72 / 96, defecto 96), que pasa `mp=(values, observado, h)` a `por_ventana` y `por_serie_ventana`; el título de la sección dice "solo meteo" o "meteo + MP (h = …)". Test: con el fixture, el check activo no lanza error y su % no supera al de solo meteo.
- [x] 2.6 Correr `make test`.

> Traspaso: Tramo 2 hecho (2.1-2.6): `load_meteo_zona`, página Meteo registrada (Datos 5), completitud, huecos, estado completo con selector y check MP. `make test` en verde (593). Sin desvíos. Sigue: Tramo 3 (verificación con datos reales, HALLAZGO y cierre).

## Iteraciones

Ítems de una línea del operador: `- [ ] I<n> [Meteo] <qué>`. El implementador toma 1 a 3 por sesión, un commit por ítem. Se detiene si un ítem pide una página nueva, una fuente de datos (Open-Meteo, `blh`) o una dependencia.

## Tramo 3 — Verificación y HALLAZGO sin imputación

- [x] 3.1 Verificar con `data/validated/` real: la página carga sin error, las columnas de `load_meteo_zona().meteo` son las 9 de la regla B y, con `Todas` y "Con MP (h)", el % del test coincide (±2 puntos) con la medición 1.4 del traspaso de `dmd-entradas` (h = 48: 41,3; 72: 40,1; 96: 38,9; ese cálculo no cuenta como incompletas las horas sin target y este sí las de fuera de la grilla). Si no coincide, anotar la diferencia y parar (caso 2). Anotar el tiempo de la primera carga (si pasa de ~30 s, consultar).
- [x] 3.2 Escribir en `## Notas de implementación` un `HALLAZGO:` con solo cifras (sin recomendar series ni reglas): (a) % de estado completo con `Todas` y quitando cada serie (calculado con `por_ventana` en un comando desechable, no se commitea), solo meteo y con MP (h = 48, 72, 96), en valid (media, mínimo, ventanas bajo 60 %) y en test; (b) por serie, cobertura en `train` y en evaluación (mínimo y mediana entre las 37 ventanas); (c) huecos de más de 4 h por serie (cantidad, horas totales, mayor) y los 3 más largos con fecha; (d) ventanas donde el conjunto cae bajo 60 % con `Todas`.
Los pasos 3.3 a 3.5 originales (operador y cierre) pasaron a 7.3–7.5, porque el cierre ahora incluye la imputación (D41).

> Traspaso: Tramo 3 hecho (3.1-3.2: verificación real y HALLAZGO sin imputar en notas). Sigue: Tramo 4 (módulo de imputación, D41). El cierre pasó al Tramo 7.

## Tramo 4 — Módulo de imputación (D41)

Archivo nuevo `src/sinca/features/imputacion.py` y `tests/features/test_imputacion.py`. No importa `train/` ni `dashboard/`. Detalle en `design.md` (10, 11, 12, 15).

- [x] 4.1 `imputar_meteo` y `Imputacion` (design 10): reindexar a la grilla horaria, detectar huecos internos (corridas de NaN con valor observado a ambos lados), marcar `imputado` y `metodo`, y dejar intactos observados, MP, `rain` y `glob`. Tests: 4 h no se toca, borde no se imputa, columnas ajenas iguales, `imputado` = NaN que dejaron de serlo.
- [x] 4.2 Vecina (design 11 y 12): ajuste por vecina dentro de `fit` (offset para `pres`, regresión para `temp` y `wspd`, mínimo 500 horas, orden por `rmse`, segunda vecina por hora), tabla `ajustes` y huecos de 5 a 720 h. `pres` solo vecina. Tests: `pres = vecina − 3` exacto, `temp = 2x + 1` exacto, 720 h sí y 721 h no, vecina ausente en una hora deja la hora sin imputar, `fit` limita los ajustes (datos fuera del rango no cambian offset, pendiente ni `r`).
- [x] 4.3 Perfil (design 11): perfil horario de los 7 días previos al inicio de la corrida (observados, mínimo 3 días por hora), ajuste lineal a los bordes en `temp`, corridas residuales de 5 a 48 h. `temp` cae al perfil donde la vecina falta; `wspd` usa perfil y la vecina solo con `r ≥ 0,7` (`r_min`). `wspd` acotada a ≥ 0. Tests: ciclo diario con corrimiento de nivel recuperado con el ajuste de bordes, 48 h sí y 49 h no, el perfil no cambia al alterar datos posteriores al hueco, `wspd` con `r` bajo usa perfil y con `r ≥ 0,7` la vecina.
- [x] 4.4 Punto de rocío (design 11): `rhum` en huecos de 5 a 48 h con Magnus, `Td` interpolado y `rhum` recalculado con la `temp` observada de cada hora (acotado a 0–100); sin `temp` observada en el borde no se imputa, y en una hora sin `temp` observada queda NaN. Tests: `Td` constante recupera `rhum`, hora sin `temp` queda NaN, borde sin `temp` no imputa, acotado a 0–100.
- [x] 4.5 Parámetro `metodos` (design 10): fuerza `vecina`, `perfil` o `rocio` por variable (la vecina forzada ignora `r_min`; el perfil forzado no usa vecina). Tests: forzar cada método da su resultado solo, y sin `metodos` se aplica la cascada de cada variable.
- [x] 4.6 Correr `make test` y confirmar que `train/` no cambió (`git diff --stat` sin archivos de `train/`).

> Traspaso: Tramo 4 hecho (4.1-4.6): `features/imputacion.py` con `imputar_meteo`/`Imputacion` (grilla horaria, marca y método, vecina con offset/regresión y `fit`, perfil de 7 días con ajuste de bordes, punto de rocío y `metodos` forzados) y 20 tests. `make test` en verde (613). `train/` sin cambios. Sin desvíos. Sigue: Tramo 5 (calidad en huecos artificiales).

## Tramo 5 — Calidad en huecos artificiales (D41)

Archivo nuevo `dashboard/calc/meteo_imputacion.py` (sin streamlit) y `tests/dashboard/test_meteo_imputacion.py`. Detalle en `design.md` (13).

- [x] 5.1 `ancho_meteo(sinca)`: DataFrame horario de las 12 series `Estacion|variable` (`pres`, `temp`, `wspd`, `rhum` × 3 estaciones) desde el frame de SINCA (con `data.values_series` de `train/`, solo lectura) y `sinca_imputado(sinca, imp)`: frame con la forma de `sinca` con los valores imputados (`rain` y `glob` sin cambio). Tests: ida y vuelta sin imputar es igual al original (en esas columnas) y con imputación suben los valores no nulos.
- [x] 5.2 `huecos_artificiales(ancho, rondas=5, por_ronda=3, semilla=0)` (design 13): huecos por serie y tramo de largo (5–12, 13–24, 25–48, 49–168, 169–720 h) sobre corridas completamente observadas con bordes observados, a ≥ 8 días entre sí en la misma serie, sin solape entre series de una ronda y con tope de 10 % de horas observadas por serie. Tests: reproducible con la misma semilla, cumple las restricciones y nunca borra una hora ya faltante.
- [x] 5.3 `evaluar(ancho, fit=None, ...)` (design 13): por ronda borra los huecos, corre `imputar_meteo` con cada método (`vecina`, `perfil`, `regla`; `rocio` en `rhum`) y la referencia `interp` (lineal entre bordes), y compara con el valor real. Tests con una serie sintética: una imputación perfecta da RMSE, MAE y sesgo 0; el perfil en 49–168 h sale con `n = 0` sin errores; `rmse_interp` usa las mismas horas del método.
- [x] 5.4 Tabla de salida `variable, metodo, largo, n_huecos, n, cobertura, rmse, mae, sesgo, rmse_interp` con la fila `largo = "todos"` (los 5 tramos juntos, ponderado por hora) y la tabla de ajustes de `Imputacion.ajustes` completa. Tests: columnas y filas esperadas, `todos` suma los tramos.
- [x] 5.5 Correr `make test`.

> Traspaso: Tramo 5 hecho (5.1-5.5): `calc/meteo_imputacion.py` con `ancho_meteo`/`sinca_imputado`, `huecos_artificiales` (tramos, separación, tope y semilla) y `evaluar` (tabla por variable/método/tramo con `todos` + ajustes) con 11 tests. `make test` en verde (624). Sin desvíos. Sigue: Tramo 6 (página: checks y calidad).

## Tramo 6 — Página: checks y calidad (D41)

Cambios en `data.py`, `calc/meteo.py` y `pages/datos/meteo.py`. Detalle en `design.md` (14).

- [x] 6.1 `data.load_imputacion()` (`st.cache_data`, clave: carpeta y `pull_stamp`): `ancho_meteo` de `load_sinca("completo")` e `imputar_meteo(fit=None)`. `data.load_calidad_imputacion()` (caché igual): corre `evaluar` y devuelve la tabla y los ajustes. Test con el fixture (devuelve `Imputacion` y tablas sin error) y, con `data/validated/` real, que carga (se salta si no existe). Anotar los tiempos de la primera carga de cada una (si pasan de ~60 s, consultar).
- [x] 6.2 `calc/meteo.con_imputacion(zona, imp)` (design 14): `ZonaFrame` con `meteo` de las mismas 9 columnas desde `imp.valores`, reindexado a la grilla y con `interpolate_gaps` aplicado. Tests: con un hueco de 10 h rellenado, `por_ventana` sube (o queda igual) y nunca baja; sin hueco el resultado es igual; las columnas son las 9.
- [x] 6.3 En `meteo.py`: check **"Con imputación"** en Completitud mensual (`meteo_imp_comp`), con `sinca_imputado`. Test: con el fixture, el check activo no lanza error y la completitud no baja.
- [x] 6.4 En `meteo.py`: check **"Con imputación"** en Estado completo (`meteo_imp_estado`, independiente), con `con_imputacion`, el mismo selector de series y "Con MP (h)"; el título dice "con imputación" o "sin imputación". Solo las 9 series. Test: con el fixture, el % con el check no baja respecto del % sin él.
- [x] 6.5 En `meteo.py`: sección **Calidad de la imputación** con la tabla de error (filtros por variable y por largo, `st.selectbox` con claves `meteo_cal_variable` y `meteo_cal_largo`) y la tabla de ajustes. Smoke con el fixture y, con `data/validated/` real, en un test aparte que se salta si no existe.
- [x] 6.6 Correr `make test`.

> Traspaso: Tramo 6 hecho (6.1-6.6): `load_imputacion`/`load_calidad_imputacion`, `con_imputacion`, checks de imputación en completitud y estado, y sección de calidad. `make test` en verde (633). 6.3-6.5 en un commit (mismo archivo). Sigue: Tramo 7 (verificación, HALLAZGO y [OPERADOR] en 7.3).

## Tramo 7 — Verificación, HALLAZGO y cierre

- [x] 7.1 Verificar con `data/validated/` real: la página carga sin error con y sin los checks de imputación; sin imputar, el test con `Todas` y "Con MP (h)" sigue coincidiendo con la medición de 3.1 (±0,2); con imputación, el % de estado completo nunca baja respecto del de antes en ninguna ventana. Anotar tiempos de carga.
- [ ] 7.2 Agregar a `## Notas de implementación` un segundo `HALLAZGO:` con solo cifras (design 16): con imputación, % de estado completo con `Todas` y quitando cada serie (valid: media, mínimo, ventanas bajo 60 %; test), solo meteo y con MP (h = 48, 72, 96), junto a los de antes; horas imputadas por serie y método (total y en las ventanas valid y test); y las filas de la tabla de calidad (por variable, método y largo, con los huecos de más de 48 h), más la tabla de ajustes. Calculado en un comando desechable que no se commitea. Sin recomendar series ni reglas.
- [ ] 7.3 [OPERADOR] Abrir la página (`make dashboard` o `docker compose up dashboard`), confirmar que las vistas sirven (completitud, huecos, estado completo con los dos checks, calidad de la imputación) y pasar los dos HALLAZGO al arquitecto. El arquitecto deja la propuesta de series y regla en `decisions.md`; **el operador decide** (qué series salen) y retoma `dmd-entradas` con eso. Confirmar al terminar.
- [ ] 7.4 Correr `make test` y verificar el criterio de cierre (1 a 3 de `proposal.md`); el 4 lo cumple el arquitecto en 7.3.
- [ ] 7.5 Solo cuando el arquitecto lo indique: `/opsx-archive explora-meteo` y crear el tag `explora-meteo`.

> Traspaso: (se llena al terminar el Tramo 7)

## Notas de implementación

- 3.1 Verificado con `data/validated/` real. La página carga sin error (smoke `test_meteo_con_datos_reales` en verde) y `load_meteo_zona().meteo` trae las 9 de la regla B en el orden de `entradas.series_meteo`: Padre Las Casas II `pres, wspd`; Nielol `temp, rhum, pres, wspd`; Las Encinas `temp, pres, wspd`. Con `Todas` + MP, test: 41,2 / 39,9 / 38,8 % (h = 48 / 72 / 96) frente a 41,3 / 40,1 / 38,9 de `dmd-entradas` 1.4 (diferencia ≤ 0,2 puntos). Primera carga de `load_meteo_zona`: 31,1 s en frío (28,8 s en una medición repetida); al pasar de ~30 s queda la consulta al operador en 3.3.

**HALLAZGO:** cifras sobre `data/validated/` al 2026-11-21 (sin recomendar series ni reglas).

(a) Estado completo con `Todas` (9 series), tramo eval (36 valid + test); media / mínimo / nº de valid bajo 60 % / test:

| modo | valid media | valid mín | valid < 60 % | test |
| --- | --- | --- | --- | --- |
| solo meteo | 82,7 | 1,9 | 3 | 43,8 |
| MP h = 48 | 75,4 | 0,0 | 6 | 41,2 |
| MP h = 72 | 71,7 | 0,0 | 7 | 39,9 |
| MP h = 96 | 67,9 | 0,0 | 10 | 38,8 |

Tramo train (mismas 37 ventanas): solo 88,8 / 83,2 / 0 / 80,7; MP 48: 82,1 / 77,0 / 0 / 74,7; MP 72: 79,0 / 73,2 / 0 / 71,1; MP 96: 75,8 / 69,2 / 0 / 67,4.

Quitando una serie (eval). Cambian las cifras con 3 de las 9; las otras 6 dan exactamente lo de `Todas` (82,7 / 1,9 / 3 / 43,8 solo; 41,2 · 39,9 · 38,8 con MP 48 · 72 · 96):

| quitada | solo: media / mín / < 60 / test | test MP 48 | test MP 72 | test MP 96 |
| --- | --- | --- | --- | --- |
| Nielol\|rhum | 90,5 / 34,0 / 1 / 92,2 | 87,4 | 85,5 | 83,5 |
| Padre Las Casas II\|wspd | 83,1 / 1,9 / 3 / 46,3 | 43,6 | 42,4 | 41,2 |
| Las Encinas\|wspd | 83,2 / 1,9 / 3 / 43,8 | 41,2 | 39,9 | 39,9 |

Con MP y quitando `Nielol|rhum`, valid: 81,9 / 20,0 / 4 (h = 48), 77,6 / 13,6 / 4 (72), 73,3 / 7,1 / 4 (96). Quitando `Padre Las Casas II|wspd`: 75,8 / 0,0 / 6 (48), 72,1 / 0,0 / 7 (72), 68,3 / 0,0 / 9 (96). Quitando `Las Encinas|wspd`: 75,8 / 0,0 / 6 (48), 72,1 / 0,0 / 7 (72), 68,3 / 0,0 / 10 (96).

(b) Cobertura por serie: mínimo y mediana de las 37 ventanas, en train y en eval.

| serie | train mín / mediana | eval mín / mediana |
| --- | --- | --- |
| Padre Las Casas II\|pres | 95,3 / 98,6 | 79,8 / 100,0 |
| Padre Las Casas II\|wspd | 94,6 / 98,3 | 79,8 / 100,0 |
| Nielol\|temp | 98,3 / 99,1 | 89,0 / 100,0 |
| Nielol\|rhum | 87,8 / 95,7 | 1,9 / 100,0 |
| Nielol\|pres | 98,3 / 99,1 | 89,0 / 100,0 |
| Nielol\|wspd | 98,3 / 99,3 | 89,0 / 100,0 |
| Las Encinas\|temp | 93,5 / 95,1 | 34,3 / 100,0 |
| Las Encinas\|pres | 93,3 / 95,7 | 34,3 / 100,0 |
| Las Encinas\|wspd | 92,5 / 95,0 | 34,0 / 100,0 |

(c) Huecos de más de 4 h (span 2021-01-01 01:00 → 2026-11-21 23:00): cantidad / horas totales / mayor.

| serie | huecos | horas | mayor (h) |
| --- | --- | --- | --- |
| Las Encinas\|pres | 13 | 1165 | 698 |
| Las Encinas\|rain | 13 | 1642 | 693 |
| Las Encinas\|rhum | 180 | 49382 | 11585 |
| Las Encinas\|temp | 13 | 1227 | 698 |
| Las Encinas\|wspd | 20 | 1286 | 700 |
| Nielol\|glob | 5 | 39141 | 23619 |
| Nielol\|pres | 13 | 167 | 56 |
| Nielol\|rain | 29 | 3340 | 893 |
| Nielol\|rhum | 192 | 4817 | 428 |
| Nielol\|temp | 13 | 163 | 56 |
| Nielol\|wspd | 12 | 153 | 56 |
| Padre Las Casas II\|glob | 9 | 51519 | 23619 |
| Padre Las Casas II\|pres | 23 | 617 | 127 |
| Padre Las Casas II\|rain | 23 | 617 | 127 |
| Padre Las Casas II\|rhum | 81 | 32139 | 15243 |
| Padre Las Casas II\|temp | 8 | 31396 | 12867 |
| Padre Las Casas II\|wspd | 29 | 905 | 127 |

Los 3 más largos: `Nielol|glob` 2024-03-12 21:00 → 2026-11-21 23:00 (23619 h); `Padre Las Casas II|glob` 2024-03-12 21:00 → 2026-11-21 23:00 (23619 h); `Padre Las Casas II|glob` 2021-01-01 01:00 → 2023-04-21 09:00 (20170 h). Mayor hueco de cada serie de la regla B: Padre Las Casas II `pres` y `wspd` 2023-10-23 09:00 → 2023-10-28 15:00 (127 h); Nielol `temp`, `pres` y `wspd` 2025-11-18 09:00 → 2025-11-20 16:00 (56 h); Nielol `rhum` 2025-10-29 18:00 → 2025-11-16 13:00 (428 h); Las Encinas `temp` y `pres` 2022-12-22 08:00 → 2023-01-20 09:00 (698 h); Las Encinas `wspd` 2022-12-22 08:00 → 2023-01-20 11:00 (700 h).

(d) Ventanas bajo 60 % con `Todas` (eval; en train no hay ninguna). Solo meteo (4): 2023-01 34,0 %; 2025-11 1,9 %; 2025-12 34,1 %; test 43,8 %. MP h = 48 (7): 2023-01 20,0; 2023-04 57,4; 2023-10 57,9; 2024-02 59,9; 2025-11 0,0; 2025-12 33,2; test 41,2. MP h = 72 (8): 2023-01 13,6; 2023-04 54,1; 2023-10 54,7; 2024-02 53,0; 2025-02 56,5; 2025-11 0,0; 2025-12 33,2; test 39,9. MP h = 96 (11): 2023-01 7,1; 2023-04 50,8; 2023-10 49,3; 2024-02 46,1; 2024-04 59,9; 2025-02 53,0; 2025-04 54,4; 2025-10 58,3; 2025-11 0,0; 2025-12 32,4; test 38,8.

- 6.1 Tiempos reales (`data/validated/`): primera `load_imputacion` 6,8 s (`ancho` 51623 × 12); primera `load_calidad_imputacion` 7,9 s (tabla 48 filas, 18 de ajustes). Bajo el umbral de 60 s.

- 7.1 Verificado con `data/validated/` real. La página carga sin error con y sin los checks de imputación (`test_meteo_imputacion_con_datos_reales` y `test_meteo_con_datos_reales` en verde). Sin imputar, `Todas` + MP, test: 41,2 / 39,9 / 38,8 % (h = 48 / 72 / 96), igual que 3.1 (diferencia ≤ 0,03 puntos). Con imputación ninguna ventana baja, en eval y en train, con y sin MP. Tiempos: `load_meteo_zona` 26,4 s, `load_imputacion` 4,9 s, `con_imputacion` 0,3 s, `load_calidad_imputacion` 7,9 s.
