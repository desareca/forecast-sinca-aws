Change exploratorio (D13): tramos base 1-2, `## Iteraciones` abierta y Tramo 3 de cierre. Reglas en `AGENTS.md` ("Changes exploratorios"). Se intercala antes de retomar `dmd-entradas`, que queda pausado tras su Tramo 3 (D40); no tocar `openspec/changes/dmd-entradas/`. Tag al cerrar: `explora-meteo` (sin número, no cambia el plan). En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test`. Solo lectura de `data/validated/`; `train/` no cambia. Detalle en `design.md`.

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

## Tramo 3 — Verificación, HALLAZGO y cierre

- [x] 3.1 Verificar con `data/validated/` real: la página carga sin error, las columnas de `load_meteo_zona().meteo` son las 9 de la regla B y, con `Todas` y "Con MP (h)", el % del test coincide (±2 puntos) con la medición 1.4 del traspaso de `dmd-entradas` (h = 48: 41,3; 72: 40,1; 96: 38,9; ese cálculo no cuenta como incompletas las horas sin target y este sí las de fuera de la grilla). Si no coincide, anotar la diferencia y parar (caso 2). Anotar el tiempo de la primera carga (si pasa de ~30 s, consultar).
- [ ] 3.2 Escribir en `## Notas de implementación` un `HALLAZGO:` con solo cifras (sin recomendar series ni reglas): (a) % de estado completo con `Todas` y quitando cada serie (calculado con `por_ventana` en un comando desechable, no se commitea), solo meteo y con MP (h = 48, 72, 96), en valid (media, mínimo, ventanas bajo 60 %) y en test; (b) por serie, cobertura en `train` y en evaluación (mínimo y mediana entre las 37 ventanas); (c) huecos de más de 4 h por serie (cantidad, horas totales, mayor) y los 3 más largos con fecha; (d) ventanas donde el conjunto cae bajo 60 % con `Todas`.
- [ ] 3.3 [OPERADOR] Abrir la página (`make dashboard` o `docker compose up dashboard`), confirmar que las tres vistas sirven y pasar el HALLAZGO al arquitecto. El arquitecto deja la propuesta de series y regla en `decisions.md`; **el operador decide** y retoma `dmd-entradas` con eso. Confirmar al terminar.
- [ ] 3.4 Correr `make test` y verificar el criterio de cierre (1 a 3 de `proposal.md`); el 4 lo cumple el arquitecto en 3.3.
- [ ] 3.5 Solo cuando el arquitecto lo indique: `/opsx-archive explora-meteo` y crear el tag `explora-meteo`.

> Traspaso:

## Notas de implementación

- 3.1 Verificado con `data/validated/` real. La página carga sin error (smoke `test_meteo_con_datos_reales` en verde) y `load_meteo_zona().meteo` trae las 9 de la regla B en el orden de `entradas.series_meteo`: Padre Las Casas II `pres, wspd`; Nielol `temp, rhum, pres, wspd`; Las Encinas `temp, pres, wspd`. Con `Todas` + MP, test: 41,2 / 39,9 / 38,8 % (h = 48 / 72 / 96) frente a 41,3 / 40,1 / 38,9 de `dmd-entradas` 1.4 (diferencia ≤ 0,2 puntos). Primera carga de `load_meteo_zona`: 31,1 s en frío (28,8 s en una medición repetida); al pasar de ~30 s queda la consulta al operador en 3.3.
