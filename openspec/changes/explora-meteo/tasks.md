Change exploratorio (D13): tramos base 1-2, `## Iteraciones` abierta y Tramo 3 de cierre. Reglas en `AGENTS.md` ("Changes exploratorios"). Se intercala antes de retomar `dmd-entradas`, que queda pausado tras su Tramo 3 (D40); no tocar `openspec/changes/dmd-entradas/`. Tag al cerrar: `explora-meteo` (sin número, no cambia el plan). En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test`. Solo lectura de `data/validated/`; `train/` no cambia. Detalle en `design.md`.

## Tramo 1 — Cálculos y tests

- [ ] 1.1 `dashboard/calc/quality.py` (design 3): `monthly_completeness(sinca, pollutants=None, span=None)`. Con `span` la grilla es la del rango y una serie sin datos sale con 0 %. Tests: sin parámetros nuevos da el resultado de hoy (regresión sobre el fixture de `test_quality.py`), `pollutants` lee otras columnas, `span` con una serie vacía y un mes sin datos.
- [ ] 1.2 `quality.py`: `target_gaps(features, top=10, span=None)`. `top=None` no recorta, `span` cuenta el borde inicial y final, y las corridas se separan con `pd.Timedelta(hours=1)` (no con ns). Tests: regresión por defecto, `top=None`, borde de 10 h con `span`, y el mismo resultado con `datetime64[ns]` y `[us]`.
- [ ] 1.3 Crear `dashboard/calc/meteo.py` (design 4): `huecos_meteo(sinca, span, min_horas=5)` y `resumen_huecos(huecos, series)`. Tests: hueco de 4 h no aparece y de 5 h sí (inicio, fin, horas), serie sin huecos con ceros, serie sin datos no rompe.
- [ ] 1.4 `meteo.py`: `completo_mask`, `por_ventana`, `por_serie_ventana` y `efecto_quitar` (design 4). Tests con `zona_frame.build` (interpolación real): hueco de 4 h → 0 h incompletas y de 5 h → 28; conjunto = Y entre series y quitar una serie no baja el %; denominador cuenta las horas fuera de la grilla; 37 ventanas (36 valid + test) con `eval` y con `train`; `efecto_quitar` con una serie culpable conocida.
- [ ] 1.5 Correr `make test`.

> Traspaso:

## Tramo 2 — Carga, página y registro

- [ ] 2.1 `dashboard/data.py` (design 5): `load_meteo_zona()` con `st.cache_data` (clave: carpeta y `pull_stamp`). Devuelve `ZonaFrame.meteo` de `from_validated(..., entradas=("meteo",))` o un DataFrame vacío. Test con el fixture (no falla y es un DataFrame) y, con `data/validated/` real, que las columnas son las 9 de `entradas.series_meteo` (se salta si no existe).
- [ ] 2.2 Crear `pages/datos/meteo.py` (design 1, 2 y 7): `TITLE = "Meteo"`, `RANGO = "completo"`, `render()` con aviso si no hay datos y la sección **Completitud mensual** (heatmap de todas las variables de meteo, rango fijo).
- [ ] 2.3 En `meteo.py`: sección **Huecos de más de 4 h** (resumen por serie, línea de tiempo con `px.timeline` y lista con inicio, fin y horas).
- [ ] 2.4 En `meteo.py`: sección **Estado completo (24 retardos)** con el selector de series (design 6: `Todas`, `Sin Nielol|rhum`, `Elegir`; claves fijas `meteo_conjunto`, `meteo_series`, `meteo_tramo`), barras por ventana con línea en 60 %, heatmap serie × ventana y la tabla de `efecto_quitar`. Conjunto vacío o sin series: `st.info`.
- [ ] 2.5 Registrar Meteo en Datos (`registry.py`) y actualizar `test_registry.py`. El smoke recorre la página con el fixture y, con `data/validated/` real, en un test aparte que se salta si no existe (como `test_energia_con_datos_reales`).
- [ ] 2.6 Correr `make test`.

> Traspaso:

## Iteraciones

Ítems de una línea del operador: `- [ ] I<n> [Meteo] <qué>`. El implementador toma 1 a 3 por sesión, un commit por ítem. Se detiene si un ítem pide una página nueva, una fuente de datos (Open-Meteo, `blh`) o una dependencia.

## Tramo 3 — Verificación, HALLAZGO y cierre

- [ ] 3.1 Verificar con `data/validated/` real: la página carga sin error, las columnas de `load_meteo_zona()` son las 9 de la regla B y el estado completo con `Todas` coincide entre el cálculo y la tabla `efecto_quitar`. Anotar el tiempo de la primera carga (si pasa de ~30 s, consultar).
- [ ] 3.2 Escribir en `## Notas de implementación` un `HALLAZGO:` con solo cifras (sin recomendar series ni reglas): (a) % de estado completo con `Todas` y quitando cada serie, en valid (media, mínimo, ventanas bajo 60 %) y en test; (b) por serie, cobertura en `train` y en evaluación (mínimo y mediana entre las 37 ventanas); (c) huecos de más de 4 h por serie (cantidad, horas totales, mayor) y los 3 más largos con fecha; (d) ventanas donde el conjunto cae bajo 60 % con `Todas`.
- [ ] 3.3 [OPERADOR] Abrir la página (`make dashboard` o `docker compose up dashboard`), confirmar que las tres vistas sirven y pasar el HALLAZGO al arquitecto. El arquitecto deja la propuesta de series y regla en `decisions.md`; **el operador decide** y retoma `dmd-entradas` con eso. Confirmar al terminar.
- [ ] 3.4 Correr `make test` y verificar el criterio de cierre (1 a 3 de `proposal.md`); el 4 lo cumple el arquitecto en 3.3.
- [ ] 3.5 Solo cuando el arquitecto lo indique: `/opsx-archive explora-meteo` y crear el tag `explora-meteo`.

> Traspaso:

## Notas de implementación
