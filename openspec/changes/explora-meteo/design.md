## Context

- `data/validated/sinca/` trae por estación (`Las Encinas`, `Nielol`, `Padre Las Casas II`) las columnas de meteo `temp`, `rhum`, `pres`, `rain`, `wspd`, `glob` (`wdir` está en `MET_VARS` pero no se ingesta). Horario, 2021-01-01 → 2026-11-21 23:00, `timestamp` con zona (America/Santiago).
- Cobertura 2024-2025 medida por el arquitecto (fracción de horas con dato): Ñielol `temp` 0,99, `rhum` 0,92, `pres` 0,99, `wspd` 0,99, `glob` ~0; Las Encinas `temp` 0,98, `rhum` 0,10, `pres` 0,98, `wspd` 0,98, `glob` 0; Padre Las Casas II `temp` y `rhum` ~0, `pres` 0,98, `wspd` 0,97, `glob` ~0. La regla B (D19, D38) deja 9: Ñielol `temp, rhum, pres, wspd`; Las Encinas `temp, pres, wspd`; Padre Las Casas II `pres, wspd`.
- `zona_frame.from_validated(..., entradas=("meteo",)).meteo` es la matriz de esas 9 series sobre la grilla horaria, con los huecos internos ≤ 4 h interpolados (`interpolate_gaps`). Es el mismo objeto que usará el DMDc: medir sobre él evita escribir otra definición.
- `ZonaFrame.values` y `observado` traen las 6 series de MP (interpoladas ≤ 4 h y su máscara de observación): con la meteo, son todo lo que hace falta para la regla estricta de D28.
- `calc/quality.py` tiene `monthly_completeness` y `target_gaps`. Hoy `monthly_completeness` mira solo `TARGET_VARS` y mide cada serie dentro de su propio tramo; `target_gaps` mide entre la primera y la última fila y recorta a `top`.
- Host con pandas 3 (el contenedor fija `<3.0`): `target_gaps` parte las corridas comparando con `3_600_000_000_000` ns, y con resolución `us` cada hora faltante sale como un hueco. En el contenedor no falla; se hace independiente de la resolución al tocarla.

## Goals / Non-Goals

**Goals:** una página Meteo con tres vistas, cálculos puros y probados, y cifras para decidir qué series entran al DMDc y con qué regla.
**Non-Goals:** ver "Fuera de alcance" de la propuesta.

## Decisions

**1. Página nueva, no extender Calidad.** `pages/datos/meteo.py` (`TITLE = "Meteo"`, `RANGO = "completo"`) y una línea en `registry.py` (Datos pasa a 5 páginas). Calidad queda como está.

**2. Qué se grafica.**
- *Completitud mensual y huecos:* todas las variables de meteo presentes en `sinca` (`MET_VARS` ∩ columnas), por estación; serie = `Estacion|variable` (`SERIE_SEP`). Rango fijo: del primer al último `timestamp` de `sinca`. Una serie sin ningún dato sale con 0 % en todos los meses (fila roja, no ausente).
- *Estado completo:* solo las 9 series de la regla B (columnas de `ZonaFrame.meteo`). Es lo que el DMDc podría usar; las que la regla B ya excluye no se evalúan aquí.

**3. `quality.py` (cambios opcionales, resultado por defecto igual).**
- `monthly_completeness(sinca, pollutants=None, span=None)`: `pollutants` va a `to_long`; con `span = (ini, fin)` la grilla es la del rango (no la de la serie) y una serie sin datos suma 0 %.
- `target_gaps(features, top=10, span=None)`: `top=None` no recorta; con `span` la grilla es la del rango, así que el borde inicial y final también cuentan como hueco. La separación de corridas compara con `pd.Timedelta(hours=1)`. Las series sin ninguna fila no aparecen (se informan en el resumen por su 0 %).
- Tests de regresión: el resultado sin los parámetros nuevos es el de hoy.

**4. `calc/meteo.py` (puro, sin streamlit).**
- `huecos_meteo(sinca, span, min_horas=5)`: `to_long` de las variables de meteo, sin nulos, a `target_gaps(top=None, span=span)` y filtra `horas ≥ 5` (más de 4 h). Columnas `serie, inicio, fin, horas`, ordenado por serie e inicio.
- `resumen_huecos(huecos, series)`: por serie, `n_huecos`, `horas_en_huecos` y `hueco_max_horas`; las series sin huecos salen con ceros.
- `completo_mask(meteo, series, retardos=24)`: hora `t` completa si cada serie elegida tiene valor finito en `t-23 … t` (incluye `t`; `rolling(24)` sobre `notna`, Y entre series). `meteo` es `ZonaFrame.meteo`, ya interpolada.
- `mp_mask(values, observado, h)`: máscara de MP del DMDc con la regla estricta de D28. La hora `t` es usable si las 6 series de MP (`ZonaFrame.values`, ya interpoladas ≤ 4 h) tienen valor finito en `t-h+1 … t` y la fila `t` está observada en las 6 (`ZonaFrame.observado`, sin interpolar). Mismo criterio que `dmd.state_mask` sobre `delay_states`, pero con `rolling` para no armar la matriz de estados. `h` ∈ {48, 72, 96} (el espacio de D38).
- `por_ventana(meteo, series, tramo, mp=None)`: las 37 ventanas (`partition.windows()` + `test`). `tramo = "eval"` mide la hora en `valid` (36) o `test`; `tramo = "train"` en el `train` de cada ventana. Columnas `ventana, ini, fin, horas, completas, pct`. Con `mp = (values, observado, h)` la hora debe cumplir además `mp_mask`: es el % de horas con estado del DMDc completo. **Denominador:** todas las horas del tramo; una hora fuera de la grilla cuenta como incompleta.
- `por_serie_ventana(meteo, series, tramo, mp=None)`: matriz serie × ventana con el % de cada serie sola (misma definición y mismo `mp`).
- Cifra de control: un hueco de 5 h deja 28 h sin estado completo (`t` desde el primer faltante hasta 23 h después del último); uno de 4 h se interpola y no deja ninguna. En MP, un hueco de 4 h se interpola pero sus 4 horas no son usables como `t` (no observadas); uno de 5 h deja además `h − 1` horas sin estado después del hueco.

**5. Carga.** `data.load_meteo_zona()` con `st.cache_data` (clave: carpeta y `pull_stamp`): devuelve el `ZonaFrame` de `from_validated(sinca, open_meteo, feriados, entradas=("meteo",))`, del que se usan `meteo` (9 series), `values` y `observado` (las 6 de MP). Si la regla B no deja series, `meteo` es `None` y la página avisa. Es la única llamada a `train/`; no se escribe nada.

**6. Selector de series y check de MP.** `st.radio` con clave fija `meteo_conjunto`: `Todas` · `Sin Nielol|rhum` · `Elegir`; con `Elegir`, `st.multiselect` (`meteo_series`, defecto las 9) para quitar de a una. Un segundo `st.radio` (`meteo_tramo`) cambia entre evaluación y train. `st.checkbox` **"Con MP (h)"** (`meteo_mp`, apagado por defecto) y, si está activo, `st.selectbox` `meteo_h` con 48 / 72 / 96 (defecto 96, el caso más exigente de D39): combina la meteo elegida con `mp_mask` y da el % de horas con estado del DMDc completo. Un título indica si se mide "solo meteo" o "meteo + MP (h = …)". Si el conjunto queda vacío, `st.info`. Las opciones se sanean contra las series disponibles. `Nielol|rhum` solo se ofrece si existe.

**7. Gráficos.** Heatmap de completitud como el de Calidad (`px.imshow`, RdBu, 0–100). Huecos: un resumen por serie (cantidad, horas, mayor) y la lista (serie, inicio, fin, horas), sin gráfico de línea de tiempo. Estado completo: barras por ventana del conjunto con línea en 60 % (referencia visual de la guardia de D39) y heatmap serie × ventana. Sin tabla de "efecto de quitar": el operador lo ve con el selector. Textos en español, `use_container_width`.

**8. Pruebas.** Datos sintéticos construidos con `zona_frame.build` (la interpolación es la real). Cubren los casos de `tasks.md`. El smoke de página corre con el fixture del dashboard (rama sin series o con ellas) y, si existe `data/validated/`, con los datos reales (se salta si no). `train/` no cambia: un test del conjunto de series (`from_validated(...).meteo.columns` = `series_meteo`) corre solo con `data/` real.

**9. Insumos para la propuesta.** El implementador anota como `HALLAZGO:` solo cifras, sin recomendar, calculadas con `por_ventana` en un comando desechable (no se commitea): % de estado completo (valid y test) con todas y quitando cada serie, solo meteo y con MP (h = 48, 72, 96); ventanas bajo 60 %; cobertura de cada serie en `train` y en evaluación (mín y mediana entre ventanas); huecos > 4 h por serie. El arquitecto las usa para proponer qué series entran y con qué regla (cobertura por ventana en vez de solo 2024-2025) y la deja en `decisions.md`.

## Risks / Trade-offs

- `from_validated` arma las features de 6 series: la primera carga puede tardar unos segundos (la caché la amortiza). Si pasa de ~30 s, se anota y se consulta.
- La grilla de `ZonaFrame` empieza en la primera hora con dato (2021-01-01 01:00): la primera hora de las ventanas más antiguas cuenta como incompleta. Efecto despreciable; se deja.
- Con el check "Con MP (h)" el % es el de horas con estado usable, no el de filas evaluadas: el DMDc además necesita target en `t` (las últimas 24 h de la grilla no lo tienen). Diferencia despreciable; se deja. Sin el check, el % mide solo la meteo y es cota superior.
