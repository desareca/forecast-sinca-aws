## Context

- `data/validated/sinca/` trae por estación (`Las Encinas`, `Nielol`, `Padre Las Casas II`) las columnas de meteo `temp`, `rhum`, `pres`, `rain`, `wspd`, `glob` (`wdir` está en `MET_VARS` pero no se ingesta). Horario, 2021-01-01 → 2026-11-21 23:00, `timestamp` con zona (America/Santiago).
- Cobertura 2024-2025 medida por el arquitecto (fracción de horas con dato): Ñielol `temp` 0,99, `rhum` 0,92, `pres` 0,99, `wspd` 0,99, `glob` ~0; Las Encinas `temp` 0,98, `rhum` 0,10, `pres` 0,98, `wspd` 0,98, `glob` 0; Padre Las Casas II `temp` y `rhum` ~0, `pres` 0,98, `wspd` 0,97, `glob` ~0. La regla B (D19, D38) deja 9: Ñielol `temp, rhum, pres, wspd`; Las Encinas `temp, pres, wspd`; Padre Las Casas II `pres, wspd`.
- `zona_frame.from_validated(..., entradas=("meteo",)).meteo` es la matriz de esas 9 series sobre la grilla horaria, con los huecos internos ≤ 4 h interpolados (`interpolate_gaps`). Es el mismo objeto que usará el DMDc: medir sobre él evita escribir otra definición.
- `ZonaFrame.values` y `observado` traen las 6 series de MP (interpoladas ≤ 4 h y su máscara de observación): con la meteo, son todo lo que hace falta para la regla estricta de D28.
- `calc/quality.py` tiene `monthly_completeness` y `target_gaps`. Hoy `monthly_completeness` mira solo `TARGET_VARS` y mide cada serie dentro de su propio tramo; `target_gaps` mide entre la primera y la última fila y recorta a `top`.
- Host con pandas 3 (el contenedor fija `<3.0`): `target_gaps` parte las corridas comparando con `3_600_000_000_000` ns, y con resolución `us` cada hora faltante sale como un hueco. En el contenedor no falla; se hace independiente de la resolución al tocarla.
- Medido por el arquitecto sobre `data/validated/` (horas hora a hora, todo el historial) para la imputación:
  - Correlación horaria entre estaciones: `temp` 0,95–0,98 y `pres` 0,95–0,98; `wspd` 0,55–0,71 (solo Las Encinas ~ PLC II llega a 0,71); `rhum` sin correlación útil (PLC II y Las Encinas casi no tienen datos). Offset medio de `pres` entre estaciones: 2 a 5 hPa.
  - Horas en huecos internos de 5 a 48 h: `pres` ~600, `temp` ~250, `wspd` ~870, `rhum` ~4.600 (Ñielol ~2.240). Los huecos grandes de las series de la regla B son de más de 48 h (Las Encinas ~700 h, Ñielol `rhum` 428 h, PLC II 127 h): la vecina (hasta 720 h) los puede cubrir en `pres`, `temp` y `wspd`; el perfil y el punto de rocío no.
- `zona_frame.interpolate_gaps` ya interpola los huecos internos ≤ 4 h. La imputación empieza en 5 h y no repite esa interpolación.

## Goals / Non-Goals

**Goals:** una página Meteo con tres vistas, cálculos puros y probados, un módulo de imputación compartido con su calidad medida, y cifras (antes y después de imputar) para decidir qué series entran al DMDc y con qué regla.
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

**10. Módulo compartido `src/sinca/features/imputacion.py`.** No importa `train/` ni `dashboard/` (`zona_frame` ya importa `features`; el ciclo se evita no repitiendo `interpolate_gaps`). Función:

```
imputar_meteo(ancho, fit=None, metodos=None, min_horas=5,
              max_horas_vecina=720, max_horas_local=48,
              r_min=0.7, dias_perfil=7, min_dias=3) -> Imputacion
```

- `ancho`: DataFrame con índice horario y columnas `Estacion|variable` (`SERIE_SEP`). Se reindexa a la grilla horaria regular. Solo las variables `pres`, `temp`, `wspd` y `rhum` se imputan; cualquier otra columna (`rain`, `glob`, MP) se devuelve igual.
- `Imputacion` (dataclass): `valores` (mismo formato, con lo imputado), `imputado` (bool, misma forma), `metodo` (texto por hora: `""`, `vecina`, `perfil`, `rocio`) y `ajustes` (una fila por serie y vecina candidata: `serie`, `vecina`, `n`, `r`, `pendiente`, `intercepto`, `offset`, `rmse`, `elegida`, `usa_vecina`).
- Un valor observado nunca cambia. Un valor imputado nunca se usa como dato para imputar otro (ni como vecina ni en el perfil); la única excepción son los bordes del perfil (punto 11), que pueden ser horas imputadas por la vecina.
- `metodos` (`{variable: nombre}`) fuerza un método (`vecina`, `perfil` o `rocio`), para medir su error solo: la vecina forzada ignora `r_min` y el perfil forzado no usa vecina. Sin `metodos` se aplica la regla de cada variable.

**11. Reglas por variable.** Hueco = corrida de NaN consecutivos con valor observado a ambos lados, de largo `n`. Los huecos de borde (inicio o fin de la serie) no se imputan. `n ≤ 4` no se toca (lo interpola `interpolate_gaps`). Los de `n > 720` no se imputan. La vecina cubre `5 ≤ n ≤ 720`; el perfil y el punto de rocío, solo `5 ≤ n ≤ 48`.

- *Vecina* (`pres`, `temp`, `wspd`): cada serie tiene hasta 2 vecinas (las otras estaciones, misma variable) ajustadas con las horas en que ambas están observadas dentro de `fit` (mínimo 500 horas). Se ordenan por `rmse` del ajuste; se usa la mejor en cada hora y, si en esa hora falta, la segunda. `pres`: `y = x + offset` con `offset` = media de la diferencia. `temp` y `wspd`: regresión lineal `y = a + b·x`. `wspd` solo con vecinas de `r ≥ r_min`. El resultado de `wspd` se acota a ≥ 0.
- *Perfil* (`temp` y `wspd`, sobre lo que la vecina no cubrió): se aplica a las corridas residuales de 5 a 48 h. Perfil horario = promedio por hora local del día de los `dias_perfil` días previos al inicio de la corrida (168 h antes), solo con valores observados y con al menos `min_dias` días con dato esa hora; si falta una hora, la corrida no se imputa. En `temp` el perfil se ajusta a los bordes: se suma un desvío que va linealmente del desvío del borde izquierdo (`x[t0-1]` menos perfil de esa hora) al del derecho (`x[t1+1]` menos perfil). Los bordes son el valor más cercano de cada lado, observado o imputado por la vecina. En `wspd` no hay ajuste de bordes. Las corridas residuales de ≤ 4 h quedan para `interpolate_gaps`.
- *Punto de rocío* (`rhum`, huecos de 5 a 48 h): con Magnus (`a = 17,62`, `b = 243,12 °C`) se calcula `Td` en los dos bordes con su `temp` y `rhum` observadas (si falta la `temp` observada de un borde, no se imputa), se interpola `Td` linealmente y en cada hora del hueco con `temp` **observada** se recalcula `rhum` (acotada a 0–100). Las horas sin `temp` observada quedan en NaN. No hay vecina para `rhum`.
- *`pres`*: solo vecina. Si falta la vecina en una hora, esa hora queda sin imputar.
- El `ancho` que se pasa trae las 12 series (4 variables × 3 estaciones), aunque el estado use solo 9: la vecina de una serie puede ser una que la regla B excluye.

**12. Ajuste por rango (`fit`).** `fit = (ini, fin)` limita al rango las horas con que se ajustan la vecina, el offset, la regresión y la correlación `r`; con `None` se usa todo el historial. El perfil y el ajuste de bordes son locales y no usan `fit`.
- **Dashboard:** `fit = None` (todo el historial). Es una exploración; su cifra de error es algo optimista porque el ajuste ve datos posteriores al hueco.
- **Modelo (más adelante, `dmd-entradas`):** `fit` = el `train` de cada ventana, de modo que los huecos de valid y test se rellenan con ajustes hechos solo con el train. Nada de esto se implementa aquí.
- **Causalidad (anotado para el modelo):** los métodos de borde (perfil ajustado, punto de rocío) y la interpolación usan el valor del borde derecho, que puede ser posterior a la hora `t` del estado. Antes de usar la imputación en el DMDc hay que exigir que el hueco haya cerrado antes de `t`, como D28 hace con los huecos ≤ 4 h.

**13. Calidad en huecos artificiales (`dashboard/calc/meteo_imputacion.py`).**
- `huecos_artificiales(ancho, rondas=5, por_ronda=3, semilla=0)`: por serie de las 4 variables, `por_ronda` huecos por cada tramo de largo `5–12`, `13–24`, `25–48`, `49–168` y `169–720` h (largo uniforme dentro del tramo). Un hueco válido es una corrida **completamente observada**, con la hora previa y la posterior observadas. En una ronda: los huecos de una serie quedan a ≥ 8 días entre sí, los de series distintas no se solapan en el tiempo (la vecina queda observada salvo huecos reales) y no se borra más de 10 % de las horas observadas de una serie. Semilla fija, resultado reproducible.
- `evaluar(ancho, ...)`: en cada ronda borra los huecos (pone NaN), corre `imputar_meteo` por método y compara con el valor real. Métodos por variable: `pres` {`vecina`}; `temp` {`vecina`, `perfil`, `regla`}; `wspd` {`vecina`, `perfil`, `regla`}; `rhum` {`rocio`}; más la referencia `interp` (interpolación lineal entre los bordes, sin límite de largo). `regla` es la cascada por defecto.
- Tabla `variable, metodo, largo, n_huecos, n, cobertura, rmse, mae, sesgo, rmse_interp`. `n` son las horas que el método imputó; `cobertura` = `n` / horas borradas; `sesgo` = imputado − real; `rmse_interp` es el RMSE de la interpolación lineal **en las mismas horas** que el método (compara sin mezclar horas distintas). Una fila `largo = "todos"` agrupa los 5 tramos. Un método que no cubre un tramo (p. ej. el perfil sobre 48 h) sale con `n = 0` y sin errores. Se pondera por hora (todas las estaciones juntas).
- Los ajustes (`Imputacion.ajustes`) del `ancho` completo van en una tabla aparte, para decidir el umbral `r_min`.

**14. Integración con el dashboard.**
- `data.load_imputacion()` (`st.cache_data`, clave: carpeta y `pull_stamp`): arma el `ancho` de las 12 series desde `load_sinca("completo")` (`calc/meteo_imputacion.ancho_meteo`) y corre `imputar_meteo(fit=None)`. `data.load_calidad_imputacion()` (caché igual): corre `evaluar` y devuelve la tabla.
- *Completitud mensual:* check `meteo_imp_comp` ("Con imputación", apagado). Con el check, `calc/meteo_imputacion.sinca_imputado(sinca, imp)` entrega un frame con la forma de `sinca` en que las variables imputadas llevan los valores imputados (`rain` y `glob` sin cambio) y se pasa a `monthly_completeness`.
- *Estado completo:* check `meteo_imp_estado` ("Con imputación", apagado), independiente del anterior. Con el check, `calc/meteo.con_imputacion(zona, imp)` devuelve un `ZonaFrame` (`dataclasses.replace`) cuyo `meteo` toma las mismas 9 columnas desde `imp.valores`, reindexadas a la grilla y con `interpolate_gaps` (≤ 4 h) aplicado después, como en `build`. `meteo_observado` no cambia (la página no lo usa). Solo las 9 series de la regla B, con los mismos selectores y el mismo check "Con MP (h)". El título agrega "con imputación" o "sin imputación".
- *Calidad de la imputación:* sección al final de la página: la tabla de error (filtros por variable y por largo) y la tabla de ajustes. Si el primer cálculo pasa de ~60 s, se anota y se consulta.

**15. Pruebas de la imputación.** Series sintéticas con ciclo diario y vecina conocida, sin datos reales:
- `pres` con vecina = `pres − 3`: el valor imputado es exacto; con la vecina ausente en la hora, queda sin imputar.
- `temp` con `y = 2x + 1`: regresión exacta; sin vecina, el perfil ajustado recupera un ciclo diario con corrimiento de nivel (error cercano a 0); sin ajuste de bordes el error sería el corrimiento.
- `wspd`: con `r` bajo usa el perfil, con `r ≥ 0,7` la vecina; forzar `vecina` ignora `r_min`.
- `rhum`: con `Td` constante y `temp` observada recupera `rhum`; sin `temp` observada en una hora, esa hora queda NaN; acotada a 0–100.
- Largos: 4 h no se toca; 5 h sí; 48 h con perfil sí y 49 h no; con vecina hasta 720 h sí y 721 h no; hueco de borde no se imputa.
- No toca MP, `rain` ni `glob`, no cambia ningún valor observado, y `imputado` coincide con los NaN que dejaron de serlo.
- `fit`: cambiar datos fuera del rango no cambia los ajustes; el perfil no usa datos posteriores al hueco (cambiar el futuro no lo altera).
- Calidad: `huecos_artificiales` es reproducible con la misma semilla, respeta las restricciones del punto 13, y una imputación perfecta da error 0.

**16. Insumos para la propuesta, con imputación.** Además del punto 9, el implementador anota como `HALLAZGO:` (solo cifras, sin recomendar), con `Con imputación` activo: % de estado completo (valid y test) con todas y quitando cada serie, solo meteo y con MP; ventanas bajo 60 %; horas imputadas por serie y método; y las filas de error por variable, método y largo de la tabla de calidad, junto al antes. Se calculan con un comando desechable.

## Risks / Trade-offs

- La imputación recupera poco de los huecos grandes que dominan la baja del test (Las Encinas ~700 h cae en la ventana 2023-01; Ñielol `rhum` 428 h, en 2025-11): la vecina de `temp` y `wspd` los puede cubrir, pero `rhum` no tiene vecina y queda como está. Es un resultado, no un fallo.
- La calidad con huecos artificiales mide error de método; en un hueco real puede faltar además la vecina. `cobertura` lo refleja en parte.
- `wspd` con `r_min = 0,7` solo usa vecina en la pareja Las Encinas ~ PLC II; el resto cae al perfil. El umbral se ve en la tabla de calidad y se ajusta en una iteración.
- `from_validated` arma las features de 6 series: la primera carga puede tardar unos segundos (la caché la amortiza). Si pasa de ~30 s, se anota y se consulta.
- La grilla de `ZonaFrame` empieza en la primera hora con dato (2021-01-01 01:00): la primera hora de las ventanas más antiguas cuenta como incompleta. Efecto despreciable; se deja.
- Con el check "Con MP (h)" el % es el de horas con estado usable, no el de filas evaluadas: el DMDc además necesita target en `t` (las últimas 24 h de la grilla no lo tienen). Diferencia despreciable; se deja. Sin el check, el % mide solo la meteo y es cota superior.
