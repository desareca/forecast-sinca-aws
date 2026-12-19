## Context

Change exploratorio (D13). El dashboard ya tiene Modelos (D26), DMD (D33–D35) y AE (D53). `calibracion-salida` (D65) dejó las campañas `cal-*` (Grupo 1, calibración V0 al final del ajuste) y `calep-*` (Grupo 2, V2+V4+V1 por época) importadas, y la tarea 5.5b midió V2+V4+V1 en local sin guardar predicciones. `koopman-hp` y sus derivados escriben `zona/hp_modos.parquet`, `hp_linealidad.parquet` y `hp_corte.parquet`, que ninguna página lee.

Hoy: el filtro de cobertura de Modelos excluye todo `koopman_hp` con `fase = busqueda`, lo que deja fuera `cal-khp-lc`, `cal-khp-rid-c` y sus originales. Las alternas `@bc` se listan con la etiqueta "corrección σ²/2", que no corresponde a las campañas de calibración. DMD no acepta `koopman_hp` (no tiene `modos.parquet`).

## Goals / Non-Goals

**Goals:**
- V2+V4+V1 disponible como predicción (valid y test) de las 4 campañas del Grupo 1, sin reentrenar.
- Calibración visible: por modelo, original, alternativa, G1 V0, G1 V2+V4+V1, G2 control y G2 calibrado.
- Koopman HP visible en Espectro y Estabilidad; ρ(k) y brecha train/test en Linealidad.

**Non-Goals:**
- Job, S3, AWS, campañas, reentrenar, V0–V7, dependencias nuevas.
- Cambiar la selección o el ajuste de ningún modelo.
- SHAP, Energía y Familias para Koopman (no hay pesos por serie ni Φ).

## Decisions

### Decisiones de `decisions.md` que este change usa

- **D13:** dashboard exploratorio: tramo base + `## Iteraciones` que llena el operador.
- **D24:** nunca se borra; se descarta. El dashboard ignora campañas y runs descartados.
- **D25:** el promedio de `rmse_picos`/`sesgo_picos` cuenta series con valor (`x (k/6)`).
- **D26:** selector de Modelos por `metricas.parquet` + `resumen.json`, sin descartes ni `FALLIDA`; horas comunes al vuelo con `compare`.
- **D33–D35:** sección DMD, bandas por ángulo (Im ≥ 0) y selector de campaña/banda/modo; el precálculo vive en `data/precalc/`.
- **D45:** `make test` sintético; lo que lee `data/training/` o `data/validated/` va con marca `real`; `make test-real` al cerrar un change de dashboard.
- **D51:** patrón `<campaña>@<sufijo>` como campaña propia; las alternas no traen `metricas.parquet` y sus métricas se calculan al vuelo.
- **D53:** cada sección reparte las campañas entre incluidas y excluidas con motivo visible.
- **D55–D64:** `hp_modos.parquet` (ventana, semilla, combo, corte, momento, modo, r, theta, cond_P), `hp_linealidad.parquet` (ventana, tramo, semilla, combo, corte, zona, variante, k, num_lin, den_lin, quieto, n) y `hp_corte.parquet` (rmse_train, rmse_eval por ventana, tramo, semilla, combo, corte).
- **D65:** calibración `a + b·ŷ` ponderada; Grupo 1 con `a`, `b` sobre bloques o todo el train; Grupo 2 con V2+V4+V1 por época (`a ≤ 0`, `b ≥ 1`, `c ≥ 0`, GEC); regla de lectura = `rmse_pond` y F1 contra la referencia, con intervalo por bloques de semanas (si incluye 0, se dice).

**Ajusta D53:** `hp_modos`, `hp_linealidad` y `hp_corte` se leen directo (son livianos y los escribe el job), sin precálculo. **Ajusta D33:** la sección DMD pasa a "Dinámica" y Espectro/Estabilidad suman Koopman HP.

### P1. V2+V4+V1 se guarda como variante `@v241`

- Archivo por run: `<campaña>/<slug>/predictions_v241.parquet`, columnas `ventana, tramo, timestamp, y_true, y_pred` (mismo contrato que `predictions.parquet`). `tramo ∈ {valid, test}`.
- Coeficientes: `<campaña>/zona/calibracion_v241.json` = `{modo: "v241", alpha, filas: [{ventana, semilla?, combo?, corte?, serie, a, b, c, n}], ajuste: {dmdc|ae_ensamble|koopman_semilla}}`. `semilla`, `combo` y `corte` solo en AE y Koopman.
- `src/sinca/train/compare.py`: `ALTERNAS` suma `v241: "predictions_v241.parquet"`. Como toda alterna, no trae `metricas.parquet`, no pasa por `check_metricas` y las métricas se calculan al vuelo.
- Motivo: reusa el patrón `@bc`, no duplica campañas ni inventa un `metricas.parquet` offline, y todas las páginas de Modelos lo aceptan sin cambios.
- Alternativa descartada: campaña nueva por modelo; obliga a fabricar `campaign.json`, `metricas.parquet` y `resumen.json` locales y duplica 6 runs por modelo.

### P2. `scripts/calibracion_variantes.py --guardar`

Reusa `_ajustar_unidad`, `_aplicar_variante` y la lectura de campañas. Para cada campaña de `CAMPANAS` (`cal-dmdc`, `cal-ae-b0`, `cal-khp-lc`, `cal-khp-rid-c`):

- **DMDc:** `operadores.npz` y `params.elegida`; se predice `train` y se ajusta por ventana sobre todo el train; se aplica a `valid` y `test` de esa ventana.
- **AE:** bloques del promedio de semillas (`bloques_predicciones.parquet`, `groupby(timestamp, serie).mean()`) y `predictions_bc.parquet` (ensamble) como entrada. Se anota: el ajuste es a nivel de ensamble, no por semilla.
- **Koopman:** por `(ventana, semilla, combo, corte)` de `zona/calibracion.json` y sus bloques; se aplica por semilla sobre `hp_predicciones.parquet` `sin_calibrar`, y se promedian las 3 semillas (promedio de valores finitos).
- Ventanas: las presentes en las predicciones de la campaña (13 en Koopman: 12 valid + test; 36–37 en DMDc/AE). No se inventan ventanas.
- `--guardar` escribe solo archivos nuevos; aborta si falta la alternativa. Sin `--guardar` el script se comporta como hoy.

### P3. Alternativa sin calibrar de Koopman

Si falta `<slug>/predictions_bc.parquet`, el mismo script lo escribe desde `hp_predicciones.parquet` (variante `sin_calibrar`, semilla `-1`, combo y corte elegidos). En `cal-dmdc` y `cal-ae-b0` ya existe y no se toca.

### P4. Etiquetas

`calc/campaigns.py`:

- Descriptivo base: lo de hoy más `calibrada V0` si `params.calibracion.modo = "final"` y `calibrada por época` si `"epoca"`; `· control` si `params.calibracion.control`.
- `@v241` agrega `V2+V4+V1`; `@bc` de una campaña calibrada agrega `sin calibrar`; `@bc` de las demás sigue `corrección σ²/2`.
- `@ridge` y `@pre` siguen su etiqueta actual.
- `es_alterna`, `nombre_corto`, `base_campana` y `split_alterna` se generalizan a los sufijos de `ALTERNAS` (hoy solo `@bc`).

### P5. Modelos: cobertura, filtro y nota

- Se quita la exclusión de `koopman_hp` con `fase = busqueda`: entran `cal-khp-lc`, `cal-khp-rid-c`, `khp-mlp-lc` y `khp-rid-c`.
- Se ocultan de Modelos los `*-ctl` y el `@bc` de `cal-*`/`calep-*` (alternativas sin bloques), con motivo en "Fuera de esta sección". `@bc`/`@ridge`/`@pre` de las demás campañas quedan como hoy.
- Nota fija en las páginas de Modelos cuando la selección incluye una campaña `koopman_hp` de búsqueda: "Koopman de búsqueda: valid de 12 ventanas, usado para elegir la configuración; comparar sobre todo en test".
- Filtro de sidebar `Calibrados`: `Sí` (defecto, todos), `No` (sin calibradas), `Solo` (solo calibradas). Calibrada = base con `params.calibracion` o `@v241`; se recuerda entre páginas como grupo/campañas. Aplica a las campañas visibles de la sección.
- `campaigns.listar` agrega `<campaña>@v241` cuando todos sus runs traen `predictions_v241.parquet`; `models.cache_key` incluye el archivo de la alterna que corresponde al sufijo.

### P6. Sección Calibración

Roles por modelo, resueltos por `campaign.json.nombre` (la carpeta lleva fecha) y tomando la carpeta más nueva si hay varias:

| modelo | original | alternativa | G1 V0 | G1 V2+V4+V1 | G2 control | G2 calibrado |
|---|---|---|---|---|---|---|
| DMDc | `dmda-meteo-cal-sin-pesos` | `cal-dmdc@bc` | `cal-dmdc` | `cal-dmdc@v241` | — | — |
| AE β0 | `aedmdg-mlp-b0` | `cal-ae-b0@bc` | `cal-ae-b0` | `cal-ae-b0@v241` | `calep-ae-b0-ctl` | `calep-ae-b0` |
| khp-lc | `khp-mlp-lc` | `cal-khp-lc@bc` | `cal-khp-lc` | `cal-khp-lc@v241` | `calep-khp-lc-ctl` | `calep-khp-lc` |
| khp-rid-c | `khp-rid-c` | `cal-khp-rid-c@bc` | `cal-khp-rid-c` | `cal-khp-rid-c@v241` | `calep-khp-rid-c-ctl` | `calep-khp-rid-c` |

- **Barra lateral:** multiselect de modelos (defecto, los 4 con sus roles disponibles) y, en Coeficientes y Series, ventana, serie y semilla; claves propias para no mezclarse con Modelos ni Dinámica. La selección de modelos se recuerda entre las 4 páginas.
- **Resumen:** una tabla por modelo con los roles como filas y `rmse_pond`, F1, fn, fp en valid y test. Horas comunes de los roles del modelo. Diferencia de `rmse_pond` y F1 contra la referencia (G1 → alternativa; G2 → control) con IC 95 % por bloques de semanas (`calibracion_analisis.bootstrap_diferencia`, `n_boot = 1000`, semilla 0) y veredicto de la regla D65 (i)/(ii). Las filas original y alternativa informan. La fila de AE lleva la nota `AE · V2+V4+V1 ajustado sobre el promedio de semillas (no por semilla)`; Modelos la muestra cuando la selección incluye `cal-ae-b0@v241`.
- Para el IC no se carga `validated/`: `estadisticas_semanas` se alimenta con una `Ventana` liviana por ventana armada desde las predicciones (`tramos` sobre el vector completo, `index` = `timestamp`, `target` = `y_true`, `umbrales` de `config`). Las semanas son locales, como en el script.
- **Coeficientes:** `a`, `b` y `c` desde `calibracion.json` (V0 y G2) y `calibracion_v241.json`. Selectores de modelo, calibración (V0 / V2+V4+V1), ventana, serie y semilla (solo si hay más de una; Koopman agrega combo/corte solo si hay más de uno). G1: `a`, `b`, `c` por ventana. G2: por época. Líneas de referencia `b = 1` y `b = 2`.
- **Bloques:** de `calibracion.json.bloques`: `pares_perdidos_pct` por ventana y `dias_episodio` por serie. DMDc sin `bloques` muestra "no aplica: calibra con todo el train".
- **Series:** `y_true` contra `@bc` (sin calibrar) y la campaña base (calibrado), en una ventana valid o el test; una serie por vez; umbral del contaminante y franjas GEC (`gec.zone_mask` sobre los timestamps de la ventana).

### P7. Dinámica (antes DMD)

- El título de la sección y el subheader de la barra pasan a `Dinámica`. Los `TITLE` de las páginas no cambian.
- Espectro y Estabilidad aceptan campañas con `zona/modos.parquet` (DMD, como hoy) o `zona/hp_modos.parquet` (`koopman_hp`).
- Koopman HP se lee directo con `models.load_hp_modos` y se convierte: `λ = r·e^{iθ}`, `modulo = r`, `periodo_h = 2π/|θ|` (`inf` con θ = 0), `vida_media_h = ln(0,5)/ln(r)` (`inf` con r ≥ 1), banda de D34 sobre `(λ_re, λ_im)` y solo `θ ≥ 0`. `modo` es el orden por `r` descendente dentro de la banda y la ventana.
- El sidebar de Dinámica agrega `Corte` y `Momento` solo si hay más de un valor (hoy: `0`/`inicio` y el corte elegido); `Familia` no existe en `hp_modos`. Las claves de sesión son distintas para no mezclarse con DMD.
- Espectro: plano complejo con la misma regla de bandas; sin gris de bootstrap (Koopman HP no tiene réplicas); si el modo no trae `peso_*`, avisa "Koopman HP no guarda peso por serie".
- Estabilidad: `|λ|`, período y vida media por ventana; sin barras de bootstrap ni bloque de Φ; avisa que la forma por serie no aplica.
- Resumen, Energía y Familias siguen pidiendo `modos.parquet`; una campaña `koopman_hp` queda fuera con motivo "sin modos DMD: koopman_hp" (Energía y Familias agregan "Koopman HP no trae peso por serie ni Φ").
- Linealidad pide `hp_linealidad.parquet`; el resto queda fuera con motivo.

### P8. Linealidad

- ρ(k) = √(Σ `num_lin` / Σ `quieto`) sobre las filas de los filtros elegidos (campaña, tramo valid/test, zona GEC/fuera, variante, semilla, corte), sumando ventanas. `den_lin` se muestra como referencia contra 0 y no decide.
- Variantes: las presentes en el archivo (`aprendida`, `ridge`). `pre` no se guarda; la página lo dice.
- Brecha train/test desde `hp_corte`: `gap = rmse_eval / rmse_train` por ventana, tramo y corte (con semilla/combo si hay más de uno), y la tabla `rmse_train` vs `rmse_eval`. Solo campañas con el archivo (`ridge_epoca`: `khp-rid-*`, `cal-khp-rid-c*`); las demás muestran "sin `hp_corte`".

### P9. Registro y UI

- `registry.sections()` suma `Calibración` (4 páginas) y `Linealidad` en `Dinámica`; las páginas nuevas llevan `RANGO = "completo"`.
- Los nombres de opción siguen `<nombre corto> — <descriptivo>`; los choques caen al nombre corto (D53).

## Risks / Trade-offs

- **Archivos derivados dentro de `data/training/`**: una reimportación de la campaña puede pisar la carpeta; el script es idempotente y se vuelve a correr → mitigación: el script reescribe `predictions_v241.parquet` y `calibracion_v241.json` sin tocar lo demás.
- **V241 en campañas de búsqueda**: Koopman calibrado trae 12 ventanas valid + test; el Resumen de Calibración compara sobre las comunes y la nota de búsqueda lo advierte.
- **IC de test**: el test es una sola ventana; el IC por semanas se muestra como apoyo y la regla D65 se lee en valid (como en D65).
- **Etiquetas largas**: al sumar `calibrada V0`, `V2+V4+V1` y `por época`, dos campañas podrían chocar; cae al nombre corto, sin error.
- **Costo de la página**: el IC recorre las predicciones de 6 roles (hasta 37 ventanas); se cachea por `mtime` de las predicciones, `@v241` incluida.
- **`pre` ausente**: no se recalcula (fuera de alcance); se informa en Linealidad.
