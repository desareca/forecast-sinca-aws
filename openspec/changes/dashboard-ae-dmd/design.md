## Context

Hay 26 campañas visibles en Modelos (persistencia, LightGBM A y B, 11 DMD/DMDc, 12 AE+DMDc; 3 con log1p y su variante `@bc`). Hoy:

- `calc/campaigns.py` solo describe los 4 primeros grupos de fecha (`DESCRIPCIONES`); los grupos 2026-12-05, 12-06 y 12-07 muestran la fecha sola. El 12-07 mezcla `ae-dmd-gec` y `log-target`.
- `listar_dmd` oculta `dmda-meteo-log` de todas las páginas DMD (D51), aunque tiene `modos.parquet` y `operadores.npz`. `<campaña>@bc` no está en ningún selector.
- Abrir las páginas DMD calcula: SHAP (≈30 s frío), meteo reimputada (SHAP y empuje), empuje, condición (`eig(K)` por ventana), familias y formas Φ (lee los 550–700 MB de `operadores.npz` de las ampliadas), estabilidad, energía y las cifras del Resumen.
- El job guarda para AE en `zona/`: `reconstruccion.parquet` (solo test, sin timestamp), `entrenamiento.json`, `configs.json` y, en `ae-dmd-gec`, `curvas.json`. No hay sección AE.

Decisión D53 (en `decisions.md`). Ajusta D33 (selector), D36 y D43 (SHAP y meteo al vuelo pasan a precálculo) y D51 (`listar_dmd` ya no excluye las log de las páginas; solo del SHAP).

## Goals / Non-Goals

**Goals:** que cada sección muestre todas sus campañas con descriptivo y motivo de exclusión; que las páginas DMD solo lean; que Modelos compare GEC / fuera, niveles y combinaciones por época; que AE tenga su sección.

**Non-Goals:** lo de "Fuera de alcance" de `proposal.md`. Sin dependencias nuevas, sin cambios a `train/` ni al job.

## Decisions

### 1. Descriptivo automático
`calc/campaigns.py: descriptivo(folder) -> str` desde `campaign.json` (`modelo`, `params`) y, si existe, `zona/params.json`. Partes, en este orden, separadas por ` · `:
- **Modelo:** `Persistencia`; `LightGBM A` / `B`; `DMD` (009); `DMDc` (`dmd_entradas`, con `ampliado` si `espacio = "ampliado"`); `AE MLP` / `AE Conv1D` + `β <valor>` (`ae_dmd`).
- **Entradas:** `sin entradas`, `meteo`, `calendario` o `meteo + calendario` (sin parte para persistencia y LightGBM).
- **Variante:** `con pesos` / `sin pesos` (DMD y DMDc), `búsqueda GEC`, `log1p`, y en `@bc` `corrección σ²/2`.

Ejemplos: `DMDc ampliado · meteo + calendario · sin pesos`; `AE MLP · β 0,5 · meteo · búsqueda GEC`; `DMDc ampliado · meteo · log1p · corrección σ²/2`. Falta de `campaign.json` o campo desconocido: la parte se omite, nunca falla.

Opción del selector: `<nombre sin -AAAAMMDD-HHMM> — <descriptivo>`; el valor sigue siendo el nombre completo (las claves de sesión no cambian). Grupo (la fecha): `<fecha> · <descriptivo corto de cada familia> (<n>)`, con la familia = modelo + variante gruesa, ordenadas por `n`. Se retira `DESCRIPCIONES`.

### 2. Cobertura por sección, con motivo
`calc/cobertura.py` (puro): cada sección tiene una regla que devuelve `None` (le corresponde) o el motivo en una línea. `cobertura(seccion, folders) -> (incluidas, excluidas)`; la partición es completa: toda campaña no descartada (D24) y no `FALLIDA` cae en una de las dos.

| Sección | Regla | Motivos de exclusión |
|---|---|---|
| Modelos | `listar` + `<c>@bc` (decisión 3) | ninguno |
| DMD (5 páginas) | `zona/modos.parquet` | `sin modos DMD: modelo <x>` (persistencia, LightGBM, AE) |
| Diagnóstico → DMD | `zona/operadores.npz` y sin log1p | `log1p: Σ SHAP + media ≠ y_pred (expm1)`; `sin operadores` |
| AE | `modelo = ae_dmd` y `zona/reconstruccion.parquet` | `no es AE` |

`dmda-meteo-log` entra a las 5 páginas DMD con un `st.warning`: los modos y operadores están en espacio log1p, no se comparan con los de su homóloga. Su empuje: sin calendario, aviso (ya existe). Cada barra lateral muestra las excluidas en un `st.expander("Fuera de esta sección (n)")` con el motivo. Reemplaza la regla de `listar_dmd` de D51.

### 3. `@bc` como campañas
- `listar` suma `<c>@bc` para toda campaña con `predictions_bc.parquet` y `metrics_bc.json` en **todos** sus runs; el estado es el de la campaña base. Se muestra con el descriptivo de la base más `corrección σ²/2`.
- Nombre en tablas y selectores: `<campaña>@bc` (el que ya aceptan `compare` y `gec`).
- `models._todas` no puede leer `metricas.parquet` de una `@bc` (no existe): para ellas calcula `compare.campaign_rows(nombre, TODAS, predicciones, contaminantes)` con las predicciones alternas. `compare.build` ya entiende `@bc` en horas comunes. `cache_key` suma el `mtime` de `predictions_bc.parquet`.
- Preselección por defecto sin cambios (baseline).

### 4. GEC / fuera de GEC al vuelo
`models.load_gec(campanas)` envuelve `gec.build` sobre las horas comunes de la selección (con una sola campaña, todas sus horas), con caché. La página lo muestra por campaña, zona y tramo (valid con las 36 ventanas juntas, test y ref) con `rmse_pond`, `rmse`, `sesgo`, `rmse_picos`, `sesgo_picos`, `tp/fp/fn/tn`, `dias` y `f1`. `scripts/split_gec.py` y `data/comparacion/` no cambian.

### 5. Sesgo por nivel de concentración
`calc/nivel.py`. Para cada serie, `nivel = 100 × y_true / umbral` con el umbral de `metrics.icap_threshold` (MP2.5 50, MP10 150), en 5 intervalos `[0, 25)`, `[25, 50)`, `[50, 100)`, `[100, 150)`, `[150, ∞)`. Por serie, campaña, tramo (valid, test, ref) y nivel: `n` horas, `sesgo` = media(ŷ − y) en µg/m³ y `sesgo_pct` = Σ(ŷ − y) / Σy × 100. El valor mostrado es la media de las series con valor, `x (k/6)` como D25. Vista por defecto en µg/m³; el % es la alternativa (un radio). Horas comunes de la selección (como el resto de Modelos).

**Advertencia fija en la página:** el nivel se asigna con el valor real, no con el predicho; en los niveles altos el sesgo sale negativo aun si el modelo no tuviera sesgo (regresión a la media), así que sirve para comparar modelos entre sí, no como medida absoluta.

### 6. Combinación por época
`calc/combinacion.py`. El usuario elige la campaña **A** (en GEC) y la **B** (fuera de GEC), cualquier par del selector (incluye `@bc`; A = B permitido, da la campaña sola). Regla fija: `gec.zone_mask(timestamp)` de la fila `t` (1 abr–15 sep, hora local; `GEC_START`/`GEC_END`). Se arma la predicción combinada sobre las **horas comunes de A y B** (`compare.common_keys`, `check_target`): cada fila toma `y_pred` de A si es GEC y de B si no. Se calculan, con `compare.campaign_rows` y `gec.campaign_rows`, las métricas de la combinación, de A sola y de B sola **sobre esas mismas horas**, en valid, test y ref. Nada se guarda. La página avisa que elegir el par mirando el test lo contamina (la regla de lectura de D50/D52: se concluye con test, y la regla por época se fija antes).

### 7. Test por mes
`calc/test_series.py` suma `mensual(por_campana, serie, metrica)`:
- `serie` = una de las 6 o `zona` (media de las series con valor, `x (k/6)`).
- Métricas: `rmse_pond`, `rmse`, `sesgo` y `f1` del `ICAP_zona` (clasificación por día con `aggregate.zone_frame` / `episode_counts`, como `gec._episode_rows`).
- Para el F1, junto a cada mes se muestra `dias_episodio` = tp + fn (días del mes con `ICAP_zona` real > 100) y los días totales. Sin días de episodio el F1 queda vacío.
- Cada mes lleva la marca `GEC`, `parcial` o `fuera` según cuántos de sus días caen en 1 abr–15 sep (septiembre queda `parcial`).
- Tabla campañas × mes y barras agrupadas. La vista de una serie con `rmse_pond` actual es un caso.

### 8. Precálculo DMD (`precalculo-dmd`)
**Script:** `scripts/precalc_dmd.py [campaña …] [--forzar]` y `make precalc-dmd` (`docker compose run --rm dev python scripts/precalc_dmd.py`). Sin argumentos procesa las campañas de la sección DMD (decisión 2). Solo lectura de `data/training/` y `data/validated/`; escribe en `data/precalc/<campaña>/` (`data/` ya está en `.gitignore`; no va a S3).

**Reglas:**
- Cada artefacto se calcula por separado y **solo si falta**; `--forzar` lo recalcula. Un corte a mitad deja los artefactos terminados y la siguiente corrida retoma.
- Se escribe a un archivo temporal y se renombra, para no dejar archivos a medias que parezcan completos.
- Usa el mismo código que hoy usan las páginas (`dmd_shap.cargar`, `empuje.calcular`, `modes.*`, `familias.*`, `dmd_summary`): se mueve la llamada, no la fórmula. La meteo reimputada se calcula una vez por ventana dentro de la corrida y se comparte entre SHAP y empuje; con `zona/meteo_test.parquet` el SHAP lo lee (como hoy). La imputación no se guarda aparte.
- La guardia de calce (`media`/`desv` frente a `operadores.npz`) corre al calcular; si falla, el artefacto no se escribe y el script lo informa.

**Artefactos (nombres orientativos; el implementador los fija y los deja en `design`/traspaso):**
- `shap.npz` (aportes, medias, `predicho`, `target`, horas, grupos, salidas; si no es log).
- `empuje.parquet` (solo con calendario).
- `condicion.json`.
- `ventanas.parquet` (por ventana: `k`, λ, período, módulo, pesos por serie) y `pares.parquet` (emparejamientos): bastan para armar las familias con umbral y persistencia en pantalla.
- `formas.npz`: **Φ completa**, modos con Im ≥ 0 y columnas a norma 1, **complex64**, una clave por ventana. Solo la lee el detalle Forma de Familias.
- `estabilidad.parquet` y `energia.parquet`, para todas las combinaciones (banda, modo); `reparto.parquet` (por banda); `espectro.parquet` (modos con banda y período por ventana); `resumen.json` (las cifras de Resumen de la ventana `test` y el rango de |λ| en valid).
- `fuentes.json`: nombre → `mtime_ns` y tamaño de las fuentes leídas (`operadores.npz`, `modos.parquet`, `modos_temporada.parquet`, `configs.json`, `params.json`, `meteo_test.parquet` si existe, y los archivos de `validated/` que usó).

**Tope:** si el total de `data/precalc/` pasa de 2 GB, el implementador se detiene y consulta (caso 2). Estimación: Φ ≈ 0,15 GB por ampliada y ≈ 0,7 GB en total.

**Lectura (dashboard):** `calc/precalc.py` (puro) con `ruta`, `leer`, `cambiadas(campaña)`. `models.py` lee con `st.cache_data` (clave: `mtime` del archivo leído); nunca calcula.
- Falta un archivo: `PrecalcFaltante`; la página muestra un `st.error` con el comando exacto (`docker compose run --rm dev python scripts/precalc_dmd.py <campaña>`) y no calcula.
- Cambió una fuente (otro `mtime_ns` o tamaño que en `fuentes.json`): `st.warning` con las fuentes cambiadas y el comando con `--forzar`; sigue mostrando lo guardado.
- Familias separa lo liviano (`ventanas` y `pares`, siempre) de `formas.npz` (solo al abrir el detalle Forma).

### 9. Sección AE
Sección nueva `AE` en el menú (después de DMD), tres páginas, con selector Grupo + campaña (Reconstrucción permite varias; las otras dos, una). Solo lectura de `data/training/` y `validated/`.

- **Reconstrucción.** `reconstruccion.parquet` trae 7800 filas × 6 series (µg/m³) sin timestamp: el índice se arma con `pd.date_range(test_ini, periods=n, freq="h")` (`partition.window_ranges("test")`) y se verifica que cubra las horas del tramo `test` de `predictions.parquet`. El valor real de MP en `t` sale de `validated/` (`zona_frame.load`). Gráfico real contra reconstruido por serie (rango deslizable), `rmse` y sesgo mensual en µg/m³ por serie. **valid:** ninguna campaña guarda su reconstrucción (el job solo guarda el test); la página lo dice y no ofrece la vista. En las log, la reconstrucción ya viene en µg/m³ (`expm1`) y `rmse_rec` (en `configs.json`) está en z-log: se rotula y no se compara con la homóloga.
- **Entrenamiento.**
  - Campañas fijas (`ae-dmd`, log): `entrenamiento.json` (test, por semilla: `rec` y `pred` por época; `pred` puede traer nulos con β = 0).
  - `ae-dmd-gec`: además `curvas.json` — `busqueda` (por d, ventana y semilla: curva por época de `rec`, `pred`, `lr` y `rmse_pond` por ridge; `mejor_epoca`, `epocas` = época de parada, `baja_lr`), `reajuste` (mejor época, épocas y bajadas de lr de las 111 corridas) y `test` (`epocas` = E y `baja_lr_en`). La página muestra la curva de un (d, ventana, semilla) con la mejor época, las bajadas de lr y la parada marcadas; el histograma de las mejores épocas y de las épocas totales; y E y la bajada de lr del test.
- **Configs.** Tabla de `configs.json` de la campaña: config (d y ridge), `puntaje`, `f1`, `tp/fp/fn`, `dias`, `rmse_rec`, `lambda_max`, `mejor_epoca_mediana` (GEC), `en_tolerancia`, `elegida`; y `control_test` (la mejor por `rmse_pond` frente a la elegida).

## Risks / Trade-offs

- [Precálculo viejo tras reimportar una campaña o hacer `pull_data`] → `fuentes.json` avisa; recalcular es `--forzar`. Un `pull_data` reescribe `validated/` y puede avisar aunque el contenido sea igual; se acepta.
- [Disco de `data/precalc/`] → tope de 2 GB con parada; Φ en complex64.
- [Modos de la log en espacio log1p, no comparables] → `st.warning` fijo en cada página DMD.
- [`reconstruccion.parquet` sin timestamp] → índice reconstruido y verificado contra `predictions.parquet`; si no calza, error claro.
- [Combinación contaminada por elegir mirando el test] → aviso en la página; la regla (GEC por fecha) es fija.
- [Sesgo por nivel con nivel por valor real] → advertencia escrita en la página (decisión 5).
- [Mover cálculos a un script sin cambiar la fórmula] → test de equivalencia: lo leído del precálculo iguala al cálculo directo (sintético, y real al cierre).

## Open Questions

Ninguna. O9 y O10 siguen abiertas y fuera de este change.
