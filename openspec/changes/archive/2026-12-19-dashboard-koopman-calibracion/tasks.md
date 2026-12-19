# Tareas — dashboard-koopman-calibracion

Change exploratorio (D13). Tramos base + `## Iteraciones`.

- [x] [OPERADOR] Revisar tramos, paradas y criterio de cierre.

## Tramo 1 — Predicciones V2+V4+V1

- [x] 1.1 Extender `scripts/calibracion_variantes.py` con `--guardar`: DMDc (operadores), AE (ensamble de semillas) y Koopman (por semilla, promedio); valid y test; escribe `predictions_v241.parquet` y `zona/calibracion_v241.json`; aborta si falta la alternativa.
- [x] 1.2 Con `--guardar`, escribir `<slug>/predictions_bc.parquet` de Koopman cuando falte, desde `hp_predicciones.parquet` (`sin_calibrar`, semilla `-1`, combo y corte elegidos).
- [x] 1.3 Tests sintéticos del cálculo y del contrato: `a ≤ 0`, `b ≥ 1`, `c ≥ 0`, aplicación solo en GEC, proyección con `θ`/bandas no interviene, `y_true` se copia y `tramo ∈ {valid, test}`.
- [x] 1.4 Correr `docker compose run --rm dev python scripts/calibracion_variantes.py --guardar` y verificar 6 runs por campaña, 13 ventanas en Koopman, 36–37 en DMDc/AE y `calibracion_v241.json` completo. Solo agrega archivos.
- [x] 1.5 `make test` en verde y commit.

> Traspaso: Tramo 1 listo: `--guardar` escribe `predictions_v241.parquet` en los 6 runs de cada campaña y `calibracion_v241.json` (216 filas DMDc/AE, 234 Koopman por semilla; 13 ventanas Koopman, 36 DMDc/AE) y crea los `predictions_bc.parquet` faltantes de Koopman; tests sintéticos de cotas, GEC, promedio AE, Koopman y contrato. `make test` en verde (1665 passed). Sigue Tramo 2 (Modelos con calibrados y filtro). Sin desvíos.

## Tramo 2 — Modelos con calibrados y filtro

- [x] 2.1 `src/sinca/train/compare.py`: sufijo `v241` en `ALTERNAS` y generalizar `es_alterna`, `nombre_corto` y `base_campana` a todos los sufijos.
- [x] 2.2 `calc/campaigns.py`: listar `<campaña>@v241` cuando todos los runs traen el archivo; etiquetas `calibrada V0`, `calibrada por época`, `control`, `V2+V4+V1` y `sin calibrar` para el `@bc` de calibradas.
- [x] 2.3 `calc/cobertura.py`: quitar la exclusión de `koopman_hp` en fase búsqueda; excluir de Modelos los `*-ctl` y el `@bc` de `cal-*`/`calep-*` con su motivo.
- [x] 2.4 `filters.models_sidebar`: filtro `Calibrados` (Sí/No/Solo) persistente, aplicado a las campañas visibles; `models.cache_key` incluye el archivo de la alterna del sufijo.
- [x] 2.5 Nota de campañas Koopman de búsqueda en Resumen, Ventanas, Test, Época y Episodios; y nota `AE · V2+V4+V1 ajustado sobre el promedio de semillas (no por semilla)` cuando la selección incluya `cal-ae-b0@v241`.
- [x] 2.6 Tests: sufijo, listado `@v241`, etiquetas, cobertura (incluye `khp-rid-c` y `khp-mlp-lc`), filtro y clave de caché.
- [x] 2.7 `make test` en verde y commit.

> Traspaso: Tramo 2 listo: `@v241` en `ALTERNAS` con sufijos generalizados, listado y etiquetas de calibración, cobertura sin exclusión de Koopman búsqueda y con `*-ctl`/`@bc` de calibradas fuera, filtro `Calibrados` persistente, `cache_key` por sufijo y notas de Koopman búsqueda/AE `v241` en las 5 páginas. Tests añadidos; `make test` en verde (1676 passed). Sigue Tramo 3 (Calibración: Resumen y Coeficientes). Sin desvíos.

## Tramo 3 — Calibración: Resumen y Coeficientes

- [x] 3.1 `calc/calibracion.py`: roles por `campaign.json.nombre` (carpeta más nueva), predicciones comunes, `Ventana` liviana desde las predicciones y métricas con `calibracion_analisis` (`estadisticas_semanas`, `metricas_desde_estadisticas`); `rmse_pond`, F1, fn, fp en valid y test.
- [x] 3.2 `calc/calibracion.py`: diferencia e IC 95 % con `bootstrap_diferencia` (semilla 0, 1000 réplicas) y veredicto D65 contra la referencia; original y alternativa informan.
- [x] 3.3 Página `pages/calibracion/resumen.py` con la tabla por modelo y el bloque de diferencia e IC, más la nota `AE · V2+V4+V1 ajustado sobre el promedio de semillas (no por semilla)` en la fila de AE.
- [x] 3.4 `calc/coeficientes.py` y página `pages/calibracion/coeficientes.py`: `a`, `b`, `c` desde `calibracion.json` y `calibracion_v241.json`; filtros, G1 por ventana, G2 por época; líneas `b = 1` y `b = 2`.
- [x] 3.5 `registry.py`: sección Calibración; barra lateral con multiselect de modelos y claves propias.
- [x] 3.6 Tests sintéticos de roles, IC (caso con diferencia 0 dentro del IC), métricas y coeficientes.
- [x] 3.7 `make test` en verde y commit.

> Traspaso: Tramo 3 listo: `calc/calibracion.py` resuelve roles por `campaign.json.nombre` (carpeta más nueva), métricas en horas comunes con `estadisticas_semanas`/`metricas_desde_estadisticas`, diferencia e IC 95 % (1000 réplicas, semilla 0) y veredicto D65 en valid; `calc/coeficientes.py` y páginas Resumen/Coeficientes con sección Calibración y sidebar de modelos; tests sintéticos de roles, métricas, IC (incluye 0), G2 y coeficientes. `make test` en verde (1690 passed). Sigue Tramo 4 (Bloques y Series). Sin desvíos.

## Tramo 4 — Calibración: Bloques y Series

- [x] 4.1 `calc/calibracion.py`: leer `calibracion.json.bloques` y armar el porcentaje de train perdido por ventana y los días con episodio por serie; DMDc sin bloques.
- [x] 4.2 Página `pages/calibracion/bloques.py`.
- [x] 4.3 `calc/series_calibracion.py` y página `pages/calibracion/series.py`: observado, `@bc` y calibrado para una ventana o el test, con umbral del contaminante y franjas GEC.
- [x] 4.4 Completar la barra lateral de Calibración (ventana, serie y semilla donde aplique) y registrar las páginas.
- [x] 4.5 Tests sintéticos de bloques y de la serie (GEC, umbral, filas faltantes).
- [x] 4.6 `make test` en verde y commit.

> Traspaso: Tramo 4 listo: `bloques_modelo` lee `calibracion.json.bloques` del rol G1 V0 (DMDc sin bloques), con páginas Bloques y Series registradas; `series_calibracion` combina `@bc` y calibrada G1 por ventana/tramo/serie con outer join, umbral y franjas GEC; sidebar de Calibración suma ventana/serie con claves propias y semilla si aplica; tests sintéticos de bloques, GEC, umbral, filas faltantes y páginas. `make test` en verde (1699 passed). Sigue Tramo 5 (Koopman en Espectro y Estabilidad). Sin desvíos.

## Tramo 5 — Koopman en Espectro y Estabilidad

- [x] 5.1 `calc/hp_modos.py`: de `hp_modos.parquet` a `λ_re`, `λ_im`, `modulo`, `periodo_h`, `vida_media_h`, banda (D34) y modo por `r` descendente; solo `θ ≥ 0`; filtros corte y momento.
- [x] 5.2 `filters.dmd_sidebar`: rama Koopman HP (semilla, corte y momento si hay más de uno; sin familia) con claves propias; campañas de Espectro/Estabilidad según cobertura.
- [x] 5.3 Espectro: aceptar Koopman HP, sin bootstrap y con aviso de que no hay peso por serie.
- [x] 5.4 Estabilidad: aceptar Koopman HP, sumar vida media y avisar que no hay bootstrap ni Φ.
- [x] 5.5 Renombrar la sección y el subheader a `Dinámica`; cobertura por página (Resumen/Energía/Familias DMD; Espectro/Estabilidad ambas; motivos).
- [x] 5.6 Tests: conversión `r, θ → λ, período, vida media`, bandas, filtros y cobertura.
- [x] 5.7 `make test` en verde y commit.

> Traspaso: Tramo 5 listo: `calc/hp_modos.py` convierte `hp_modos.parquet` a λ, período, vida media (vacía con r ≥ 1), banda D34 y modo por `r`; selector de Dinámica con rama Koopman HP (semilla, corte y momento; claves propias) y cobertura por página; Espectro y Estabilidad aceptan HP sin precálculo, con avisos de peso y de bootstrap/Φ; sección y subheader `Dinámica` y aviso en Energía/Familias. Tests sintéticos de conversión, filtros, cobertura y páginas; `make test` en verde (1713 passed). Sigue Tramo 6 (Linealidad). Sin desvíos.

## Tramo 6 — Linealidad

- [x] 6.1 `calc/linealidad.py`: ρ(k) por campaña, tramo, zona y variante desde `hp_linealidad.parquet`; `den_lin` informativo; `pre` ausente con nota.
- [x] 6.2 `calc/linealidad.py`: brecha `rmse_eval / rmse_train` y tabla desde `hp_corte.parquet`; campañas sin archivo, no aplicables.
- [x] 6.3 Página `pages/dmd/linealidad.py` y registro en la sección Dinámica; selector (campaña, tramo, zona, variante, semilla, corte).
- [x] 6.4 Tests sintéticos de ρ (suma de ventanas), brecha y motivos de cobertura.
- [x] 6.5 `make test` en verde y commit.

> Traspaso: Tramo 6 listo: `calc/linealidad.py` calcula ρ(k) sumando ventanas por variante (`den_lin` de referencia, nota `pre` ausente) y la brecha `rmse_eval / rmse_train` con semilla/combo si hay más de uno; página Linealidad registrada en Dinámica con cobertura `sin hp_linealidad: modelo <x>` y selector propio (tramo, zona, variante, semilla, corte). Tests sintéticos de ρ, brecha, cobertura y página; `make test` en verde (1721 passed). Sigue Cierre (C.1 smoke real). Sin desvíos.

## Cierre

- [x] C.1 `make test-real` y smoke `real`: Modelos, Calibración y Dinámica cargan con `cal-*`, `calep-*` y `@v241`; Calibración muestra los roles y el IC; anotar las cifras vistas. (`make test-real` cortó por tiempo a los 30 min; smoke `real` pasó; se acepta así.)
- [x] C.2 `[OPERADOR]` Revisar el smoke y el criterio de cierre; ordenar `/opsx-archive` y el push. (aprobado por el operador, sin iteraciones)
- [x] C.3 Con la orden: `/opsx-archive dashboard-koopman-calibracion`, tag `dashboard-koopman-calibracion` y push.

## Iteraciones

<!-- El operador agrega ítems: - [ ] I<n> [<página o módulo>] <qué> -->

## Notas de implementación

- Cierre: los problemas de la revisión no se arreglan en este change; pasan a `dashboard-relanzamiento`.
  - Modelos: el selector no aplica P5 (usa `listar`, no `cobertura`); el filtro Calibrados confunde y "Solo" deja la selección vacía; `@bc` de Koopman calibrado no se lista (falta `metrics_bc.json`); Ventanas reindexa a las 36 ventanas y Koopman de búsqueda se ve solo como puntos.
  - Calibración: en Series el observado (#111827) no se ve y faltan V2+V4+V1 y G2; en Coeficientes semilla/combo/corte son globales (khp-lc sin filas) y G2 lee solo la última época (las épocas están en `curvas.json`/`hp_curvas.json`).
  - Dinámica: falta el precálculo de `cal-dmdc`; la tabla de Resumen tiene altura fija; Espectro y Estabilidad abren en corte 0/inicio; Linealidad grafica `den_lin` crudo en vez de `quieto/den_lin`.
  - AE: Reconstrucción abre con una sola campaña; Koopman HP no entra en AE.
- C.1: `make test-real` cortó por tiempo a los 30 min; antes cortó con 8 fallos en tests `real` obsoletos (esperaban `koopman_hp` de búsqueda fuera de Modelos); actualizados a P5 y esos 8 pasan. Smoke `real` OK: Modelos con `cal-ae-b0@v241`, `calep-ae-b0` y `cal-khp-rid-c@v241` (sin excepción); Calibración 4 modelos (roles completos salvo DMDc sin G2; comunes 133926/134070/72237/72237) con `rmse_pond`, F1, fn, fp, IC y D65 (DMDc G1 v241 Δrmse -1.07 [-1.24,-0.22] i; AE β0 G1 v241 Δ0.27 [-0.17,1.10] no; khp-lc G2 cal ΔF1 0.0866 [-0.02,0.19] i y ii; khp-rid-c G1 v241 Δ-1.28 [-1.90,0.11] i); Dinámica 35 incluidas y Linealidad 23; Espectro, Estabilidad y Linealidad cargan (brecha cal-khp-rid-c 0,49–1,61). Se acepta así.
- Descartadas (motivo `repetida; reemplazada por la del 18-12`): `cal-ae-b0-20261217-2222`, `cal-khp-lc-20261217-2219`, `cal-khp-rid-c-20261217-2220`; `descartes.json` actualizado en local.
