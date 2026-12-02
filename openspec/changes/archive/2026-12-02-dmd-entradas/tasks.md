**RETOMADO (2026-12-01, D42).** `explora-meteo` cerró (tag `explora-meteo`) y el operador decidió: meteo = 5 series fijas e imputación solo con la vecina (misma hora, causal: también en huecos abiertos, tope 720 h desde el inicio del hueco; `fit` = `train` de cada ventana), dimensión del estado `6h + 120`. Los Tramos 1-3 quedan como historia (sus `[x]` valen para el código de entonces); lo que D42 cambia de ellos se rehace en los **Tramos 3b y 3c**, antes del Tramo 4. Los Tramos 4 y 5 siguen como estaban, salvo la referencia a `max_runtime_s` (ahora de 3c.2) y las verificaciones de 5.4 y 5.5.

Tag al cerrar: `011-dmd-entradas`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test`. Detalle en `design.md` (numeración de las decisiones) y D38–D39 en `decisions.md`. El `dmd` de 009 y LightGBM no cambian de resultado: cualquier cambio a código compartido lleva test de regresión.

## Tramo 1 — Entradas y medición de filas

- [x] 1.1 `features/build.py` (design 1 y 3): factorizar `calendar_features(index, holiday_dates)` desde `_station_base` (mismas columnas y valores; `build_features` no cambia). Definir `CALENDARIO_COLS` (`fourier_daily_sin/cos`, `dow_sin/cos`, `is_holiday`, `gec_window`). Tests: regresión de igualdad con la salida anterior de `build_features` sobre un frame sintético, y valores conocidos de las 6 columnas (hora 6 UTC, un feriado y un día GEC).
- [x] 1.2 Crear `train/entradas.py` (design 2): `series_meteo(frames)` con la regla B de D19 **reutilizando `lgbm.excluded_features`** (no escribir otra función de cobertura): recibe los frames por serie de `data.series_frame`, usa el tramo de ajuste del test y las features `met_<variable>_lag24`, y deja la (estación, variable) que ninguna de las dos series de la estación excluye (orden por estación de `SERIES` y luego por variable). `zona_frame.from_validated` pasa los frames que ya arma. Tests sintéticos (cobertura 0,4 se excluye, 0,6 se queda, columna ausente se excluye) y uno con `data/validated/` que fija las 9 series del spec y que las dos series de cada estación coinciden (se salta si no existe). Si con `data/` no salen las 9, parar (caso 2) y consultar.
- [x] 1.3 `zona_frame.py` (design 1, 2 y 3): `ZonaFrame` suma `meteo` y `meteo_observado` (grilla de las 9 series, interpolación ≤ 4 h con `interpolate_gaps`) y `calendario` (la grilla más 23 h, con `calendar_features`). `Ventana` suma la meteo en z-score (media y desviación de los observados del `train`, desviación 0 → 1) y `c` en z-score (horas del `train`). Opcionales: sin entradas, el frame y la ventana son idénticos a los de 009. Tests: hueco de 3 h interpolado y de 5 h no; cambiar `valid` no cambia media ni desviación (meteo y `c`); `c_{t+23}` existe en la última hora con target; regresión de `ventana_data` sin entradas.
- [x] 1.4 Medición sobre `data/` (design 10): para `h` = 48, 72 y 96, con y sin meteo, % de pares con ambos estados finitos en 2024-01 → 2025-12-31 00:00, en todo el historial y en test, y % de horas con predicción posible bajo la regla estricta de MP. Anotar la tabla en el traspaso. **Guardia:** si con `h = 96` y meteo el % de pares de 2024-2025 es menor que 60, parar (caso 2) y consultar.
- [x] 1.5 Correr `make test`.

> Traspaso: Tramo 1 completo (calendario factorizado, regla B con 9 series, meteo y control opcionales en frame/ventana). Medición sobre `data/` (2024-2025 | historial | test), % de pares y % de horas con predicción estricta:
> | h | meteo | 2024-2025 | historial | test |
> | 48 | no | 85,0 / 84,1 | 89,1 / 88,0 | 92,9 / 91,5 |
> | 48 | sí | 75,4 / 74,7 | 76,1 / 75,4 | 41,6 / 41,3 |
> | 72 | no | 80,5 / 79,7 | 85,9 / 85,0 | 90,8 / 89,3 |
> | 72 | sí | 71,8 / 71,1 | 73,4 / 72,7 | 40,3 / 40,1 |
> | 96 | no | 76,0 / 75,3 | 82,8 / 81,9 | 88,6 / 87,2 |
> | 96 | sí | 68,0 / 67,4 | 70,7 / 70,1 | 39,2 / 38,9 |
> Guardia pasa (68,0 ≥ 60). Ojo: con meteo el test baja a ~40 % de filas. `make test`: 538 passed. Sigue: Tramo 2 — DMDc.

## Tramo 2 — DMDc: ajuste y rollout

- [x] 2.1 Crear `train/dmdc.py` (design 1, 2 y 4): estado aumentado `[MP 6×h ; meteo 9×24]` por posición (el bloque de MP primero, instante `t` primero), pares `(x_t, c_t, x_{t+1})` del `train` con ambos estados finitos y `t+1` dentro del `train`, y `w` solo con las 6 series de MP (D29). Tests: dimensión `6h + 216`; el bloque de MP es el de `dmd.delay_states`; ningún par usa filas de `valid`; el par con MP2.5 de 80 µg/m³ pesa 31 aunque la meteo tome valores altos.
- [x] 2.2 `dmdc.py` (design 4): una SVD de `X1` por (ventana, `h`) y, por `r` y ε, el ridge conjunto `[Ã B̃]` con `λ = ε·σ₁²` (resolver con la matriz normal de `[X̃1 | C]`; `r` con tope en la dimensión del estado). Tests: sistema sintético con `A` y `B` conocidas (`r` igual al rango, ε casi nulo) recupera su dinámica; sin calendario `Ã` es igual a `dmd.operator` con el mismo ε (`ridge-1e-4`); con `w = 1` el ajuste ponderado es igual al sin pesos.
- [x] 2.3 `dmdc.py` (design 5): `P` y las 24 matrices `Q_j` por configuración y ventana, y `predict` con la regla estricta de D28 (fila `t` observada en las 6 series de MP; meteo interpolada permitida; hueco > 4 h sin predicción). Tests: equivale a iterar `x̃_{k+1} = Ã x̃_k + B̃ c_k` 24 pasos y promediar; con `B̃ = 0` da la predicción de `dmd.predict`; un hueco de meteo de 5 h deja la fila sin predicción; la fila `t` interpolada de MP no predice.
- [x] 2.4 Correr `make test`.

> Traspaso: Tramo 2 completo (`dmdc.py`: estados aumentados, pares con `c`, ridge conjunto `[Ã B̃]`, `P` y 24 `Q_j`, rollout con la regla estricta de MP). `make test`: 549 passed. Sin desvíos ni `[OPERADOR]`. Sigue: Tramo 3 — búsqueda, modelo y salidas.

## Tramo 3 — Búsqueda, modelo y salidas

- [x] 3.1 `dmdc.py` (design 6): las 27 configuraciones en orden fijo (`h`, `r`, ridge `ridge-1e-2`/`ridge-1e-3`/`ridge-1e-4`) sobre las 36 `valid`, `rmse_pond` por serie con `metrics`, puntaje en las filas comunes de las 27 por ventana, una sola elegida (empate: la primera). Repaso de las 36 ventanas y modelo del test con 2024-2025 sin pares posteriores al corte. Tests con datos sintéticos: la elegida tiene el menor puntaje de las 27 y es única; el modelo del test no usa pares posteriores al corte.
- [x] 3.2 `config.py` (design 8): registrar `dmd_entradas` en `ZONE_MODELS` y validar `params` (`entradas` lista ⊂ {`meteo`, `calendario`} sin repetidos, `[]` por defecto; `pesos`, `seed`, `n_boot`, `boot_seed` como en `dmd`). El error nombra `params.entradas`. Tests: los dos escenarios del spec, el run `zona` ⇔ multiserie y `series_runs` para `dmd_entradas`; `dmd` sigue igual.
- [x] 3.3 `dmdc.model` y `zona.py` (design 7): predicciones por serie, modos de `Ã` con `familia = dmd` (`modos.mode_rows` con `V_r @ W`), energía por temporada, y `operadores.npz` con `_K`, `_U`, `_media`, `_desv` y, con calendario, `_B`, `_cmedia` y `_cdesv`. `zona/params.json` suma `entradas`, `dim_estado`, `meteo` y `control` (el `diagnostic` trae un dict `extra` que `zona.py` copia). Test de integración sintético (espacio reducido, 6 series, meteo y calendario): las 6 carpetas y `zona/` con sus 5 archivos, `configs.json` con las entradas del espacio y una elegida, `dim_estado` correcto, `_B` presente solo con calendario.
- [x] 3.4 `dmdc.py`: bootstrap con control (design 7): bloques de 168 h sobre los pares (con su `c`), solo con la elegida y en `2023-01`, `2025-01` y `test`, semilla en `zona/params.json`. Tests: réplicas 1…B solo en esos 3 ajustes; misma semilla, mismos autovalores.
- [x] 3.5 Smoke reducido de `dmd_entradas` con `entradas = ["meteo", "calendario"]` sobre `data/` (contenedor dev, salida en `data/training/smoke-entradas*`; borrar el `smoke-entradas-nb0` incompleto). **El job completo (27 configuraciones × 36 ventanas) no corre en local.** Dos partes, sin código nuevo en `src/` (un comando o script desechable que acota `CONFIGS` y las ventanas, no se commitea):
  - **(a) Validar salidas:** 2 ventanas (la primera `valid` y `test`), 1 configuración (`h` 96, `r` 256, `ridge-1e-3`) y `n_boot = 2`. Verificar las 6 carpetas y `zona/` con sus 5 archivos, `configs.json` con la elegida, `dim_estado` y `_B` en `operadores.npz`, y réplicas 1…2 solo en los ajustes que existan en el smoke (sin `2025-01`). Anotar el tamaño de `operadores.npz` por ventana.
  - **(b) Tiempos:** medir con `h` 96 y `r` 256 (el caso más caro del espacio): una SVD (por ventana), un ajuste del ridge conjunto, una predicción `valid` y un ajuste de bootstrap. Extrapolar al job completo por conteo: 145 SVD (108 de la búsqueda, 36 ventanas × 3 `h`, más 37 de `window_fits`, que vuelve a factorizar con la `h` elegida porque `select_config` no guarda las suyas; todas al costo de `h` 96), 27 × 36 ajustes y predicciones, 37 de repaso y 300 réplicas. `max_runtime_s` = ese estimado × 3, redondeado hacia arriba a múltiplo de 600 y **no menor que 3600** (el provisorio de D30). Anotar en el traspaso cada tiempo medido, el conteo y el resultado.
  - Es solo una cota: el tiempo real sale de 5.2. Si en 5.2 el job se acerca al tope, se consulta (no se relanza solo).
- [x] 3.6 Correr `make test`.

> Nota del arquitecto: el código y los tests de 3.1–3.4 ya están en commits (`21f0ed0`, `0736505`, `68476c4`), pero no se verificaron: 3.1–3.4 se marcan `[x]` solo tras `make test` en verde (3.6), y 3.5 tras sus partes (a) y (b).
>
> Traspaso: 3.1–3.5 hechos; `make test` verde (566 passed) verifica 3.1–3.4. Smoke `smoke-entradas` (2023-01 y test; 1 config `h=96 r=256 ridge-1e-3`; `n_boot=2`; `meteo`+`calendario`; 46 s): 6 carpetas con 3 archivos y `zona/` con 5, `configs.json` con 1 elegida, `dim_estado` 792, `_B` (256×6) y `cmedia/cdesv`, réplicas 1–2 solo en 2023-01 y test (sin 2025-01). `operadores.npz` 4,32 MB (2,16 MB por ventana; el job completo ~80 MB). Se borró `smoke-entradas-nb0`.
> Tiempos con `h=96 r=256`: SVD 3,65–4,37 s, ridge conjunto 0,07–0,09 s, predicción `valid` 0,05 s (test 0,25 s), réplica de bootstrap 3,24–3,79 s. Extrapolación: 145 SVD + 972 ajustes + 972 predicciones + 37 repasos + 300 réplicas ≈ 2140 s; ×3 ≈ 6350 → `max_runtime_s` **6600** (mínimo 3600).
> Sigue el Tramo 4. Tramo 3 cerrado: `make test` final 566 passed.
>
> Nota del arquitecto (2026-12-01): las cifras de 1.4 (9 series sin imputar) y de 3.5 (`dim_estado` 792, `max_runtime_s` 6600) quedan superadas por D42; se vuelven a medir en el Tramo 3c.

## Tramo 3b — Reajuste a 5 series e imputación causal (D42)

Detalle en `design.md` (1, 2, 7 y 8) y en los specs `dmd-entradas`, `entrenamiento` e `imputacion-meteo` del change. El `dmd` de 009, LightGBM y la página Meteo del dashboard no cambian de resultado. `imputar_meteo` suma un modo opcional (3b.2); con él apagado, todo lo de `explora-meteo` queda igual.

- [x] 3b.1 `entradas.py`, `zona_frame.py` y una línea de `dashboard/data.py` (design 1 y 2): constante `SERIES_METEO` con las 5 series de D42, en ese orden. `from_validated(..., series_meteo="fijas")`: `"fijas"` usa la constante y `"regla_b"` el `series_meteo(frames)` de hoy (9); `series_meteo(frames)` no cambia. `_load_meteo_zona_cached` pasa `"regla_b"` (es la única edición al dashboard; la página Meteo queda igual). `ZonaFrame` suma `meteo_ancho`: las 9 series `pres`, `temp`, `wspd` de las 3 estaciones en la grilla, sin interpolar; `meteo` y `meteo_observado` siguen siendo las series elegidas (≤ 4 h interpoladas, sin imputar; las usa la página Meteo, el modelo no: usa `meteo_ancho`, ver 3b.3). Tests: orden y contenido de las 5; `"regla_b"` da las 9 de antes (regresión del test de `load_meteo_zona`); `meteo_ancho` trae las 9 columnas; con `data/validated/` real, las 5 columnas existen (se salta si no existe).
- [x] 3b.2 `features/imputacion.py`, modo `causal` (design 2 y spec `imputacion-meteo`): parámetro `causal=False` en `imputar_meteo`. Encendido y con `vecina`: imputar cada hora faltante con vecina observada en esa hora, también en huecos abiertos o iniciales, sin largo mínimo, hasta 720 h desde la primera hora del hueco (`max_horas_vecina`); el inicio del hueco es la primera hora faltante de la serie observada (no cuenta lo imputado). Apagado, nada cambia. Tests: regresión (los tests actuales del módulo y el resultado con `causal` apagado no cambian); hueco de 2 h y hueco abierto al final de 10 h se imputan; hueco inicial de 20 h se imputa; hueco de 800 h imputa las primeras 720 y deja 80; truncar la serie en `t` da los mismos valores y marcas hasta `t` (mismo `fit`); `temp = 2·vecina + 1` recupera la recta; sin vecina en esas horas queda NaN; MP, `rain`, `glob` y observados intactos.
- [x] 3b.3 `zona_frame.ventana_data` (design 2): con meteo, imputar por ventana con `imputar_meteo(frame.meteo_ancho, fit=<train de la ventana>, metodos={"pres": "vecina", "temp": "vecina", "wspd": "vecina"}, causal=True)`, tomar las 5 columnas, rellenar lo que quede en NaN con el último valor disponible de la propia serie, observado o imputado por la vecina (`ffill(limit=4)` sobre la serie ya imputada: hasta 4 h consecutivas tras ese valor; sin `interpolate_gaps` en la meteo; MP no cambia) y z-score con la media y la desviación de los valores **observados** del `train` (`meteo_observado` original). Caché por nombre de ventana (una imputación por ventana). Sin entradas, la ventana es idéntica a la de 009. Tests (los de los specs): hueco de 10 h recupera la regresión con la vecina; hueco de 3 h con vecina se imputa con la vecina (ni interpolado ni ffill); hueco de 3 h sin vecina toma el último valor observado y el valor que cierra el hueco no influye; hueco de 5 h sin vecina: 4 h con ffill y la quinta NaN; hueco de 10 h con vecina solo en las 2 primeras horas: 2 imputadas, 4 con el valor imputado de la hora 2 y 4 NaN; hueco inicial sin vecina queda NaN; la meteo de la ventana cortada en `t` da lo mismo hasta `t`; cambiar `valid` no cambia el ajuste (offset, pendiente, `r`) ni la media y desviación; la caché no recalcula la ventana; regresión de `ventana_data` sin entradas.
- [x] 3b.4 `dmdc.py`, `zona.py` y tests (design 2 y 7): la dimensión del estado sale a `6h + 120` (si el código la deriva de la forma de la meteo, no cambia; si no, se corrige). `zona/params.json` trae `meteo` (las 5), `imputacion` (`{"metodo": "vecina", "causal": true, "fit": "train de cada ventana"}`) y `dim_estado`. Actualizar los tests que fijaban 9 series (`6h + 216`, 648, 792): dimensión `6h + 120`; el par con MP2.5 de 80 µg/m³ sigue pesando 31; un hueco de meteo de 5 h sin vecina deja la fila sin predicción; el test de integración sintético (6 series de MP, 5 de meteo y calendario) con `dim_estado` correcto e `imputacion` en `params.json`.
- [x] 3b.5 Correr `make test`.

> Traspaso: Tramo 3b completo (3b.1–3b.5). Meteo del DMDc = 5 series fijas (D42) con `meteo_ancho` de 9 series sin interpolar; `imputar_meteo(causal=True)` imputa con la vecina sin largo mínimo y hasta 720 h; `ventana_data` imputa una vez por ventana (fit = train, ffill ≤ 4 h) y el estado queda en `6h + 120`; `zona/params.json` trae `meteo` (5) e `imputacion`. `make test`: 654 passed. Sin `[OPERADOR]`. Nota: 3b.1 y 3b.3 quedan en un mismo commit (`28c870b`) porque tocan los mismos archivos. Sigue: Tramo 3c (medición con 5 series y smoke).

## Tramo 3c — Medición y smoke con 5 series (D42)

Sin código nuevo en `src/`: comandos o scripts desechables que no se commitean.

- [x] 3c.1 Medición sobre `data/` repetida (design 10): igual que 1.4 pero con las 5 series e imputación causal, usando como `fit` el `train` del test (la meteo de `ventana_data(frame, "test")`) para todo el historial. Para `h` = 48, 72 y 96, con y sin meteo: % de pares con ambos estados finitos en 2024-01 → 2025-12-31 00:00, en el historial y en test, y % de horas con predicción bajo la regla estricta. Anotar la tabla en el traspaso junto a la de 1.4. **Guardia:** si con `h = 96` y meteo el % de pares de 2024-2025 es menor que 60, parar (caso 2) y consultar. Anotar también cuántas horas se imputan por serie en 2024-2025 y en test.
- [x] 3c.2 Smoke y `max_runtime_s` repetidos (como 3.5, con 5 series e imputación causal): **(a)** 2 ventanas (2023-01 y `test`), 1 configuración (`h` 96, `r` 256, `ridge-1e-3`), `n_boot = 2`, `entradas = ["meteo", "calendario"]`, salida en `data/training/smoke-entradas5*` (borrar el `smoke-entradas*` anterior); verificar las 6 carpetas y `zona/` con sus 5 archivos, `dim_estado` 696, `meteo` con las 5, `imputacion` y `_B` en `operadores.npz`, y el tamaño por ventana. **(b)** Tiempos con `h` 96 y `r` 256: una SVD, un ajuste del ridge conjunto, una predicción `valid`, una réplica de bootstrap y **una imputación de ventana** (primera, sin caché). Extrapolar por conteo: 145 SVD, 972 ajustes y predicciones, 37 repasos, 300 réplicas y **37 imputaciones**. `max_runtime_s` = estimado × 3, hacia arriba a múltiplo de 600 y no menor que 3600. Anotar cada tiempo, el conteo y el resultado. Es una cota; el tiempo real sale de 5.2.
- [x] 3c.3 Correr `make test`.

> Traspaso: Tramo 3c completo (3c.1–3c.3). Medición con 5 series e imputación causal (`fit` = `train` del test), pares / horas con predicción estricta (%):
> | h | meteo | 2024-2025 | historial | test |
> | 48 | no | 85,0 / 84,1 | 89,1 / 88,0 | 92,9 / 91,5 |
> | 48 | sí | 84,9 / 83,9 | 89,0 / 88,0 | 92,9 / 91,5 |
> | 72 | no | 80,5 / 79,7 | 85,9 / 85,0 | 90,8 / 89,3 |
> | 72 | sí | 80,3 / 79,5 | 85,9 / 84,9 | 90,8 / 89,3 |
> | 96 | no | 76,0 / 75,2 | 82,8 / 81,9 | 88,6 / 87,2 |
> | 96 | sí | 75,9 / 75,1 | 82,8 / 81,8 | 88,6 / 87,2 |
> Guardia pasa (75,9 ≥ 60). La meteo ya no cuesta filas (el test pasa de 39,1 % con 9 series interpoladas a 88,6 %), porque la imputación llena los huecos. Horas imputadas por serie (vecina 2024-2025/test; ffill extra; NaN restante): Ñielol pres 204/41 (10/1; 9/0), Ñielol temp 167/38 (16/1; 8/0), Las Encinas temp 354/75 (16/1; 8/0), Las Encinas wspd 412/68 (14/1; 4/0), Padre Las Casas II wspd 495/299 (14/1; 4/0).
> Smoke `smoke-entradas5` (2023-01 y test; `h` 96 `r` 256 `ridge-1e-3`; `n_boot` 2; meteo+calendario; 66 s): 6 carpetas con 3 archivos y `zona/` con 5, `configs.json` con 1 elegida, `dim_estado` 696, `meteo` con las 5, `imputacion`, `_B` (256×6) y `cmedia/cdesv`, réplicas 1–2 solo en 2023-01 y test; `operadores.npz` 3,93 MB (≈1,97 MB por ventana); `smoke-entradas` anterior borrado.
> Tiempos con 3 repeticiones (`h` 96 `r` 256). SVD 1,5–4,5 s (una 1,1; otra 3,7); ridge 0,06–0,13 s (una 0,72); predicción valid 0,05–0,32 s (test 0,15–0,62); réplica de bootstrap 1,6–3,9 s (una 6,0 en el primer smoke); imputación de ventana 0,17–0,20 s. Con el máximo de cada fase: 145 SVD + 972 ajustes y predicciones + 37 repasos + 300 réplicas + 37 imputaciones ≈ 2900 s; ×3 ≈ 8700 → `max_runtime_s` **9000**. El host es ruidoso (mediciones de 1,1 a 6,0 s), por eso la cota usa el máximo; el tiempo real sale de 5.2. `make test`: 654 passed.


## Tramo 4 — Circuito, guardia del dashboard y campañas

- [x] 4.1 `import_run.py` y `compare.py`: campañas `dmd_entradas` (6 carpetas vía `series_runs`, estado desde `zona`, `operadores.npz` a `data/` sin ir a MLflow). Tests: carga de una campaña `dmd_entradas` sintética y `compare` con 9 campañas sintéticas (horas comunes de las 9; el chequeo contra `metricas.parquet` pasa). Sin cambios de código si ya funciona.
- [x] 4.2 `dashboard/calc/campaigns.py` (design 9): `listar_dmd` omite las campañas cuyo `zona/params.json` tenga `meteo` en `entradas`; sin `entradas`, sin archivo o ilegible se mantienen. Fixture sintético con una campaña de meteo. Tests: la de meteo no aparece en `listar_dmd` con `modos.parquet` ni con `operadores.npz`, sí en `listar` (Modelos); solo calendario, `entradas = []` y la de 009 aparecen. Es la única edición al dashboard.
- [x] 4.3 Crear en `campaigns/` los 6 JSON (`dmd-base-sin-pesos`, `dmd-meteo-sin-pesos`, `dmd-meteo-con-pesos`, `dmd-cal-sin-pesos`, `dmd-cal-con-pesos`, `dmd-meteo-cal-sin-pesos`): `modelo` `dmd_entradas`, `series` `zona`, `params` `{"entradas": [...], "pesos": ..., "seed": 0, "n_boot": 100, "boot_seed": 0}`, `ml.m5.2xlarge`, on-demand y `max_runtime_s` del 3c.2 (no el del 3.5). Test que los valida con `campaign.py` (nombres y largo de D18).
- [x] 4.4 Commitear todo (el árbol debe quedar limpio) y construir la imagen; anotar el tag impreso:
  ```powershell
  python scripts/campaign.py build
  ```
- [x] 4.5 Correr `make test`.

> Traspaso: Tramo 4 completo (4.1–4.5). `import_run.py` y `compare.py` no cambiaron: solo tests (campaña `dmd_entradas` con `operadores.npz` en `data/` sin MLflow; `compare` de 9). Guardia en `listar_dmd` (`_usa_meteo` lee `zona/params.json`); las 6 campañas con `max_runtime_s` 9000. Imagen construida: `sinca-train:dbb070c46833` (HEAD `dbb070c`). `make test`: 659 passed.
> Sigue: Tramo 5 — 5.1 [OPERADOR] push de la imagen `dbb070c46833`.

## Tramo 5 — AWS y cierre

- [x] 5.1 [OPERADOR] Empujar la imagen (`dbb070c46833`, digest `sha256:5778a05b…`). Confirmar al terminar:
  ```powershell
  $repo = terraform -chdir=infra output -raw ecr_train_url
  aws ecr get-login-password --region us-east-1 --profile desareca_dev | Set-Content -NoNewline -Encoding ascii $env:TEMP\ecr.txt
  cmd /c "docker login --username AWS --password-stdin $($repo.Split('/')[0]) < $env:TEMP\ecr.txt"
  docker tag sinca-train:<sha> "${repo}:<sha>"
  docker push "${repo}:<sha>"
  ```
- [x] 5.2 [OPERADOR] Lanzar primero `dmd-meteo-cal-sin-pesos` (el más pesado), leer el tiempo real del job (`TrainingTimeInSeconds`) y confirmar que cabe en `max_runtime_s` (el del 3c.2 es solo una cota extrapolada). Anotar el tiempo real en el traspaso. Pasar el id impreso:
  ```powershell
  docker compose run --rm dev python scripts/campaign.py start campaigns/dmd-meteo-cal-sin-pesos.json --image-tag <sha>
  docker compose run --rm dev python scripts/campaign.py status <campaña-meteo-cal>
  aws sagemaker describe-training-job --training-job-name sinca-<campaña-meteo-cal>-zona --profile desareca_dev --query "[TrainingJobStatus,TrainingTimeInSeconds,BillableTimeInSeconds]"
  ```
  Verificar `COMPLETA` en `resumen.json`. Un `Stopped` por timeout se lee en `TrainingJobStatus`: parar y consultar; subir `max_runtime_s` y relanzar es decisión del operador.
  Hecho: `dmd-meteo-cal-sin-pesos-20261202-0002`, `COMPLETA`, 496 s (5,5 % de la cota 9000 s).
- [x] 5.3 [OPERADOR] Lanzar las otras 5, de a dos si la cuota de `ml.m5.2xlarge` no alcanza (un `ResourceLimitExceeded` se lee en `status`). Revisar la cuota antes si se quiere, y pasar los 5 ids impresos:
  ```powershell
  aws service-quotas list-service-quotas --service-code sagemaker --profile desareca_dev --query "Quotas[?contains(QuotaName,'ml.m5.2xlarge') && contains(QuotaName,'training job usage')].[QuotaName,Value]"
  docker compose run --rm dev python scripts/campaign.py start campaigns/dmd-base-sin-pesos.json --image-tag <sha>
  docker compose run --rm dev python scripts/campaign.py start campaigns/dmd-meteo-sin-pesos.json --image-tag <sha>
  docker compose run --rm dev python scripts/campaign.py start campaigns/dmd-meteo-con-pesos.json --image-tag <sha>
  docker compose run --rm dev python scripts/campaign.py start campaigns/dmd-cal-sin-pesos.json --image-tag <sha>
  docker compose run --rm dev python scripts/campaign.py start campaigns/dmd-cal-con-pesos.json --image-tag <sha>
  docker compose run --rm dev python scripts/campaign.py status <campaña>
  ```
  Verificar que cada una termina sola con `estado` `COMPLETA`.
  Hecho: `dmd-base-sin-pesos-20261202-0014` (555 s), `dmd-meteo-sin-pesos-20261202-0015` (631 s), `dmd-meteo-con-pesos-20261202-0017` (665 s), `dmd-cal-sin-pesos-20261202-0027` (576 s), `dmd-cal-con-pesos-20261202-0031` (585 s). Todas `COMPLETA`.
- [x] 5.4 [OPERADOR] Importar las 6 campañas (`docker compose up -d mlflow` antes si hace falta). Confirmar al terminar:
  ```powershell
  docker compose run --rm dev python scripts/import_run.py <campaña-base>
  docker compose run --rm dev python scripts/import_run.py <campaña-meteo-sin-pesos>
  docker compose run --rm dev python scripts/import_run.py <campaña-meteo-con-pesos>
  docker compose run --rm dev python scripts/import_run.py <campaña-cal-sin-pesos>
  docker compose run --rm dev python scripts/import_run.py <campaña-cal-con-pesos>
  docker compose run --rm dev python scripts/import_run.py <campaña-meteo-cal>
  ```
  Verificar 7 runs por experimento, `icap_zona` con clasificación, `modos.parquet` con las 37 ventanas y réplicas 1…100 solo en `2023-01`, `2025-01` y `test`, `configs.json` con 27 entradas y, en `zona/params.json`, `dim_estado` (`6h + 120` con meteo), las 5 series de `meteo` e `imputacion`.
  Hecho: 7 runs por experimento; `icap_zona` con `accuracy`/`recall`/`precision`/`f1`/matriz; 37 ventanas y réplicas 1–100 solo en los 3 ajustes en las 6; 27 configs en las 6; `dim_estado` 696 con meteo (`h=96`), 408 en meteo+calendario (`h=48`), 576 sin meteo; `meteo` (5) e `imputacion` solo en las 3 con meteo; `_B`/`cmedia`/`cdesv` solo en las 3 con calendario.
- [x] 5.5 Comparar y registrar (design 11, D39). Correr la comparación de las 9 (el chequeo contra `metricas.parquet` debe pasar) y, aparte, de a pares: cada campaña nueva con el control y con `dmd-sin-pesos-20261129-0125`. Escribir la entrada de `EXPERIMENT-LOG.md` (plantilla): tabla por horas comunes (persistencia, LightGBM B, 009 sin pesos y las 6 nuevas) en `rmse_pond` (valid, test, ref) y clasificación del `ICAP_zona` (matriz, `accuracy`, `recall`, `precision`, `f1`); horas comunes que quedan; configuración elegida de cada una (¿en el borde del espacio?, ¿|λ| > 1?); efecto de la meteo, del calendario, de ambos y de los pesos, siempre frente al control; conclusión. Anotar que la meteo son las 5 series de D42 imputadas con la vecina (fit = `train` de cada ventana) y que la meteo no usa dato posterior a `t` (vecina causal y ffill de hasta 4 h; D42), con las horas imputadas por serie del 3c.1. Aclarar que los modos con pesos y con entradas no se comparan como el mismo sistema y que el MLflow del baseline no tiene las métricas de clasificación (fuente: `metricas.parquet`). Anotar como `HALLAZGO:` lo que afecte features, partición, modelado o decisiones, sin recomendaciones de modelado.
  ```powershell
  docker compose run --rm dev python scripts/compare.py persistencia-20261127-2352 lightgbm-b-20261128-1128 dmd-sin-pesos-20261129-0125 <las 6 nuevas> --nombre dmd-entradas
  docker compose run --rm dev python scripts/compare.py dmd-sin-pesos-20261129-0125 <campaña-base> <campaña-X> --nombre dmd-entradas-<x>
  ```
  Hecho: comparación de las 9 (138 405 filas comunes, chequeo contra `metricas.parquet` sin avisos) y 5 de a pares; entrada `2026-12-02 - dmd-entradas` en `EXPERIMENT-LOG.md`.
- [x] 5.6 Verificar el criterio de cierre y anotarlo en el traspaso: (1) las 6 campañas `COMPLETA` en AWS; (2) métricas completas (6 series × 36 valid, test y ref), `icap_zona` con clasificación, 37 ventanas de modos con bootstrap en los 3 ajustes, `operadores.npz` con `B` y `dim_estado`, `meteo` e `imputacion` anotadas; (3) tabla comparativa con conclusión en `EXPERIMENT-LOG`, con las horas comunes que quedan; (4) `make test` en verde y 009 sin cambios. Correr `make test`.
  Hecho: (1) las 6 `COMPLETA`; (2) 6 series + `zona` + `icap_zona` con `valid`/`test`/`ref`, 37 ventanas, réplicas 1–100 en los 3 ajustes, `_B`/`cmedia`/`cdesv` con calendario, `dim_estado`/`meteo`/`imputacion` en `params.json`; (3) entrada en `EXPERIMENT-LOG` con 138 405 filas comunes; (4) `make test`: 659 passed, 009 intacta.

> Traspaso: Tramo 5 completo (5.1–5.6), criterio de cierre cumplido. Jobs de 496 a 665 s (7,4 % de la cota 9000); 6 campañas `COMPLETA` e importadas, 7 runs por experimento. Comparación de las 9: meteo + calendario sin pesos es lo mejor del DMDc (`rmse_pond` comunes valid/test/ref 18.30/24.12/24.08), 0.35–0.71 de LightGBM B; los pesos empeoran `valid`, `ref` e `ICAP_zona`. `make test`: 659 passed. Sigue: `/opsx-archive dmd-entradas` (tag `dmd-entradas`). Tramo 5 completo (5.1–5.6), criterio de cierre cumplido. Jobs de 496 a 665 s (7,4 % de la cota 9000); 6 campañas `COMPLETA` e importadas, 7 runs por experimento. Comparación de las 9: meteo + calendario sin pesos es lo mejor del DMDc (`rmse_pond` comunes valid/test/ref 18.30/24.12/24.08), 0.35–0.71 de LightGBM B; los pesos empeoran `valid`, `ref` e `ICAP_zona`. `make test`: 659 passed. Sigue: `/opsx-archive dmd-entradas` (tag `dmd-entradas`).

> Traspaso:

## Notas de implementación

