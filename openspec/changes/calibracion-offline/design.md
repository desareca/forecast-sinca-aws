## Context

D66 dejó las 5 `rl-*` sin calibrar, con `hp_predicciones` de `valid`, `test` y `bloques` (ensamble y semillas, por corte). Las DMD/DMDc existentes no tienen calibración. D67 (escrita al proponer) calibra offline, sin reentrenar, con las dos calibraciones de D65 (V0 y V2+V4+V1). Es local (Docker); no toca S3, el job ni el dashboard.

## Goals / Non-Goals

**Goals:** alternas calibradas cargables con `compare`, coeficientes por ventana y serie, ρ de las DMD/DMDc y una tabla de cifras.

**Non-Goals:** dashboard, precálculo, elegir modelos, G2, calibrar por semilla o por corte intermedio, reentrenar, S3.

## Decisions

1. **Modelos (17).** Se resuelven por `campaign.json.nombre`, carpeta más nueva no descartada (D24).
   - AE: `rl-ae-mlp`, `rl-ae-mlp-cal`, `rl-ae-conv`.
   - Koopman: `rl-khp-modal` y `rl-khp-ridge`, cada una con ×1 (`predictions.parquet`) y ×5 (`predictions_x5.parquet`): 4 modelos.
   - DMD/DMDc (10): `dmd-sin-pesos` y `dmd-con-pesos` (las carpetas `-0125` y `-0127`; las `-0044` y `-0055` están descartadas), `dmd-cal-sin-pesos`, `dmd-cal-con-pesos`, `dmd-meteo-sin-pesos`, `dmd-meteo-con-pesos`, `dmd-meteo-cal-sin-pesos`, `dmda-meteo-sin-pesos`, `dmda-meteo-cal-sin-pesos` y `dmda-meteo-log`.
   - Fuera: `dmd-base-sin-pesos`, `cal-*` y `calep-*` (ya calibradas por el job), LightGBM y persistencia.
   - `dmda-meteo-log`: se calibra su salida principal (sin corrección de sesgo, `@bc` no); su espacio de estado es log1p.
2. **Calibraciones, todo de `calibracion.py` (no se reimplementa ningún ajuste).**
   - **V0:** `calibracion.ajustar(y, ŷ, umbral)` y `max(0, a + b·ŷ)` = `calibracion.aplicar`. Pesos y `alpha` = 0,02 de D65.
   - **V2+V4+V1:** `calibracion.ajustar_v241(y, ŷ, x_t, umbral, mask_gec)` (NNLS, `a ≤ 0`, `b ≥ 1`, `c ≥ 0`, solo filas GEC) y `calibracion.aplicar_v241`, con `max(0, ·)` después de aplicar (`aplicar_v241` no recorta). Sin tope superior de `b` (el `[1; 2]` de D65 era de la actualización por época). `x_t = calibracion.media_movil_24h(ventana.raw)` sobre toda la ventana y luego indexada; `mask_gec = gec.zone_mask(index)`; `umbral = ventana.umbrales`.
   - Un par `(a, b)` o terna `(a, b, c)` por (ventana, serie). `n` = filas finitas usadas.
   - **No comparable con `cal-*`:** los `@v241` de `cal-dmdc`, `cal-ae-b0`, `cal-khp-lc` y `cal-khp-rid-c` salen de `scripts/calibracion_variantes.py`, que ajusta en dos pasos (primero `c`, después una afín acotada sobre `ŷ + c·z`) y aplica `a + b·(ŷ + c·z)`. Aquí es la definición de D65 (`ŷ + g·[a + (b−1)·ŷ + c·z]`, NNLS conjunto). Las cifras de los dos `@v241` no son comparables una a una y no se comparan en este change.
3. **Datos de ajuste.**
   - **AE y Koopman:** `hp_predicciones.parquet`, `tramo = bloques`, `semilla = −1`, el corte final (AE 30; Koopman 30), `variante = aprendida`; Koopman por `combo` (`x1_sigmoide` → ×1, `x5_sigmoide` → ×5); AE con `combo` nulo. Se descartan las filas NaN (sin estado completo por huecos de MP); `filas_calibracion` de `bloques.json` no las descuenta, así que no sirve de `n`. `y` = `ventana.target` en esos timestamps.
   - **DMD/DMDc:** predicción del tramo `train` de cada ventana con `operadores.npz` (con todo el train; no memoriza), como `cal-dmdc` (`dmdc._calibrar`), según `campaign.json.modelo`: `dmd` (`dmd-sin-pesos`, `dmd-con-pesos`) → `dmd.predict_range(ventana, K, U, h, ini, fin)` con `<ventana>_K` y `<ventana>_U`; `dmd_entradas` (las otras 8) → `dmdc.predict_range(ventana, K, B, U, h, ini, fin, m)`, con `B` y `m` solo si la campaña los tiene. `log1p`: `ventana_data(..., transformacion="log1p")`, salida sin corrección. Test: `meteo_test.parquet` de la campaña, como `scripts/rho_dmdc.py`.
   - **Puerta de verificación (DMD/DMDc):** antes de calibrar, la predicción reconstruida de `valid` y `test` debe reproducir la de `predictions.parquet` (máx. |dif| ≤ 1e-3 µg/m³). Aplica igual a las 10 (cada una con su `predict_range`). Si no, esa campaña se detiene (caso 2).
   - **Control contra `cal-dmdc`:** `dmda-meteo-cal-sin-pesos` y `cal-dmdc` son el mismo modelo, con los mismos operadores; `cal-dmdc` calibra con `dmdc._calibrar` (V0, todo el train). Los `a`, `b` y `n` de V0 de `dmda-meteo-cal-sin-pesos` (por ventana y serie) deben igualar los de `cal-dmdc/zona/calibracion.json` con tolerancia 1e-6 (`n` exacto).
4. **Aplicación y salidas.** Se aplica sobre las filas de la predicción base (`predictions.parquet` o `predictions_x5.parquet`), de modo que la alterna trae exactamente las mismas claves y el mismo `y_true`. Cada ventana usa sus propios coeficientes (el test, los de su ventana). Por run (serie) en `data/training/<campaña>/<slug>/`, columnas `ventana, tramo, timestamp, y_true, y_pred`:

   | Archivo | Sufijo `compare` | Contenido |
   |---|---|---|
   | `predictions_v0.parquet` | `@v0` | V0 sobre `predictions.parquet` |
   | `predictions_v241.parquet` | `@v241` | V2+V4+V1 sobre `predictions.parquet` |
   | `predictions_x5_v0.parquet` | `@x5v0` | V0 sobre `predictions_x5.parquet` (solo Koopman) |
   | `predictions_x5_v241.parquet` | `@x5v241` | V2+V4+V1 sobre `predictions_x5.parquet` (solo Koopman) |

   `compare.ALTERNAS` suma `v0`, `x5v0` y `x5v241` (`v241` ya existe, con el mismo significado de variante calibrada). Es el único cambio a `compare.py`. En `zona/`: `calibracion_v0.json` (`{"modo": "v0", "alpha", "filas": [{ventana, serie, a, b, n, combo?}]}`) y `calibracion_v241.json` (igual con `c`; formato ya usado por `@v241`). `combo` solo en Koopman (`x1_sigmoide`, `x5_sigmoide`). Las métricas de las alternas se calculan al vuelo (D51); no entran a `metricas.parquet`.
5. **ρ de linealidad (DMD/DMDc).** `data/comparacion/rho-dmd-offline.parquet`, con las columnas de `rho-dmdc.parquet` (`campana, ventana, tramo, k, zona, version, num, quieto, n`), para las 10 campañas. Reusa `medir_tramo` de `scripts/rho_dmdc.py` (se carga por ruta, como hacen sus tests) y `sinca.train.rho_dmdc`. Las campañas sin `m` en `elegida` (no ampliadas, y las 2 `dmd`) usan `m = None`; sin meteo, `dmdc.states_in` es igual a `dmd.states_in(ventana.z, …)`, así que `medir_tramo` sirve para las 10. Control: las filas de `dmda-meteo-cal-sin-pesos` y `dmda-meteo-sin-pesos` igualan las de `rho-dmdc.parquet`.
6. **Tabla de comparación.** `data/comparacion/calibracion-offline.parquet` y `.md` (la misma tabla, sin texto interpretativo). Una fila por modelo (17): `modelo` (`rl-khp-modal@x5` para ×5), `familia` (`ae`, `koopman`, `dmd`, `dmdc`), y por versión `sin`, `v0`, `v241` las columnas `rmse_pond_valid`, `f1_valid`, `rmse_pond_test`, `f1_test`, más `horas_valid` y `horas_test`. Las cifras son las de `compare` (promedio de las 6 series para `rmse_pond`; F1 de episodios de `icap_zona`), calculadas con `compare.build` sobre `[base, base@v0, base@v241]` en las horas comunes de las tres versiones del propio modelo (`comunes`). No hay recomendación ni orden por mejor.
7. **Script.** `scripts/calibracion_offline.py` (en Docker: `docker compose run --rm dev python scripts/calibracion_offline.py`), con `--campana <nombre>` opcional y sin `--forzar`: escribe solo sus archivos (los de la tabla de 4) y la tabla; es determinista y se puede relanzar. La lógica pura vive en `src/sinca/train/calibracion_offline.py` (numpy y pandas, sin `torch`): ajustar y aplicar por (ventana, serie), leer filas de bloques, escribir alternas y JSON. Lee `data/validated/` por `zona_frame` (solo `target`, `raw`, `umbrales`, `index`); no usa S3.
8. **Reimport.** `import_run.fetch` solo escribe lo que está en S3 y no borra archivos locales: los archivos calibrados (nombres que no existen en S3) no se pisan. Se agrega un test que lo comprueba con un almacén falso. Si un reimport cambia `predictions.parquet`, la alterna queda desfasada; el script se relanza (determinista).
9. **Sin cambio en `decisions.md` previas.** D67 solo agrega; no ajusta D65 ni D66.

## Riesgos

- Reconstrucción de DMD/DMDc: tiempo de predecir el train de 37 ventanas con estados de hasta ~1100 dimensiones. Se procesa campaña a campaña. Si una pasa de ~1 h, se anota.
- Pocos episodios en los bloques de una ventana: `ajustar_v241` devuelve `(0, 1, 0)` y `ajustar` `(0, 1)` sin filas o con `ŷ` constante; se registra `n`.
