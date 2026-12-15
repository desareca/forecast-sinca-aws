Tag al cierre: `rho-dmdc`. En el host no hay `make`: usar `docker compose run --rm dev pytest -q` como `make test` y `docker compose run --rm dev pytest -q -m real` como `make test-real`. Detalle en `design.md` (numeración de los puntos) y en D62 de `decisions.md`. Local, sin AWS, sin campañas, gasto 0: no hay lote ni push de imagen. `dmdc`, `zona_frame`, `koopman*`, campañas y dashboard no cambian. Durante un tramo, correr solo los tests de lo que se tocó y `make test` completo al final (D45). Un commit por tarea.

**Pase automático.** Cada tramo termina con `make test` en verde y su `> Traspaso:`; pasa al siguiente con `siguiente_tramo` si se cumplen las condiciones de AGENTS. Paradas previstas: Tramo 3 (`[OPERADOR]` en el cierre). **Parada (caso 2)** si faltan `data/validated/` o algún `operadores.npz` de las 2 campañas, o si el veredicto de D62 es "lados distintos" (design 8c). Cualquier otra duda: anotar en `## Notas de implementación` y consultar.

## Tramo 1 - Funciones puras y tests

Fin del tramo: **pase** al Tramo 2.

- [x] 1.1 `rho_dmdc.py` (design 3 y 5): rollout reducido con control hasta k = 24 (guarda los pasos de K = {1, 4, 8, 12, 16, 20, 24}), `x̂ = U x̃`, bloque MP = 6 primeras columnas y `num`/`quieto` por fila en las dos versiones. Tests: ρ = 0 con dinámica exacta (con y sin `B`), ρ = 1 con `K = I` sin control, valores a mano, bloque MP = instante `t`, paso k igual a `dmdc.rollout_regressors`.
- [x] 1.2 Selección de filas y zona (design 4): máscara por estado finito y observado en `t` y `t+k`, control finito, real finito en `t+k`, `t ∈ [lo, fin−k]`; zona por `gec.zone_mask` de `t`. Tests con arreglos sintéticos (fila con NaN fuera; borde `fin−k`; una fila en GEC y otra fuera).
- [x] 1.3 Agregación (design 6 y 8): sumas por (ventana, tramo, k, zona, versión), ρ = √(Σnum/Σquieto), mediana entre ventanas, `M_test`, `M_valid` y veredicto (sigue / se cierra / parada). Tests: los dos escenarios de D62 y el de lados distintos.
- [x] 1.4 Correr `make test`.

> Traspaso: Tramo 1 listo: rollout, medidas, seleccion, zona, agregacion y regla D62 en `src/sinca/train/rho_dmdc.py` con tests sinteticos; `make test` en verde (1433 passed). Sigue el Tramo 2: `scripts/rho_dmdc.py`, columna `khp-mlp-sp`, render y test `real`. Sin desvios.

## Tramo 2 - Script y tabla

Fin del tramo: **pase** al Tramo 3.

- [x] 2.1 `scripts/rho_dmdc.py` (design 1, 2 y 9): lee `params.json` y `operadores.npz` de las 2 campañas, arma las ventanas con `zona_frame.load` y `ventana_data` (meteo de test desde `meteo_test.parquet`) y llama a las funciones de 1.1-1.3; se detiene con mensaje claro si falta algo (sin tabla parcial).
- [x] 2.2 Columna `khp-mlp-sp` (design 7): ρ desde `hp_linealidad.parquet` (semilla 0, aprendida, combo y corte de la elegida) y render de `data/comparacion/rho-dmdc.md` + `.parquet` (design 6 y 9). Test con un `hp_linealidad` sintético.
- [x] 2.3 Test `real` que reproduce a mano una ventana (una fila de `valid` y una de `test`) de la campaña con calendario. No corre en `make test`.
- [x] 2.4 Correr `make test`.

> Traspaso: Tramo 2 listo: `scripts/rho_dmdc.py` con lectura y validacion de las 2 campanas, ventanas del job (`meteo_test.parquet`), rho, referencia `khp-mlp-sp` y salida `.md` + `.parquet`; tests sinteticos y test `real` a mano (una fila de valid y una de test). `make test` en verde (1438 passed). Sigue el Tramo 3: corrida en contenedor (`--cpus 8`), revision de la tabla, `test-real` de 2.3, entrada en `EXPERIMENT-LOG.md` y parada `[OPERADOR]`. Sin desvios.

## Tramo 3 - Corrida, registro y cierre

Fin del tramo: **parada (caso 3)**: último tramo. Si el veredicto es "lados distintos", parada (caso 2) con las tablas en las notas.

- [x] 3.1 Correr `scripts/rho_dmdc.py` sobre las 2 campañas (en el contenedor, `--cpus 8`) y revisar `data/comparacion/rho-dmdc.md`: sin NaN fuera de celdas sin filas; `n` por celda razonable; informar `M_test`, `M_valid` y el veredicto. Correr `make test-real` con el test de 2.3 (solo ese archivo).
- [x] 3.2 Entrada en `EXPERIMENT-LOG.md` (`## <fecha> - rho-dmdc: ρ del DMDc para decidir la línea Koopman`): tabla de ρ por k del bloque MP (cal y sin cal, valid y test), estado completo, GEC / fuera y la referencia `khp-mlp-sp`; el veredicto de D62 tal cual sale de la regla, sin reinterpretarla.
- [ ] 3.3 `[OPERADOR]` Revisar la entrada y confirmar el cierre. El arquitecto agrega el resultado a D62 y actualiza `README.md`; con la orden del operador, el implementador corre `/opsx-archive`, crea el tag `rho-dmdc` y pregunta por el push.

> Traspaso: Tramo 3 casi listo: corrida en contenedor `--cpus 8` sobre las 2 campanas (sin NaN en sumas; n razonable), tabla revisada y `test-real` de 2.3 en verde (1 passed). `M_test=0,6806`, `M_valid=0,7161`, veredicto D62 "Koopman sigue". Entrada agregada en `EXPERIMENT-LOG.md`; sigue 3.3 `[OPERADOR]`: revisar la entrada y confirmar el cierre. Sin desvios.

## Notas de implementación

