## Context

`koopman-hp` (D58-D61) da ρ ≥ 1 en el latente. Antes de seguir con Koopman hay que saber si un modelo lineal simple (DMDc, D38/D46) también pierde contra "quieto" en horizontes de 4 a 24 h. Decisión nueva: D62 (escrita al proponer). Usa también D23, D28, D38, D46, D50 y D56.

## Goals / Non-Goals

**Goals:** ρ del DMDc por (ventana, tramo, k, zona), en estado completo y bloque MP; tabla con `khp-mlp-sp` de referencia; regla D62.

**Non-Goals:** ρ de Koopman en el bloque MP (exige las redes de `-aj`, `--con-redes`); reajustes; campañas; dashboard; cambios a `dmdc` o `zona_frame`.

## Decisions

1. **Ventanas: el código del job, no otro módulo.** El script usa lo mismo que la campaña DMDc y que `src/sinca/dashboard/calc/empuje.py` (ese archivo es solo un ejemplo ya existente de cómo leer `operadores.npz` con ese código): `zona_frame.load(store, entradas=...)`, `zona_frame.ventana_data(frame, nombre, meteo=...)` y `dmdc.states_in(ventana, h, lo, fin, m)` + `dmd.state_mask`. `h`, `m` y `entradas` salen de `params.json` de la campaña (`elegida.h`, `elegida.m`, `entradas`; la 1.ª: 144 y 48). En la ventana `test` la meteo sale de `zona/meteo_test.parquet` (la del job), como en el dashboard. No se reimplementa el armado de estados, la imputación ni la máscara. Si falta `data/validated/` o algún `operadores.npz` está incompleto: parada (caso 2).
2. **Operadores.** Por ventana, de `operadores.npz`: `K` (Ã), `U` (V), `B` (B̃, solo con calendario). `media`/`desv` no se necesitan: todo se mide en z-score (el estado de `states_in` ya lo está), así ρ no depende de la escala.
3. **Rollout (reutiliza `dmdc`).** Estado reducido `x̃_t = Uᵀ x_t`; `x̃_{t+k} = K x̃_{t+k-1} + B c_{t+k-1}` hasta k = 24 (un solo avance, se guardan los pasos en K = {1, 4, 8, 12, 16, 20, 24}); `x̂_{t+k} = U x̃_{t+k}`. Es la misma ecuación que `dmdc.predict` (`P` y `Q_j`), pero con los pasos por separado, porque `predict_pasos` no admite control. Un test comprueba que el paso k coincide con `dmdc.rollout_regressors` (`A^k` y `S·B`). Sin calendario no hay `B` ni `c`.
4. **Filas (misma convención que `hp_linealidad`, D59).** Para cada ventana y tramo (`valid` en las 36 ventanas, `test` en la 37.ª), `lo = max(ini, h-1, m-1)`, `t ∈ [lo, fin-k]`; una fila entra si el estado completo en `t` y `t+k` es finito y observado (`dmd.state_mask`), el control de `t .. t+k-1` es finito y el real de MP en `t+k` es finito. La zona (GEC o fuera) sale de `gec.zone_mask` sobre la hora local de `t` (D50).
5. **Medidas por fila.** Estado completo: `num = ‖x̂_{t+k} − x_{t+k}‖²` y `quieto = ‖x_t − x_{t+k}‖²` sobre las `dim_estado` columnas (MP con rezagos + meteo). Bloque MP: lo mismo sobre las 6 primeras columnas (instante más reciente: `states_in` pone el instante `t` primero). Se guardan las **sumas** por (ventana, tramo, k, zona, versión): `num`, `quieto`, `n`.
6. **Agregación.** `ρ = √(Σnum / Σquieto)`. Por ventana, zonas juntas o por separado. "Mediana" = mediana entre ventanas de ese ρ. La tabla reporta, por campaña y versión: valid (mediana entre las 36 ventanas) y test, GEC / fuera / juntos, para cada k; además valid solo en las 12 ventanas de `ventanas_busqueda(3)` + test (las de `khp-mlp-sp`), para comparar parejo.
7. **Columna de referencia `khp-mlp-sp`.** De `zona/hp_linealidad.parquet`: semilla 0, `variante = aprendida`, ρ = √(Σ`num_lin` / Σ`quieto`) por (ventana, tramo, k, zona) y misma agregación. Se elige el combo y el corte de la elegida del ensamble de `configs.json`; si la campaña no trae `elegida`, se usa el de menor `puntaje`. Solo referencia: está en el latente de 128 dimensiones, otro espacio que el estado o el bloque MP del DMDc; no entra en la regla.
8. **Regla D62 (fijada antes de correr).** Decide `dmda-meteo-cal-sin-pesos`, versión **bloque MP**. `ρ_test(k)` = ρ del tramo test con GEC y fuera juntos, para k ∈ {4, 8, 12, 16, 20, 24}; `ρ_valid(k)` = mediana entre las 36 ventanas valid (zonas juntas). `M_test` = mediana de los 6 `ρ_test(k)`; `M_valid` = mediana sobre k ∈ {4, …, 24} de la mediana de ρ(k) entre las 36 ventanas valid (mismo orden que `M_test`). (a) Si `M_test < 1` y `M_valid < 1`: la línea Koopman sigue (latente con `L_lin` = ρ², centrado y peso diario). (b) Si `M_test ≥ 1` y `M_valid ≥ 1`: se cierra la línea y `dashboard-koopman` se descarta. (c) Si `M_test` y `M_valid` quedan a lados distintos de 1: **parada y consulta**, sin decidir con test solo. Estado completo, GEC / fuera, la otra campaña y la columna `khp-mlp-sp` se informan y no deciden.
9. **Salidas.** `data/comparacion/rho-dmdc.md` (tablas de ρ por k; fila de la regla con `M_test`, `M_valid` y el veredicto) y `data/comparacion/rho-dmdc.parquet` con las sumas por celda. `data/` está fuera de git; el `.md` se cita en `EXPERIMENT-LOG`.
10. **Código.** `rho_dmdc.py` solo tiene funciones puras sobre arreglos (`numpy`; sin `torch`, sin leer disco ni S3). El script lee, llama y escribe. Tests sintéticos en `tests/`; el test que lee datos reales lleva la marca `real` (no corre en `make test`).

## Risks / Trade-offs

- **Quieto es barato en el estado completo** (los rezagos se repiten entre `x_t` y `x_{t+k}` hasta k ≥ h), por eso ρ del estado completo sale alto por construcción en k chicos. Por eso la regla mira el bloque MP.
- **Test es una sola ventana** (~34 días de episodio, ruidoso): por eso la condición (c) con valid.
- **Bloque MP en z-score** pondera las 6 series por igual (como `L_lin` del latente en D55): no es ρ en µg/m³.
- Si ρ_MP sale < 1 solo porque el DMDc se ajustó con un paso (k = 1) y se evalúa a k ≥ 4, el resultado igual vale: es lo que se quiere saber del estado.
