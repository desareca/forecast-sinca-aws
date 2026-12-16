## Context

En `khp-mlp-sp` el latente predice peor que "nada cambia" (ρ mediano 1,03 en k = 4 a 24, valid de búsqueda). `L_lin` (D55/D58) = `num_lin / den_lin` con `den_lin` = media de ‖z_{t+k}‖²: como z es grande y casi no se mueve en 24 h, la pérdida sale baja sin que la dinámica gane. Decisión nueva: D63 (escrita al proponer; reemplaza la parte de D62 que fijaba `L_lin` = ρ²). Usa también D4, D45, D46, D54, D58–D62.

Reutiliza sin cambiar `koopman`, `ae_dmd`, `bc`, DMD, DMDc, LightGBM ni el dashboard. `koopman_hp` solo gana params con defaults que reproducen su comportamiento.

## Goals / Non-Goals

**Goals:** `L_lin` centrada como opción; `w_lin_base` medido con la misma pérdida; redes de la búsqueda guardadas (60); una campaña de búsqueda; análisis pareado y regla de lectura (D63).

**Non-Goals:** aumentado, reajuste, cambios a `L_pred` o `L_rec`, dashboard, prueba corta en AWS, infraestructura nueva. Aumentado y reajuste solo con orden del operador tras el análisis.

## Decisions

1. **Params (`config.py`, `_koopman_hp_params`).** Dos campos nuevos, con default igual al comportamiento actual: `l_lin` (`"z2"` | `"centrada"`, default `"z2"`) y `redes_busqueda` (ausente = no guarda; si viene, `{"ventanas": [str, ...], "semillas": [int, ...]}`, ambas listas no vacías y sin repetidos, semillas ≥ 0 y contenidas en `semillas_busqueda`; se rechaza con `fase = "reajuste"`, que ya guarda sus redes). Un valor inválido se rechaza con `params.<campo>` antes de leer datos. `torch` sigue sin importarse desde `config`. Que una ventana nombrada exista se comprueba al correr (`search_hp` falla con el nombre).
2. **Pérdida centrada (`perdida_lin_centrada`).** Función nueva en `koopman_hp.py`, al lado de `perdida_lin` (que no cambia). Entradas: `zhat` `(n, 7, d)` (K), `z8` `(n, 8, d)` con `z8[:, 0] = z_t` y `z8[:, 1:] = z_{t+k}`, y `mascara` `(n,)`. Con las filas válidas (S):
   - `zbar` = media de `z8` sobre los 8 puntos (por fila).
   - `num` = media sobre S × 7 de ‖ẑ − z8[:, 1:]‖².
   - `den` = media sobre S × 8 de ‖z8 − zbar‖².
   - `eps` = 1e-3 × Σ_d Var_d, con `Var_d` la varianza (ddof 0) de la dimensión d sobre las S × 8 celdas del lote.
   - `lin = num / (den + eps).clamp(min=1e-12)`. Primero se promedia el lote y después se divide. Sin `detach` en ningún término: el gradiente llega a ẑ, a `z_t` y a `z_{t+k}` por `num`, `den`, `zbar` y `eps`.
   Devuelve `(num, den, eps, lin)`. Propiedades que los tests comprueban: ẑ = z da 0; `a·z + b` da lo mismo que z; ẑ = 0 sobre z iid da ≈ 8/7 ≈ 1,14 (por la media de 8 puntos); z constante da un valor finito. **Lectura mía de D63:** "varianza total de z en el lote" = sobre las filas y los 8 puntos del lote (z_t y z_{t+k}); si el operador la quiere solo sobre las filas, se cambia aquí antes de lanzar.
3. **Entrenamiento (`fit_hp`).** Con `config["l_lin"] == "centrada"`, `z8 = cat(z0[:, None], objetivo)` (ya se calculan en el lote: `z0 = net.encode(x0)` y `objetivo = net.encode(xk)`) y `loss = l_rec + l_pred + w_lin · lin`. Con `"z2"` el camino no cambia. El historial por época trae `rec`, `pred`, `lin`, `num_lin`, `den_lin`; con `"centrada"` suma `eps_lin`, `num_lin` y `den_lin` son las medias de los lotes de `num` y `den`, y `lin` es la media de los `lin` de los lotes. Con `"z2"`, `lin` sigue siendo `num_lin / den_lin`. Los lectores de `hp_curvas.json` ya ignoran columnas extra.
4. **`medir_w_lin_hp` con la misma pérdida.** Con `"z2"` llama a `koopman.medir_w_lin` como hoy. Con `"centrada"`: `L_rec⁰` igual que hoy (MSE de la reconstrucción en `t`), y `L_lin⁰` = media de `lin` sobre los lotes de 256 de los pares del train, en orden aleatorio con la semilla del caso, con `perdida_lin_centrada`, con la `A` y `B` del ridge, sin gradiente; `z8` y la máscara salen de `_tensores_fit`. `w_lin = L_rec⁰ / L_lin⁰`.
5. **Medición local de `w_lin_base`.** Script desechable en `data/tmp` (no se commitea): para 2023-07, 2024-01, 2024-10 y 2025-04 (`VENTANAS_PRUEBA_HP`), sin aumentado, decoder MLP, semilla 0, `_precalentado` (E0 = 30) y `medir_w_lin_hp` con `l_lin = "centrada"`; informa los 4 valores y la mediana, y los compara con 0,854 (el de `khp-mlp`). La mediana va a `campaigns/khp-mlp-lc.json`. Valor no finito o ≤ 0: parada (caso 2).
6. **Redes de la búsqueda.** `search_hp` pasa `con_redes = True` a `ajustar_hp` solo en las corridas cuya (ventana, semilla) esté en `redes_busqueda` y serializa en el acto con `serializar_red` (no acumula copias de torch). Nombre: `<ventana>_<combo>_s<semilla>_c<corte>.pt` (`nombre_red_busqueda`; `nombre_red` del reajuste no cambia, no lleva combo). Se guardan en `zona/redes/` por la vía que ya usa el reajuste. **Elección por tamaño:** una red pesa ≈ 5 MB (encoder 984→512→256→128 y decoder MLP 128→256→512→864, ≈ 1,28 M parámetros float32, más P, M y B). Guardar las 468 de la búsqueda serían ≈ 2,5 GB. Se guardan las de semilla 0 en 2023-07, 2024-01, 2024-10, 2025-04 y test, con los 3 combos y 4 cortes: 5 × 3 × 4 = 60 archivos ≈ 0,3 GB; esas 4 ventanas son las que miden `w_lin_base` y cubren 2023 a 2025. El smoke mide el peso real: si pasa de 8 MB por red (≈ 0,5 GB en total), parada (caso 2). `verificar_salidas` con `redes_esperadas = n` exige n `.pt` también en la búsqueda; sin él, no cambia.
7. **Campaña (`campaigns/khp-mlp-lc.json`).** Igual a `khp-mlp-sp`: `modelo koopman_hp`, `series zona`, `ml.m5.2xlarge` on-demand (`spot false`), `fase busqueda`, `aumentado false`, `decoder mlp`, `ponderar false`, `entradas ["meteo","calendario"]`, `factores_w_lin [0.2, 1, 5]`, `params_r ["sigmoide"]`, `semillas_busqueda [0, 1, 2]`. Cambian: `l_lin "centrada"`, `w_lin_base` (el de la tarea 3.1) y `redes_busqueda` = `{"ventanas": ["2023-07","2024-01","2024-10","2025-04","test"], "semillas": [0]}`. Cota con `cota_horas_hp` (3 combos, 3 semillas) y los tiempos reales de `khp-mlp-sp`: ≈ 6,4 h; `max_runtime_s` = cota × 3 a múltiplo de 600 (69 600, como `khp-mlp-sp`; se informa antes de crear el JSON). Gasto esperado ~6,4 h (~3 USD); máximo 69 600 s × ~0,46 USD/h ≈ 8,9 USD. La pérdida nueva y guardar redes no cambian la cota de forma apreciable; si la campaña se pasa de la cota, se anota (D60).
8. **Smoke local.** Imagen `sinca-train:smoke`, `--cpus 8`, script desechable en `data/tmp`: 1 caso (sin aumentado, MLP, `l_lin = "centrada"`), 1 ventana (2023-07) + test, 3 épocas, cortes reducidos (1, 2), 2 combos (×0,2 y ×5) y 2 semillas, con `redes_busqueda` = 2023-07 y semilla 0. Comprueba: sin inf/NaN en historial (incluye `eps_lin`), predicciones y JSON; redes esperadas = 1 ventana × 2 combos × 2 cortes (+ test) y su peso real; `verificar_salidas` sin faltantes; s/época.
9. **Flujo (D4).** Con las llaves de `sinca-local`: `campaign.py build`, `scripts/push_image.ps1 <sha>`, `campaign.py start campaigns/khp-mlp-lc.json --image-tag <sha>`, una consulta de `status` y parada con la hora estimada de término (caso 5). Una campaña `FAILED` o pasada de su `max_runtime_s` no se relanza (caso 2).
10. **Análisis (`hp_lin_analisis.py` + `scripts/analisis_koopman_hp_lin.py`).** Funciones puras que reutilizan `hp_sp_analisis` (`metricas_tramo`, `filas_comunes_par`) y `rho_dmdc.leer_referencia` / `rho_valor` (la ρ de `khp-mlp-sp` = `sqrt(Σ num / Σ quieto)` de `hp_linealidad`, su elegida, semilla 0, valid, GEC y fuera juntos). Escribe `data/comparacion/koopman-hp-lin-*.md`. **Regla (D63), por campaña con su elegida:**
    - (a) `M_rho` = mediana sobre k ∈ {4, 8, 12, 16, 20, 24} de la mediana de ρ(k) entre las 12 ventanas de búsqueda (semilla 0). Debe ser < 1 y < `M_rho` de `khp-mlp-sp` (que debe reproducir 1,03; si no, parada).
    - (b) F1 del `ICAP_zona` del ensamble de 3 semillas (`semilla = -1`) de la elegida, en filas comunes de las dos: `F1_lc ≥ F1_sp − 0,03`.
    - (c) `rmse_pond` del mismo ensamble y filas: `rmse_lc ≤ 1,02 · rmse_sp`.
    Mejora si (a), (b) y (c). El pareado por factor y corte (mismas filas, semillas, factores y cortes: ρ, F1, `rmse_pond`, tp/fp/fn/tn), test, GEC / fuera y sesgo de picos se informan y no deciden. Si no mejora: parada y consulta.
11. **Tests y `real` (D45).** Sintéticos (`make test`), con torch en float64 donde conviene: params (defaults, `l_lin` inválido, `redes_busqueda` inválido, rechazo en reajuste); pérdida centrada (ẑ exacto = 0; `a·z + b` invariante; ruido puro ≈ 8/7 con tolerancia; latente constante finito, también con ẑ ≠ z; gradientes finitos y distintos de cero hacia `z_t` y `z_{t+k}`; valor a mano en un caso de 2 filas); `fit_hp` con `"centrada"` trae `eps_lin` finito; `medir_w_lin_hp` con `"z2"` = `koopman.medir_w_lin` y con `"centrada"` finito y positivo; búsqueda sintética con `redes_busqueda` guarda las redes esperadas con el nombre nuevo y sin él no guarda; `verificar_salidas` con y sin `redes_esperadas` en la búsqueda; `hp_lin_analisis` con valores a mano (ρ por k y mediana, las tres condiciones en sus bordes: F1 −0,03 justo, `rmse` +2 % justo, ρ = 1 justo); el JSON de la campaña valida con `campaign.py`. Regresión: con los defaults, `perdida_lin`, el historial de un `fit_hp` sintético, `medir_w_lin_hp` y una búsqueda sintética dan lo mismo que antes; `koopman`, `ae_dmd` y `bc` siguen verdes. `real` (`make test-real`, al cierre, porque el change toca el job): `khp-mlp-lc` carga en cobertura con motivo "búsqueda"; `configs.json` con 12 filas y `por_semilla` de 3; 60 redes en `zona/redes/`; `verificacion.json` sin faltantes; `hp_predicciones` trae `semilla = -1` y las 3 semillas; `hp_linealidad` trae la elegida en las 12 ventanas.

## Risks / Trade-offs

- **`eps` depende de cómo se lea "varianza del lote".** Mitigación: la lectura está en el punto 2, con test; el piso es 1e-3 de la varianza total, así que cambiarla solo mueve la escala del denominador donde `den` es chico.
- **El lote de 256 filas al azar mezcla meses**: la varianza del lote incluye la diferencia entre meses (~88 %), y `eps` queda grande frente a `den` (~1,4 %). Es lo fijado en D63; el efecto sobre ρ lo mide el análisis. Si `eps` domina el denominador, la pérdida casi no distingue dinámicas: se anota como `HALLAZGO:` con cifras (`eps_lin` y `den_lin` por época).
- **`w_lin_base` cambia de escala** con la pérdida nueva: por eso se mide de nuevo; los factores ×0,2/×1/×5 siguen igual.
- **La elegida de cada campaña puede ser otro (combo, corte)**: la lectura compara elegidas, como D63; el pareado por celda lo informa.
- **Una sola búsqueda con 3 semillas**: ρ se lee con semilla 0 (la de la referencia); el ensamble decide F1 y `rmse_pond`.
- **Las redes ocupan ≈ 0,3 GB en S3 y en `data/training/`.** Mitigación: solo 60, y se descartan con el flujo normal si el operador lo pide.

## Migration Plan

1. Código y tests con los defaults (reproduce `koopman-hp-sp`).
2. Medición local de `w_lin_base` y smoke; campaña creada.
3. Imagen empujada y campaña lanzada (parada, caso 5).
4. Import y análisis con la regla de D63.
5. Registro en `EXPERIMENT-LOG`, `make test-real` y cierre. Al cerrar, el arquitecto agrega a D63 solo el resultado.

## Open Questions

Ninguna. Aumentado y reajuste quedan fuera hasta que el operador los pida.
