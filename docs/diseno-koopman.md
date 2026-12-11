# Diseño Koopman y changes siguientes

Acordado con el operador el 2026-12-10. Insumo para el arquitecto; las decisiones pasan a `decisions.md` al proponer cada change.

## Orden de changes

1. `infra-pendientes`
2. `koopman`
3. `dashboard-koopman`
4. `combinacion` (O8)

Posibilidades, sin plan: entender los peaks de LightGBM (O11), residuo con árboles (O10), A por régimen (O9), log del target, GRU como dinámica, meteo pronosticada (O2), pesos de las pérdidas como hiperparámetro, pérdida con los 24 pasos, train más corto si los modos se desplazan entre ventanas.

## 1. `infra-pendientes`

- O3: `states:StopExecution` para `sinca-local`, solo sobre `sinca-lote` y `sinca-campaign`.
- O4: `campaign.py lote` se niega si hay un lote `RUNNING` (`lote-status`), salvo bandera explícita.
- `terraform apply` del operador.
- O5 (pase automático de tramos) queda fuera: es del plugin, no de este proyecto.

## 2. `koopman`

### Modelo

- Módulo nuevo `koopman.py`; reutiliza lo común de `aedmd.py` sin modificar `ae_dmd`.
- Estado: MP `h` 144, meteo `m` 24 en todas las campañas, imputación causal (D42).
- Dinámica: `z_{t+1} = A z_t + B c_t`. Meteo solo por el encoder. Calendario por B, entrenable; sin calendario no hay B.
- A modal: diagonal por bloques, 2×2 `σ(p_i)·R(θ_i)` y 1×1 `σ(p_i)`, con `R(θ) = [cos θ, −sin θ; sin θ, cos θ]`. `p` y `θ` entrenables por gradiente → |λ| < 1 siempre.
- Encoders: MLP y GRU. GRU (enmienda 2026-12-10, D55/D57): rama MP = MP 6×144 en 24 bloques de 6 h → 24×36 → Linear 36→32 por bloque → GRU 1 capa, H 64, 24 pasos → último estado (64); rama meteo = Linear 120→64 sobre 5×24; concatenar 128 → lineal → z. El costo lo pone el número de pasos de la GRU (bench en D57). Decoder MLP común. Conv1D fuera.

### Pérdida

`L = L_rec + L_pred + w_lin·L_lin`, `K = {1, 4, 8, 12, 16, 20, 24}`.

- `L_rec`: reconstrucción del bloque MP en t.
- `L_pred`: MSE por paso entre MP decodificado en t+k y el real (z-score).
- `L_lin`: `‖ẑ_{t+k} − enc(x_{t+k})‖²` dividido por la media de `‖enc(x)‖²`.
- `w_lin = L_rec⁰ / L_lin⁰` sobre la red precalentada con A por ridge; fijo por campaña.
- Corregir D47: `L_pred` es por paso en el código, no MSE del promedio.

### Inicio (precalentado)

1. AE β0 (solo `L_rec`; épocas medidas en la prueba corta).
2. Ridge 1e-4 sobre ese latente.
3. `A_r = P M P⁻¹`; `r` y `θ` iniciales desde M; |λ| ≥ 1 → `r` = 0,999.
4. P a la última capa del encoder, P⁻¹ a la primera del decoder; `B = P⁻¹ B_r`.

### Entrenamiento y búsqueda

- Sin early stopping: E épocas fijas, de la prueba corta. Curva de valid cada 5 épocas, solo diagnóstico.
- Campañas: {MLP, GRU} × {sin, con calendario} = 4.
- Búsqueda d {64, 128} en 12 ventanas valid de todo el año (paso 3), 3 semillas en ensamble.
- Selección: mayor F1 dentro del 2 % del mejor `rmse_pond`. `control_test` y reajuste en 37 ventanas como D47.

### Salidas

- Principal: A aprendida.
- Variantes (patrón `@bc`): latente final con A por ridge 1e-4; precalentado (AE β0 + ridge).
- Diagnósticos:
  - linealidad `ρ(k) = sqrt(Σ‖ẑ_{t+k} − enc(x_{t+k})‖² / Σ‖z_t − enc(x_{t+k})‖²)`, k = 1…24, valid y test, GEC y fuera, con A aprendida y con ridge;
  - error de red por k (`dec(enc(x_{t+k}))` vs real) y de dinámica (`dec(ẑ_{t+k})` vs `dec(enc(x_{t+k}))`);
  - `r` y `θ` al inicio y al final por ventana y semilla;
  - |λ| máximo, `w_lin`, curvas.

### Prueba corta en AWS

Campaña `koop-prueba-…`, descartada después. Antes del push, smoke local mínimo. Por encoder, 1 semilla, 60 épocas:

| Caso | Ventanas | Para qué |
|---|---|---|
| Modal + precalentado | 4 | E, `w_lin`, tiempos |
| Libre + precalentado | 2 | Ver si diverge |
| Modal + neutro (todo 2×2, θ parejo en (0, π), r = 0,9) | 2 | Ver si el precalentado sesga los modos |
| Modal + precalentado + calendario | 1 | Que corre y cuánto tarda |

Paradas y consulta:

- Libre con |λ| > 1,05, o `inf`/NaN.
- Curva que sigue bajando en la época 60.
- Modal claramente peor que libre.
- Neutro igual o mejor que precalentado con modos distintos → se usa neutro.
- Algún `r` pegado cerca de 1 → se informa.
- Cota por campaña > 10 h: si es la GRU, se lanzan las MLP y se consulta la GRU (opciones del operador: achicar búsqueda, más CPU, GPU).

### Infraestructura

`ml.m5.2xlarge` CPU, `sinca-lote`, guardia de lote, `max_runtime_s` = cota × 3.

### Lectura

- Test, horas comunes, GEC y fuera. F1 principal; `rmse_pond` y sesgo en peaks de apoyo. Valid se reporta.
- Mejora: F1 +0,03 o más, o `rmse_pond` > 2 % mejor sin perder más de 0,03 de F1.
- Niveles: (1) contra precalentado, en los dos encoders; (2) contra DMDc meteo y meteo + calendario y AE MLP β0 de `ae-dmd`; (3) peaks contra DMDc y LightGBM B.
- Comparativo, no exige ganar. Si no mejora, se investiga con los diagnósticos.

Fuera: log del target y dashboard.

## 3. `dashboard-koopman`

Exploratorio. Linealidad ρ(k), modos (inicio y final, entre ventanas, entre semillas), error de red frente a dinámica y variantes.

## 4. `combinacion` (O8)

Un modelo por temporada u otra condición; regla fijada en valid, evaluación en test.
