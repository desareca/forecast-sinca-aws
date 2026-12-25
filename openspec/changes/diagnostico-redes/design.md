## Context

D66–D68 dejaron 7 modelos visibles con redes del corte final en `zona/redes/`:

- `rl-ae-*` (3 campañas): 111 archivos `<ventana>_s<semilla>_c30.pt` (37 ventanas × 3 semillas); `A` y `B` en `zona/operadores.npz` (`<ventana>_s<semilla>_A/_B`); sin `V_r`.
- `rl-khp-*` (2 campañas, combos `x1_sigmoide` y `x5_sigmoide`): 222 archivos `<ventana>_<combo>_s<semilla>_c30.pt`; cada archivo trae red, dinámica (`A` en `dinamica`), `V` (V_r, 984×64) y `meta`. `@x5` es entrada propia con el mismo combo fijo.

Estado y salidas: `validated` (D42, imputación causal), partición de 36 valid + `test` (2026-01-01 a 2026-11-22; 6.482 h usables con estado completo), predicciones guardadas `predictions.parquet` (x1) y `predictions_x5.parquet` (x5), ensamble = media de 3 semillas.

Decisiones copiadas de `decisions.md`:
- D66: 3 semillas; `@x5` como salida aparte; redes del corte final con V_r; bloques de D65 apartados solo del entrenamiento.
- D67: solo ensamble y corte final; puerta de reconstrucción ≤ 1e-3 µg/m³; `a`, `b` no aplican aquí.
- D68: familias y calibración en etiquetas; Dinámica no lleva selector de calibración; `@x5` es combo fijo; `rl-ae-*` ya entran en Dinámica.
- D24: descartes siguen mandando.

Decisiones del operador (2026-12-25):
1. **Atribución:** gradientes integrados, base `x=0, c=0` (media del train de la ventana), 32 pasos midpoint; media de 3 semillas; test de completitud Σ aportes + base ≈ `f(x)` con tolerancia chica y control lineal exacto.
2. **AE en Dinámica:** Familias no aplica (sin `V_r`); Energía en el latente, con aviso en la página.
3. **Semillas en Dinámica:** solo semilla 0. Promediar modos alineados por orden no es fiable: el orden cambia entre semillas con `|λ|` parecidos y los vectores propios tienen fase y escala arbitrarias. Se anota en el design y en la página.
4. **Amplitudes:** pares de train de cada ventana sin quitar bloques de D65, GEC/resto por hora local como DMD; sin empuje del calendario para Koopman/AE.

## Goals / Non-Goals

**Goals:** precálculo local reproducible de A y B para los 7 visibles; lectura en Diagnóstico › Redes y Dinámica › Familias y Energía; formatos compatibles con las funciones y páginas DMD; controles y tests sintéticos.

**Non-Goals:** entrenar, S3, cortes 10/20, calibración, elegir modelo, empuje del calendario, promediar semillas en Dinámica, rehacer DMD/DMDc.

## Decisions

**1. Claves de precálculo y script.** Se precacula por **modelo visible** (`visibles.clave`): `<carpeta>` y, en `@x5`, `<carpeta>@x5`. Así el combo queda fijado por carpeta de precálculo y los artefactos conservan el formato DMD sin columna de combo. `scripts/precalc_redes.py [campaña...] [--forzar]` (target `make precalc-redes`) procesa por defecto los 7 `rl-*` visibles; resuelve la carpeta con `base_campana`; usa `precalc.temporal`, `fuentes.json` (`campaign.json`, `zona/params.json`, `zona/operadores.npz` de AE, `.pt` usados y `validated/`) y avisos de `precalc.cambiadas`. Cada artefacto se escribe solo si falta; los errores de un modelo no cortan el resto. `data/precalc/` < 2 GB o se consulta (D53).

**2. Precálculo A — atribución (gradientes integrados).** Para cada modelo:
- `h`, `m` y las entradas se leen de cada campaña (`zona/params.json`: `params.h`, `params.m`, `entradas`, `meteo`, `control`, `retardos_meteo`): el estado es `6·h + 5·m`, p. ej. 984 en `rl-ae-mlp`/`rl-ae-conv` (h 144, m 24) y 1104 en `rl-ae-mlp-cal` (h 144, m 48). No se supone 984 ni 24 retardos.
- Ventana `test` armada como en el job (`zona_frame.load` + `ventana_data`, meteo guardada si existe o imputada causal), filas con estado completo y control finito (≈ 6.482 h).
- Función `f_s(x, c)`: `z = encode(x)`, 24 pasos `z_k = A z_{k-1} + B c_{t+k-1}` (mismo orden que `aedmd.rollout_latente` y `predecir_filas_hp`), `decode(z_k)[:6]` promediado en 24 pasos, desnormalizado con `desv[:6]` y `media[:6]` → µg/m³, 6 salidas. Se usa `B·c` cuando la campaña tiene control: Koopman (`meteo+calendario`) y `rl-ae-mlp-cal` (`meteo+calendario`, `m = 48`, `B` de `operadores.npz`); en `rl-ae-mlp` y `rl-ae-conv` (`entradas = ["meteo"]`) no hay `c` ni `B`. Se calcula solo el primer bloque del decoder (los primeros 6 de sus 864): mismo resultado, mucho menos cómputo y memoria.
- Red de cada semilla: `koopman_hp.cargar_red` (red, `dinamica.matriz()`, `B`) o `aedmd.cargar_red_ae` + `A` y `B` de `operadores.npz`. Un solo combo por clave (`x1_sigmoide` si no es `@x5`).
- IG: senda recta de `(0, 0)` a `(x, c)` (solo `x` sin control), 32 puntos midpoint; atribución por salida `s` y coordenada = `(x - 0) · (1/32) Σ_t ∂f_s/∂x(x_t, c_t)` (y lo mismo para `c` cuando existe), ya en µg/m³.
- Grupos: los mismos de DMD (`dmd_shap.retardos(h)`, `grupos(salidas, h)`, `grupos_meteo(info.meteo, info.retardos_meteo)`, `grupos_calendario(info.control)`): MP serie × 7 grupos de retardo, meteo por serie sumando sus `m` retardos (24 o 48), calendario por grupo (hora, día de la semana, feriado, GEC) cuando la campaña lo tenga; el calendario se atribuye igual en Koopman y en `rl-ae-mlp-cal`.
- Ensamble: atribución firmada por grupo y hora = media de las 3 semillas (IG es lineal en `f`, así que es la IG del ensamble media); `valor = mean_horas |atribución|`; `pct` sobre el total de cada salida (suma 100), igual que `dmd_shap.aportes`.
- Guardias: (a) **reconstrucción**: la predicción del ensamble en el test reproduce `predictions.parquet` (x1) o `predictions_x5.parquet` (x5) dentro de 1e-3 µg/m³; (b) **completitud**: `|Σ grupos + f(0,0) − f(x)|`; medida con la red real (muestra de 24 filas, 32 pasos): medio 0,05–0,30 µg/m³ y máximo 0,3–1,0 µg/m³ (redes ReLU, segmentos lineales a trozos); se exige medio ≤ 1 µg/m³ y máximo ≤ 3 µg/m³. Los errores se guardan en `atribucion.json`; si falla una guardia, no se escribe el artefacto.
- Artefactos por modelo: `atribucion.parquet` (columnas `dmd_shap.APORTES_COLUMNS`: `salida, entrada, tipo, ini, fin, retardo, valor, pct`) y `atribucion.json` (`metodo`, `pasos`, `base`, `horas`, `semillas`, `error_completitud_medio`, `error_completitud_max`, `recon_max`).

**3. Precálculo B — dinámica (formato DMD).** Por modelo visible, solo semilla 0 y corte final (30):
- **Koopman (`rl-khp-*`).** Por ventana (37): cargar `<ventana>_<combo>_s0_c30.pt`; `λ, W = eig(A)` con `train_modos.ordered_indices`; quedarse con `Im(λ) ≥ 0` (el conjugado no se cuenta dos veces, como DMD). Estado aumentado `z = [V_rᵀ x ; enc(x)]`; la forma en las series es `Φ = V_r · W[:64, :]` (las 64 primeras coordenadas son `V_rᵀ x`), 984 filas en el orden del estado (MP `lag*6+serie`, luego meteo `lag*5+serie`). Peso por serie con `train_modos.pesos_serie(Φ, 6)` (filas del instante `t`, lag 0).
- **Amplitudes (Koopman y AE).** Pares de train de la ventana con `dmdc.train_pairs(ventana, h, m=24)` (todos, sin quitar bloques de D65); `z0 = red.encode(x0)` (aumentado en Koopman; `enc(x0)` en AE); `b = W⁻¹ z0` con `modos.amplitudes`; energía `|b|²` por modo; GEC/resto con `modos.gec_flags` sobre la hora local de `pares.pos - 1` (igual que `dmdc.modes_replica`). Energía en escala del latente (z-score), no en µg/m³.
- **AE (`rl-ae-*`).** `A` de `zona/operadores.npz` (`<ventana>_s0_A`), red de `zona/redes/<ventana>_s0_c30.pt`, `z = enc(x)`. Sin `V_r` no hay Φ ni pesos por serie: no se escriben `ventanas`, `pares` ni `formas`.
- Artefactos en formato DMD (los leen las funciones actuales de `calc/familias.py` y `calc/modes.py`):
  - Koopman: `ventanas.parquet` (`ventana, k, lambda_re, lambda_im, peso_<slug>`), `pares.parquet` (`ventana, i, j, similitud` de `familias.emparejamientos`), `formas.npz` (Φ normalizado por columna, complex64, clave ventana), `energia.parquet` (`banda, modo, ventana, k, gec, resto, total, pct_gec`), `reparto.parquet` (`ventana, banda, pct`), `condicion.json` (`cond` de W por ventana, como `modes.condicion`).
  - AE: `energia.parquet`, `reparto.parquet`, `condicion.json` (latente; sin pesos por serie).
  - Se reutilizan `familias.tabla_ventanas`/`formas_npz`/`emparejamientos`, `modes.con_banda`/`energia_modo`/`reparto_ventanas`, armando el frame interno con `replica = 0` y `k` ordenado.

**4. Diagnóstico › Redes.** Tercera pestaña (`LightGBM`, `DMD`, `Redes`) en `pages/modelos/diagnostico.py`. Para `rl-khp-*` y `rl-ae-*` lee `atribucion.parquet` (avisa con el comando si falta) y muestra lo mismo que DMD: mapa salida × entrada, barras por grupo de retardo, tabla propia vs otras y reparto. Caption: «Gradientes integrados, 32 pasos, base `x = 0, c = 0` (media del train); media de 3 semillas; test (6.482 h)». `cobertura.motivo(DIAGNOSTICO)` incluye Koopman y AE si traen redes (`zona/redes/test_*.pt`); DMD/DMDc sigue igual.

**5. Dinámica › Familias y Energía.**
- Cobertura nueva por página: `FAMILIAS` (DMD/DMDc con `modos.parquet`; Koopman con precálculo; AE excluido con motivo «AE: sin V_r, sin Φ por serie») y `ENERGIA` (DMD/DMDc; Koopman; AE). Lo demás conserva sus reglas.
- Selector: en `Familias` y `Energía` de `rl-khp-*` y `rl-ae-*` no hay semilla, corte, momento ni ventana; solo grupo, campaña, y en Energía banda y modo, leídos de `energia.parquet`. `@x5` lee la carpeta de precálculo `<carpeta>@x5`. DMD/DMDc no cambia.
- `campaigns.zona_info` aprende a leer `params.h`, `params.m`, `params.entradas` del `zona/params.json` de los `rl-*` cuando faltan arriba (hoy da `h = 0`), para `Forma` y avisos.
- `Energía`: Koopman y AE muestran Energía del modo, Condición de W y Reparto por banda (y Empuje solo DMD/DMDc; en `rl-*` se omite). Caption de Koopman/AE: «Solo semilla 0; en Dinámica no se promedian semillas (el orden de modos con `|λ|` parecidos y la fase/escala de los vectores propios lo hacen poco fiable). AE: energía en el latente, sin Φ por serie (no tiene V_r); no comparable con DMD en µg/m³».
- `Familias`: Koopman igual que DMD (mapa, detalle, forma). Para AE: `Familias` no lo lista (motivo visible) y, si se abre con AE, aviso de que no aplica.

**6. Tiempo estimado (medido en Docker, 4 hilos).** Carga de `validated` + `ZonaFrame`: 77 s una vez por corrida (se comparte entre modelos). IG de 32 pasos para las 6.482 h × 3 semillas, 6 salidas (decoder recortado a 6): Koopman ~2 min por modelo; AE MLP ~3–4 min; AE Conv ~4–6 min. Dinámica de semilla 0: ~0,5 s por (ventana, semilla) → ~1 min por modelo. Por modelo con su carpeta de precálculo: `rl-khp-*` ~3–4 min; `rl-ae-mlp` ~4–5 min; `rl-ae-conv` ~5–7 min. Los 7 juntos: ~25–35 min.

**7. Pruebas.**
- Sintéticos: IG reproduce el aporte exacto de una función lineal (`w·x + v·c`, error ≤ 1e-6) y Σ aportes = `f(x) − f(base)`; caso AE con control (campaña sintética `meteo+calendario`, `m` propio, `B` y grupos de calendario); proyección `Φ = V_r·w[:64]` en un sistema lineal conocido (autovalores y forma esperados); amplitudes y energía GEC/resto coinciden con el cálculo directo; los artefactos nuevos se leen con las funciones DMD (`familias`, `modes`, `dmd_shap.aportes`) y suman 100 % por salida; script con `--forzar`, solo si falta, fuentes y avisos; cobertura y lectores de las páginas.
- `real`: precálculo presente en los 7; reconstrucción vs `predictions*.parquet` ≤ 1e-3; completitud guardada dentro de tolerancia; smoke de páginas con los 7.

**8. decisions.md.** Al cierre, el arquitecto agrega D69 con estas decisiones (método de atribución, semilla 0 en Dinámica, AE en latente, sin empuje, script).

## Risks / Trade-offs

- [IG con ReLU no es exacto en la completitud] → 32 pasos deja error medio ≤ 0,3 µg/m³ (medido); tolerancia 1 / 3 µg/m³ y el control exacto queda en el test lineal.
- [Formatos DMD con datos distintos (semilla 0, latente)] → captions en las páginas y sin selector de semilla.
- [Precálculo nuevo suma tamaño] → Φ de Koopman es 128 dims (≈ 20 MB por modelo); tope global 2 GB verificado en el tramo real.
- [Cargar `validated` pesa 77 s] → se comparte el frame entre los modelos de una misma corrida.

## Supuestos de diseño

- El decoder de todos los `rl-*` es MLP (o lineal sin bias en Koopman); el recorte a las 6 primeras salidas usa la última capa.
- `zona/params.json` de los `rl-*` trae `h`, `m`, `entradas`, `meteo`, `control` bajo `params`/arriba; `retardos_meteo` es explícito (24 en `rl-ae-mlp`/`rl-ae-conv`, 48 en `rl-ae-mlp-cal`). La dimensión del estado es `6·h + 5·m`; no se asume 984.
- `rl-ae-mlp-cal` tiene control (`B` en `operadores.npz`): su atribución reparte calendario igual que Koopman.
