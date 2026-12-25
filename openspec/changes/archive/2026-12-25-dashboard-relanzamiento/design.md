## Context

D66 dejó 5 campañas `rl-*` (3 AE y 2 Koopman HP, con `@x5`) y D67 les sumó las salidas calibradas offline (`@v0`, `@v241`, `@x5v0`, `@x5v241`, `zona/calibracion_v0.json`, `calibracion_v241.json`) y 10 DMD/DMDc. El dashboard aún trabaja sobre carpetas de `data/training/` (≈80), con las reglas de `dashboard-koopman-calibracion` (P5, filtro `Calibrados`, roles `cal-*`/`calep-*`). Este change es solo dashboard, local: no entrena, no toca S3 ni las salidas de los jobs (D66, D67).

Decisiones copiadas de `decisions.md`:
- D66: las campañas existentes quedan intactas en `data/training`; salen del dashboard "en un change posterior" (este). `@x5` cuenta como modelo aparte. Los bloques de D65 se apartan sin calibrar. Salidas `hp_*` (`hp_curvas`, `hp_reconstruccion`, `hp_linealidad`, `hp_corte`, `hp_modos`) y `operadores.npz` en AE.
- D67: V0 y V2+V4+V1 sobre el ensamble y el corte final, un juego por (ventana, serie). `@v241` de D67 no es comparable con los de `cal-*`. ρ de las 10 DMD/DMDc en `rho-dmd-offline.parquet`. Un reimport no borra lo calibrado.
- D24: descartes (campaña o run) siguen mandando.

Elecciones del operador (2026-12-22): lista de visibles versionada; entrada propia y selector por modelo; Resumen con cifras ampliadas y Δ con IC, sin veredicto D65; radio `Horas` se mantiene, abre en comunes; los `rl-ae-*` entran en Dinámica.

## Goals / Non-Goals

**Goals:** 20 modelos visibles con una sola entrada y selector de calibración; Calibración, Dinámica y AE sobre ellos; los 7 arreglos de la revisión; precálculo solo de lo que falte.

**Non-Goals:** entrenar, calibrar, elegir modelo, log1p, G2, `@bc`, campañas viejas (quedan ocultas, no se borran ni se mantienen vistas).

## Decisions

**1. Lista de visibles.** `config/dashboard-modelos.json`: `{"visibles": [...], "sin_selector": [...]}`, nombres por `campaign.json.nombre` (`rl-khp-modal@x5` para `@x5`). Un módulo puro `calc/visibles.py` lo carga y resuelve cada nombre a la carpeta más nueva no descartada (misma regla que `_campanas_por_nombre` de `calc/calibracion.py`, que se mueve ahí). Entrega `Modelo(id, nombre, carpeta, x5, con_selector, familia)`, con `familia` según `campaign.json.modelo`: `ae_dmd` → AE, `koopman_hp` → Koopman, `dmd` → DMD, `dmd_entradas` → DMDc, otro → Referencias (en el archivo inicial: AE 3, Koopman 4, DMD 2, DMDc 8, Referencias 3). Los 14 con selector son los visibles que no están en `sin_selector`. Alternativas descartadas: lista de ocultas (hay que nombrar ~60 y lo nuevo aparece solo) y archivo en `data/` (no se versiona).

**2. Selector → campaña con sufijo.** El selector de calibración se traduce a `<carpeta>[@sufijo]` con la tabla: sin calibrar `""` / `x5`; V0 `v0` / `x5v0`; V2+V4+V1 `v241` / `x5v241`. Las páginas de Modelos siguen recibiendo `Seleccion(campanas, base)` con esos nombres; `compare.ALTERNAS` y `models.py` ya los leen. Solo se reemplazan `models_sidebar`, etiquetas y cobertura. `campaigns.listar` y `listar_dmd` quedan (los usa `scripts/precalc_dmd.py`).

**3. Memoria.** Las claves de sesión (grupo, modelos, calibración por modelo) sobreviven al cambio de página, como `MEMORIA_*` hoy. Los grupos son las familias (AE, Koopman, DMD, DMDc, Referencias), sin fecha: con una carpeta por nombre no hay grupos repetidos. La calibración elegida va en la etiqueta de cada modelo (`rl-khp-modal · V2+V4+V1`), en tablas y gráficos. Se borran `Calibrados`, `CALIBRADOS`, `filtrar_calibrados`, las notas Koopman búsqueda / AE `v241` y las reglas P5 (`MOTIVO_CONTROL`, `MOTIVO_ALTERNA*`).

**4. Cobertura por página.** `cobertura.motivo` pasa a recibir un `Modelo`: Modelos, todos; Resumen/Energía/Familias de Dinámica, `modos.parquet` (solo DMD/DMDc); Espectro y Estabilidad, `modos.parquet`, `hp_modos.parquet` u `operadores.npz` de AE; Linealidad, `hp_linealidad.parquet` o `rho-dmd-offline.parquet`; AE, `hp_curvas.json`. Dinámica no lleva selector de calibración (la dinámica no depende de ella). En Dinámica y AE `@x5` es el combo `x5_sigmoide` de la misma campaña, sin selector de combo.

**5. Calibración.** `calc/calibracion.py` se reescribe por (modelo, versión). Las cifras (`rmse_pond`, F1, `fn`, `fp`, `rmse`, `sesgo`, `sesgo_picos`, `recall`, `precision`, valid y test) salen de `compare` en horas comunes de las tres versiones, igual que `scripts/calibracion_offline.py`, así coinciden con `calibracion-offline.parquet`. El Δ con IC reutiliza `calibracion_analisis` (`estadisticas_semanas`, `bootstrap_diferencia`, semilla 0, 1000 réplicas). Se retiran los roles, G2 y el veredicto D65. Coeficientes, Bloques y Series leen `zona/calibracion_v0.json`, `calibracion_v241.json` y `bloques.json`; los controles (ventana, serie, semilla/combo si hay más de uno) van dentro del bloque de cada modelo, con claves por modelo. DMD/DMDc no traen `bloques.json`: "no aplica".

**6. Dinámica.** Los autovalores de la `A` de AE (`operadores.npz`, claves `<ventana>_s<semilla>_A`) se arman en el formato de `hp_modos` (`r`, `theta`) y pasan por `hp_modos.preparar`; así Espectro y Estabilidad no suman otra ruta. Corte final por defecto: el mayor `corte` y su `momento` (en Koopman, 30; el `0`/`inicio` queda elegible). Linealidad grafica `Σ quieto / Σ den_lin`. ρ de DMD: `√(Σ num / Σ quieto)` desde `rho-dmd-offline.parquet` por `version`.

**7. AE.** Lectores nuevos en `calc/ae.py` para `hp_reconstruccion.parquet` (corte final y ensamble `semilla -1` por defecto; filtra combo en `@x5`), `hp_curvas.json` (`historial`: Koopman trae la época 0 y `curva_pre`; AE, épocas 1..30 sin época 0) y `configs.json` (`elegida`, `configs`, `sin_eleccion`). Se eliminan los lectores del formato viejo (`reconstruccion.parquet`, `entrenamiento.json`, `curvas.json`) y sus tests: las campañas viejas quedan ocultas. Reconstrucción abre con todas las campañas del grupo.

**8. Precálculo.** Las 10 DMD/DMDc ya tienen `data/precalc/<campaña>/` (10 a 12 archivos). Tramo 1 comprueba que cada una trae los `ARTEFACTOS` de `calc/precalc.py` (el SHAP y el empuje faltan a propósito en log1p y sin calendario). Solo si falta uno, `make precalc-dmd` (local, solo agrega). `rl-ae-*` y `rl-khp-*` no usan precálculo: leen `hp_modos`, `operadores.npz` y `hp_linealidad`, con `st.cache_data`.

**9. Pruebas.** Cada página con datos sintéticos (`make test`); un test `real` por sección que carga los 20 (Modelos, Calibración, Dinámica, AE). Sin cambios en `decisions.md` durante el change; el arquitecto agrega D68 al cierre (lista de visibles, selector, qué sale del dashboard).

**Supuesto de etiquetas (operador, 2026-12-22):** el grupo es la familia y no lleva fecha ni calibración; la calibración elegida va en la etiqueta de cada modelo, en tablas y gráficos (`<nombre>[@x5] · <calibración>`; sin selector, solo el nombre).

## Risks / Trade-offs

- [Cifras de Calibración distintas a la tabla offline] → se calculan con `compare` igual que la tabla; test `real` contra `calibracion-offline.parquet` (±0,01).
- [Borrar los lectores del formato viejo rompe campañas que el operador vuelva a mostrar] → quedan en "Fuera de esta sección" con motivo, sin excepción.
- [Cargar 20 modelos con 3 versiones pesa] → carga por modelo elegido y `st.cache_data`; los defaults abren con pocos.
- [Calibración rehecha toca mucho código y tests] → dos tramos (Resumen; Coeficientes, Bloques y Series).
- [Un tramo se alarga] → el arquitecto lo vuelve a cortar.
