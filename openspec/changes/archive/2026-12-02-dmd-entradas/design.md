## Context

009 dejó el circuito multiserie (run `zona`, un job por campaña, modos, bootstrap, `compare`). Este change agrega un modelo hermano, `dmd_entradas`, que reutiliza ese circuito y las funciones de `dmd.py` sin tocar el `dmd` de 009 (D28–D31 siguen vigentes).

Cambios a `decisions.md` (ya agregados): D38 (modelo y búsqueda), D39 (comparación) y D42 (2026-12-01: 5 series fijas de meteo e imputación con vecina, que ajusta D38 y D39); el plan §8 suma este change como 11. Al cerrar, el arquitecto suma los `HALLAZGO:` de las notas.

## Goals / Non-Goals

**Goals:** medir si la meteo en el estado y el calendario como control mejoran al DMD, por horas comunes (D23) y con la clasificación del `ICAP_zona` (D32); separar el efecto de las entradas del efecto del espacio nuevo con una campaña de control.

**Non-Goals:** lo de "Fuera de alcance" de `proposal.md`. Sin dependencias nuevas (NumPy).

## Decisions

### 1. Módulos
- `features/build.py`: se factoriza `calendar_features(index, holiday_dates)` (hoy dentro de `_station_base`). Devuelve las mismas columnas y valores; LightGBM no cambia (test de regresión de igualdad).
- `train/entradas.py`: las 5 series fijas de meteo (`SERIES_METEO`, D42) y la matriz de control `c`. `series_meteo(frames)` (regla B, 9 series) se mantiene sin cambios: la usa la página Meteo del dashboard; el modelo no.
- `features/imputacion.py` (de `explora-meteo`): `imputar_meteo` con `metodos` forzado a `vecina` y un parámetro nuevo `causal` (apagado por defecto; ver 2). Sin él el comportamiento no cambia.
- `zona_frame.py`: `ZonaFrame` suma `meteo_ancho`, `meteo`, `meteo_observado` y `calendario` (opcionales); `Ventana` suma la meteo imputada en z-score y `c` en z-score. `from_validated` recibe `series_meteo` (`"fijas"` por defecto, `"regla_b"` para el dashboard).
- `train/dmdc.py`: pares, ajuste, rollout, búsqueda y `model`. Importa funciones de `dmd.py` (que no importa `config`); `zona_frame` se importa dentro de la función, como en `dmd.model`.
- `config.py`: `ZONE_MODELS["dmd_entradas"]` y validación de `params`. `zona.py` y `modos.py` no cambian de contrato.

### 2. Meteo en el estado
- Fuente: columnas `pres`, `temp` y `wspd` de la serie SINCA de cada estación (no Open-Meteo). Sin `blh` (H4).
- **Series fijas (D42)**, en este orden: Ñielol `pres`, Ñielol `temp`, Las Encinas `temp`, Las Encinas `wspd`, Padre Las Casas II `wspd`. Constante `SERIES_METEO` en `entradas.py`, sin cálculo de cobertura ni reglas; igual para las 37 ventanas. Va en `zona/params.json`. La regla B (D19) ya no decide la meteo del DMDc.
- Estado `x_t = [MP 6×h ; meteo 5×24]`: primero el bloque de MP (instante `t` primero, como en 009) y después la meteo con sus 24 retardos (`t`, …, `t−23`). Dimensión `6h + 120` (h = 96: 696; h = 72: 552; h = 48: 408). La meteo es del sistema completo (las 5 series entran en el estado de las 6).
- **Imputación (D42).** `ZonaFrame.meteo_ancho` guarda, sin interpolar, las 9 series `pres`, `temp` y `wspd` de las 3 estaciones (las 5 del estado y las otras 4, que solo sirven de vecinas). Por ventana, `ventana_data` corre `imputar_meteo(meteo_ancho, fit=<rango del train de la ventana>, metodos={"pres": "vecina", "temp": "vecina", "wspd": "vecina"}, causal=True)`, toma las 5 columnas y rellena lo que quede en NaN con el último valor disponible de la propia serie, observado o imputado por la vecina (`ffill(limit=4)` sobre la serie ya imputada: hasta 4 h consecutivas después de ese valor; sin valor previo queda en NaN). Solo vecina (sin perfil ni rocío) y sin `interpolate_gaps` en la meteo; MP sigue con D28. El ffill es un paso aparte: la vecina sigue usando solo valores observados de las otras estaciones. Efecto: un hueco con vecina hasta el tope de 720 h llega a 724 h.
- **Modo `causal` de `imputar_meteo` (D42, ajuste 2026-12-01).** Parámetro nuevo, apagado por defecto (con él apagado el módulo, el dashboard y sus tests no cambian). Encendido y solo para el método `vecina`: cada hora faltante de la serie se imputa si alguna de sus (hasta 2) vecinas elegidas tiene dato observado en esa hora, **sin exigir que el hueco cierre** ni que tenga borde a ambos lados (vale también el hueco abierto al final de los datos y el inicial desde el primer instante de la grilla) y **sin largo mínimo** (desde la primera hora del hueco). Tope: se imputa la hora `t` si `t` − inicio del hueco + 1 ≤ 720 (`max_horas_vecina`); las horas siguientes del mismo hueco quedan sin imputar. El inicio del hueco es la primera hora faltante de la serie propia (con valores observados, sin contar lo imputado). El valor de `t` depende solo de la vecina en `t` y de los ajustes del `fit`; nunca de datos posteriores a `t`. Garantía comprobable: imputar con los datos truncados en `t` da lo mismo hasta `t` que imputar con todos, dado el mismo `fit`.
- **Sin resto no causal en la meteo:** con la vecina causal y el ffill, ningún valor de meteo en `t` usa datos posteriores a `t` (la garantía de truncar vale para toda la meteo de la ventana, dado el mismo `fit`). Lo no causal que queda es la interpolación de MP (D28), que no cambia. Se anota en `EXPERIMENT-LOG`. Una imputación por ventana, reutilizada por la búsqueda, el repaso y el bootstrap (caché por nombre de ventana; son 37, no 37 × 27).
- Z-score por ventana con los valores **observados** (no imputados) del `train` (desviación 0 → 1); los imputados se normalizan con esa media y desviación. `meteo_observado` marca las horas observadas antes de imputar. La regla estricta de D28 (fila `t` observada) vale solo para las 6 filas de MP; la meteo puede ir imputada o con ffill en cualquier posición.
- La página Meteo del dashboard sigue con las 9 series de la regla B (exploración): `load_meteo_zona` pide `series_meteo="regla_b"` y su resultado no cambia.
- La predicción toma solo las 6 filas de MP en `t`: `C = V_r[:6]`, igual que 009, así que `modos.py` calcula pesos por serie sin cambios.

### 3. Calendario como control
- `c_t` = `fourier_daily_sin/cos` (la "hora"), `dow_sin/cos`, `is_holiday`, `gec_window`: las mismas columnas de LightGBM, de la función factorizada. Seis columnas, conocidas a futuro.
- Se calcula sobre la grilla más 23 h al final, de forma analítica a partir del timestamp y de los feriados; así `c_{t+j}` existe para toda fila con target.
- Z-score por ventana: media y desviación de las horas del `train` (desviación 0 → 1). Se guardan en `operadores.npz`.
- **Supuesto (anotado a pedido del operador):** `fourier_daily` se mide en UTC y el horario local de la zona cambia 1 h dos veces al año, así que el seno/coseno de la hora se corre 1 h respecto del reloj local en esos meses. Se deja igual que LightGBM para que la comparación sea pareja. `dow`, feriado y GEC usan la fecha local.

### 4. Ajuste (DMDc con ridge conjunto)
- Pares `(x_t, c_t, x_{t+1})` del `train` con ambos estados finitos y `t+1` dentro del `train` (corte de 24 h, D15). Con pesos, `w` = máximo de los `w` de D17 de las 6 series de MP en `t+1` (D29; la meteo no pesa); se escalan las filas por `√w`.
- Una SVD de `X1` por (ventana, `h`), compartida por todos los `r` y ε. Base `V_r` (`D×r`, columnas de `Vt`, como en 009). Coordenadas reducidas `x̃ = V_rᵀ x`.
- Para cada `r` y ε se resuelve, con `Ω = [X̃1 | C]` (pares por filas), `Gᵀ = (ΩᵀΩ + λI)⁻¹ Ωᵀ X̃2` con `λ = ε·σ₁²` (σ₁ = mayor valor singular de `X1` ponderado, el mismo ε de D29). Un solo λ para `[Ã B̃]` juntos: `x̃_{t+1} = Ã x̃_t + B̃ c_t`.
- Sin calendario no hay `B̃` y `Ã` es el ridge de 009 (regresión: mismo `K̃` que `dmd.operator` con ese ε). Sin entradas la campaña es el DMD de 009 con el espacio nuevo (control).
- Sin `exacto` ni `recorte`: solo ridge, como pidió el operador. Un |λ| > 1 en la elegida se anota como `HALLAZGO:`.

### 5. Rollout
La predicción de `t` promedia `y(t+1…t+24)`. El paso 1 usa `c_t` y los pasos 2 a 24 usan `c_{t+1…t+23}`. Con `S_m = Σ_{i<m} Ã^i`, el z-score predicho de las 6 series es `V_r[:6]·(P x̃_t + Σ_{j=0}^{23} Q_j c_{t+j})` con `P = (1/24) Σ_{k=1}^{24} Ã^k` y `Q_j = (1/24)·S_{24−j}·B̃`. Se precalculan `P` y las 24 matrices `Q_j` por configuración y ventana. Se desnormaliza con la media y desviación de MP de la ventana. Sin calendario no hay `Q_j`.

### 6. Búsqueda y selección
27 configuraciones por campaña, en orden fijo `h` {48, 72, 96} × `r` {64, 128, 256} × ridge {`ridge-1e-2`, `ridge-1e-3`, `ridge-1e-4`}; `r` con tope en la dimensión del estado. Selección común por `rmse_pond` medio de las 6 series × 36 valid, puntuado en las filas comunes de las 27 de cada ventana (como en 009). El espacio de 48 de D29 queda solo para `dmd`. Si la elegida cae en el borde (`h` 48 o 96, `r` 64 o 256) se anota como `HALLAZGO:` sin ampliar.

### 7. Salidas
- Las mismas de 009. `modos.parquet` usa `familia = dmd` (los modos son de `Ã`, que sigue siendo DMD), así que los filtros del dashboard no cambian.
- `operadores.npz`, por ventana: `_K` (= `Ã`), `_U` (= `V_r`, `D×r`), `_media`, `_desv` y, con calendario, `_B` (= `B̃`, `r×6`), `_cmedia` y `_cdesv`.
- `zona/params.json` suma `entradas`, `dim_estado` (`D`), `meteo` (las 5 series), `imputacion` (`{"metodo": "vecina", "fit": "train de cada ventana"}` con meteo) y `control` (columnas de `c`). Las campañas de 009 no traen `entradas`: se leen como sin entradas.
- Bootstrap (D31): igual, con `c` en los pares; solo con la configuración elegida y en 2023-01, 2025-01 y test.

### 8. Config y campañas
- `params`: `entradas` (lista ⊂ {`meteo`, `calendario`}, sin repetidos; `[]` es el control), `pesos`, `seed`, `n_boot`, `boot_seed`. El error nombra el campo. Run `zona`, `ml.m5.2xlarge`, on-demand.
- Seis JSON en `campaigns/`: `dmd-base-sin-pesos`, `dmd-meteo-sin-pesos`, `dmd-meteo-con-pesos`, `dmd-cal-sin-pesos`, `dmd-cal-con-pesos`, `dmd-meteo-cal-sin-pesos` (≤ 26 caracteres; con el sufijo de D18, ≤ 37 de los 40). `max_runtime_s` = estimado del job completo × 3 (a múltiplo de 600, mínimo 3600), extrapolado de un smoke reducido de `meteo+calendario` (el job completo no corre en local) que incluye el tiempo de las 37 imputaciones (D42); se midió de nuevo en el Tramo 3c con las 5 series (el valor del smoke de 9 series, 6600, queda descartado); el tiempo real sale de la primera campaña en AWS.
- Sin cambios de Terraform: `sinca-<campaña>-zona` entra en `sinca-*`.

### 9. Guardia del dashboard
`listar_dmd` lee `zona/params.json` de cada campaña y omite las que tengan `meteo` en `entradas`. Sin `entradas`, sin archivo o ilegible, la campaña se mantiene. Afecta a las páginas DMD y a Diagnóstico → DMD (ambas usan `listar_dmd`); Modelos no cambia. Las campañas solo con calendario sí aparecen: su estado es de 6·h y `B` se ignora. Es la única edición al dashboard; no adapta nada.

### 10. Medición y guardia de filas
Antes de la búsqueda se mide en `data/`, para `h` = 48, 72 y 96 con y sin meteo: % de pares de ajuste con ambos estados finitos (total, 2024-2025 y test) y % de horas con predicción posible bajo la regla estricta. **Guardia:** si con `h = 96` y meteo los pares de 2024-01 → 2025-12-31 00:00 bajan de 60 %, el implementador se detiene (caso 2) y consulta. Primera medición (9 series sin imputar): 68,0 % con `h = 96` (76,0 % solo MP), test 39 %. **Se repite en el Tramo 3c** con las 5 series e imputación, usando como `fit` el `train` del test para todo el historial (es exacto en 2024-2025 y en test; en el resto del historial es una aproximación, y se anota así). Referencia de explora-meteo (8 series sin Ñielol `rhum`, imputación con `fit` de todo el historial, con MP): test 87,0 % con `h = 96`.

### 11. Comparación
`compare.py` con 9 campañas: persistencia, LightGBM B, `dmd-sin-pesos-20261129-0125` y las 6 nuevas; horas comunes de las 9 (D23) y `rmse_pond`, `ICAP_zona` y clasificación (D32). Como las comunes de 9 se achican, se reporta además la comparación de cada campaña nueva contra el control y contra 009 en sus horas comunes de a pares. Sin cambios esperados en `compare.py`: un test con 9 campañas sintéticas lo confirma.

## Risks / Trade-offs

- [Filas perdidas por meteo] Con 24 h × 5 series finitas (ya imputadas), el estado pierde menos filas que con las 9 sin imputar, pero las comunes igual bajan. → Medición y guardia del Tramo 3c (decisión 10); la conclusión informa cuántas quedan.
- [Imputación por ventana] 37 imputaciones sobre toda la grilla suman tiempo al job y al `ZonaFrame`. → Caché por ventana; el costo entra en `max_runtime_s` (3c.2).
- [Lectura de la meteo imputada] Los valores imputados con la vecina son más suaves que los observados y pueden dar al DMDc una señal más limpia en los huecos. → Se anota; la comparación con el control sigue siendo la referencia.
- [Atribución] El espacio nuevo (`h` 96, `r` 256, solo ridge) difiere del de 009. → La campaña `dmd-base-sin-pesos` aísla el efecto de las entradas.
- [Tiempo y memoria] Estado de hasta 696 filas y 300 refits de bootstrap; `operadores.npz` crece (V_r de 696×256 por ventana, orden de decenas de MB por campaña). → un smoke reducido (2 ventanas, 1 configuración, `h` 96 y `r` 256, `n_boot` 2) valida salidas y mide el costo por SVD y ajuste para extrapolar `max_runtime_s`; el tiempo real sale de 5.2.
- [Cuota de SageMaker] Seis jobs `ml.m5.2xlarge` a la vez pueden pasar la cuota. → Lanzamiento `[OPERADOR]`: primero `meteo+calendario` (el más pesado) y después de a dos si hace falta.
- [Estabilidad] Sin `recorte`, la elegida puede tener |λ| > 1. → `HALLAZGO:` si pasa; el ridge más fuerte está en el espacio.
- [Dashboard] Las campañas con meteo no se ven en DMD. → Guardia (decisión 9); la lectura de modos con meteo queda para un change posterior.

## Migration Plan

Orden: entradas y medición → DMDc → búsqueda y salidas (con `train-smoke`) → **reajuste a 5 series e imputación causal (Tramo 3b) y su medición (Tramo 3c)** → circuito, guardia y campañas → imagen y AWS. Nada de lo existente cambia de resultado: LightGBM y el `dmd` de 009 conservan sus cifras (regresión).

## Open Questions

Ninguna.
