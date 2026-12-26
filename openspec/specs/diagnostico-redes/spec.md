# diagnostico-redes Specification

## Purpose
TBD - created by archiving change diagnostico-redes. Update Purpose after archive.
## Requirements
### Requirement: Script de precálculo de redes

SHALL existir `scripts/precalc_redes.py` (`make precalc-redes`), local y reproducible en Docker, que calcula la atribución y la dinámica de los 7 modelos visibles `rl-*` (`rl-khp-modal`, `rl-khp-modal@x5`, `rl-khp-ridge`, `rl-khp-ridge@x5`, `rl-ae-mlp`, `rl-ae-mlp-cal`, `rl-ae-conv`) desde `zona/redes/`, `zona/operadores.npz` de AE y `data/validated/`, sin S3 ni entrenar. Cada modelo visible SHALL tener su carpeta `data/precalc/<clave>/` (`<carpeta>` o `<carpeta>@x5`; en Koopman el `@x5` fija el combo `x5_sigmoide` y la entrada sin `@x5`, `x1_sigmoide`). Cada artefacto SHALL calcularse solo si falta, escribirse de forma atómica y recalcularse con `--forzar`; `fuentes.json` SHALL guardar las huellas de las fuentes; un error en un modelo NO SHALL cortar el resto. `data/precalc/` NO SHALL pasar de 2 GB sin consultar.

#### Scenario: Corrida completa
- **GIVEN** los 7 modelos `rl-*` sin precálculo
- **WHEN** se corre `make precalc-redes`
- **THEN** cada carpeta `data/precalc/<clave>/` trae sus artefactos y `fuentes.json`

#### Scenario: Segunda corrida
- **GIVEN** el precálculo completo de un modelo
- **WHEN** se corre de nuevo sin `--forzar`
- **THEN** no recalcula nada y lo informa como ya estaba

#### Scenario: Forzar
- **GIVEN** un artefacto ya escrito
- **WHEN** se corre con `--forzar`
- **THEN** se recalcula

#### Scenario: Modelo sin redes
- **GIVEN** una clave sin `zona/redes/`
- **WHEN** se corre el script sobre los 7
- **THEN** anota el error de esa clave y los demás modelos se calculan igual

### Requirement: Atribución de redes

La atribución de `rl-khp-*` (incluido `@x5`) y `rl-ae-*` SHALL usar gradientes integrados sobre la predicción media de 24 h en µg/m³, con senda recta desde `x = 0, c = 0` (media del train de la ventana) al dato real, 32 pasos midpoint, sobre las horas usables del tramo `test`. La atribución SHALL firmarse por salida (6 series), grupo de entrada y hora, promediando las 3 semillas (IG del ensamble media); SHALL agregarse en `valor = mean_horas |atribución|` en µg/m³ y `pct` sobre el total de cada salida. Los grupos SHALL ser los de DMD: MP por serie × grupos de retardo (0-5, 6-23, 24-47, 48-71, 72-95, 96-119, 120-143 h), meteo por serie sumando sus retardos y calendario por grupo (hora, día de la semana, feriado, GEC). El artefacto `atribucion.parquet` SHALL tener las columnas de `dmd_shap.APORTES_COLUMNS` (`salida, entrada, tipo, ini, fin, retardo, valor, pct`) y `atribucion.json` el método, pasos, horas, semillas y errores de control.

#### Scenario: Porcentaje por salida
- **GIVEN** un `atribucion.parquet` de una campaña
- **WHEN** se agrupa por salida
- **THEN** `pct` suma 100 en cada salida

#### Scenario: Koopman @x5
- **GIVEN** `rl-khp-ridge@x5`
- **WHEN** se calcula su atribución
- **THEN** usa las redes del combo `x5_sigmoide` de la carpeta `@x5`

#### Scenario: AE
- **GIVEN** `rl-ae-conv`
- **WHEN** se calcula su atribución
- **THEN** la tabla trae las 6 salidas y los grupos de MP, meteo y no tiene calendario

#### Scenario: AE con calendario
- **GIVEN** `rl-ae-mlp-cal` (`entradas = ["meteo", "calendario"]`, `m = 48`, con `B`)
- **WHEN** se calcula su atribución
- **THEN** usa el estado de `6·h + 5·m` (1104), `B·c` y los grupos de calendario de su `control`

### Requirement: Controles de la atribución

El precálculo de atribución SHALL verificar dos guardias y NO SHALL escribir `atribucion.parquet` si alguna falla: (a) la predicción del ensamble en el test SHALL reproducir `predictions.parquet` (x1) o `predictions_x5.parquet` (x5) dentro de 1e-3 µg/m³; (b) la completitud `|Σ grupos + f(0, 0) − f(x)|` SHALL tener error medio ≤ 1 µg/m³ y máximo ≤ 3 µg/m³. Además, SHALL haber un test con una función lineal conocida en que la atribución reproduce el aporte exacto (`w·x`) y la suma `f(x) − f(base)` con error ≤ 1e-6 µg/m³.

#### Scenario: Control lineal
- **GIVEN** una red o función lineal `f(x, c) = w·x + v·c`
- **WHEN** se calcula la atribución con 32 pasos
- **THEN** cada aporte iguala `w_i·x_i` y `v_j·c_j`, y la suma iguala `f(x, c) − f(0, 0)` con error ≤ 1e-6

#### Scenario: Reconstrucción fallida
- **GIVEN** una red cuyo ensamble del test difiere de `predictions.parquet` en más de 1e-3 µg/m³
- **WHEN** se calcula el precálculo
- **THEN** no se escribe `atribucion.parquet` y se informa el error

#### Scenario: Completitud fuera de tolerancia
- **GIVEN** una atribución con error medio mayor a 1 µg/m³
- **WHEN** se calcula el precálculo
- **THEN** no se escribe `atribucion.parquet` y se informa el error

### Requirement: Dinámica de redes en formato DMD

Para `rl-khp-*` (cada combo por su clave) el precálculo SHALL usar solo la semilla 0 y el corte final (30), y por ventana (`2023-01`…`2025-12`, `test`) escribir en formato de precálculo DMD: `ventanas.parquet` (`ventana, k, lambda_re, lambda_im, peso_<serie>`), `pares.parquet` (`ventana, i, j, similitud`), `formas.npz` (Φ normalizado por columna, complex64), `energia.parquet` (`banda, modo, ventana, k, gec, resto, total, pct_gec`), `reparto.parquet` (`ventana, banda, pct`) y `condicion.json`. Los modos SHALL ser los del bloque lineal del estado aumentado: autovalores de `A` ordenados por `modo |λ|` descendente y ángulo, con `Im(λ) ≥ 0`, y forma en las series `Φ = V_r · w[:64]`, con peso por serie `|Φ[t, k]|²` normalizado (filas del instante `t`). Las amplitudes SHALL calcularse sobre los pares de train de cada ventana (todos, sin quitar bloques de D65), con `b = W⁻¹ z` y energía `|b|²` repartida GEC/resto por hora local como DMD. Para `rl-ae-*` SHALL escribirse solo `energia.parquet`, `reparto.parquet` y `condicion.json`, con las amplitudes en el latente (`z = enc(x)`), sin Φ ni pesos por serie. NO SHALL haber empuje del calendario ni bootstrap.

#### Scenario: Koopman en Familias
- **GIVEN** `rl-khp-modal` precalculado
- **WHEN** se abre Familias
- **THEN** las ventanas, pares y formas se leen con las funciones de DMD y muestran cadenas de modos

#### Scenario: AE solo energía
- **GIVEN** `rl-ae-mlp` precalculado
- **WHEN** se abre Energía
- **THEN** hay energía GEC/resto, reparto y condición, y no hay pesos por serie

#### Scenario: Reparto suma 100
- **GIVEN** un `reparto.parquet` de un `rl-khp-*` o `rl-ae-*`
- **WHEN** se suma por ventana
- **THEN** suma 100 %

#### Scenario: Empuje ausente
- **GIVEN** un `rl-khp-*` o `rl-ae-*`
- **WHEN** se abre Energía
- **THEN** no se ofrece empuje del calendario y el resto se muestra

### Requirement: Diagnóstico › Redes

La página Diagnóstico SHALL tener una tercera pestaña `Redes` que, para los modelos `rl-khp-*` (con `@x5`) y `rl-ae-*`, muestre lo mismo que la pestaña DMD desde `atribucion.parquet`: mapa de aporte por salida y serie de entrada, barras por grupo de retardo, tabla de serie propia frente a las otras cinco y reparto por tipo. SHALL indicar el método (gradientes integrados, 32 pasos, base `x = 0, c = 0`, media de 3 semillas, horas del test). Si falta el precálculo SHALL mostrar el comando de `scripts/precalc_redes.py` y no calcular al abrir. LightGBM y DMD SHALL conservar su comportamiento.

#### Scenario: Koopman con @x5
- **GIVEN** `rl-khp-ridge@x5` seleccionado en Diagnóstico
- **WHEN** se abre la pestaña Redes
- **THEN** muestra su atribución y la etiqueta del método

#### Scenario: AE en Redes
- **GIVEN** `rl-ae-conv` seleccionado
- **WHEN** se abre la pestaña Redes
- **THEN** muestra su atribución por salida, serie de entrada y grupo de retardo

#### Scenario: Sin precálculo
- **GIVEN** un `rl-*` sin `data/precalc/<clave>/atribucion.parquet`
- **WHEN** se abre la pestaña Redes
- **THEN** muestra un aviso con `precalc_redes.py <clave>` y no calcula

#### Scenario: DMD sin cambios
- **GIVEN** una campaña DMD
- **WHEN** se abre Diagnóstico
- **THEN** la pestaña DMD muestra su SHAP como antes

### Requirement: Dinámica › Familias y Energía con redes

Familias y Energía SHALL incluir `rl-khp-*` (con `@x5` fijo) leyendo el precálculo en formato DMD; Energía SHALL incluir además `rl-ae-*` en el latente. En estos modelos NO SHALL ofrecerse semilla, corte, momento ni ventana: solo grupo, campaña y, en Energía, banda y modo. SHALL indicarse en la página que se usa solo la semilla 0, porque promediar modos alineados por orden no es fiable (el orden cambia entre semillas con `|λ|` parecidos y los vectores propios tienen fase y escala arbitrarias). Familias NO SHALL incluir `rl-ae-*`: SHALL figurar fuera con el motivo `AE: sin V_r, sin Φ por serie` y, si se abre con AE, avisar que no aplica. Energía con `rl-ae-*` SHALL avisar que la energía es en el latente, sin Φ por serie y no comparable con DMD en µg/m³. Si falta el precálculo SHALL mostrar el comando de `scripts/precalc_redes.py` y no calcular.

#### Scenario: Familias con Koopman
- **GIVEN** `rl-khp-ridge` precalculado
- **WHEN** se abre Familias
- **THEN** se muestra el mapa de familias y la forma de Φ, con aviso de semilla 0

#### Scenario: Familias con AE
- **GIVEN** `rl-ae-mlp`
- **WHEN** se abre Familias
- **THEN** figura fuera con `AE: sin V_r, sin Φ por serie` y no se grafica

#### Scenario: Energía con Koopman
- **GIVEN** `rl-khp-modal@x5` precalculado
- **WHEN** se abre Energía
- **THEN** muestra energía GEC/resto, condición y reparto del combo `x5_sigmoide`, sin empuje

#### Scenario: Energía con AE
- **GIVEN** `rl-ae-mlp` precalculado
- **WHEN** se abre Energía
- **THEN** muestra energía en el latente con el aviso de que no tiene Φ por serie

#### Scenario: Sin precálculo de redes
- **GIVEN** un `rl-*` sin `data/precalc/<clave>/`
- **WHEN** se abre Familias o Energía
- **THEN** muestra un aviso con `precalc_redes.py <clave>` y no calcula
