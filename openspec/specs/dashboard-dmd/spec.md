# dashboard-dmd Specification

## Purpose
TBD - created by archiving change dashboard-dmd. Update Purpose after archive.
## Requirements
### Requirement: Selector y filtros de DMD

La barra lateral de Dinámica SHALL ofrecer una sola campaña a la vez, tomada de los modelos visibles del dashboard (lista de `config/dashboard-modelos.json`; Dinámica no ofrece selector de calibración) que tengan `zona/modos.parquet`, `zona/hp_modos.parquet` o, en los `rl-ae-*`, `zona/operadores.npz`. `@x5` SHALL ser una entrada propia: la misma campaña con el combo `x5_sigmoide`. NO SHALL omitir campañas por sus entradas: las campañas con meteo, con calendario, sin entradas y las de 009 SHALL aparecer. `entradas`, `h` y `dim_estado` SHALL leerse de `zona/params.json`; sin `entradas` la campaña se trata como 009 (`dim_estado` = 6·h) y con el archivo ausente o ilegible SHALL mantenerse. La misma regla SHALL aplicar a Diagnóstico → DMD (con `zona/operadores.npz`). SHALL ofrecer la banda (diario, semidiario, lento) y el modo de esa banda (defecto 1). SHALL ofrecer familia y semilla solo si `modos.parquet` trae más de un valor. Con `hp_modos.parquet` NO SHALL ofrecer familia y SÍ semilla, corte y momento, estos dos últimos solo si traen más de un valor; Espectro y Estabilidad SHALL abrir en el corte final (el mayor) y su momento, no en `Corte 0 / inicio`. Con `operadores.npz` de AE NO SHALL ofrecer familia, corte ni momento y SÍ semilla. Espectro SHALL ofrecer además la ventana. Las claves SHALL ser fijas para que persistan entre páginas y distintas entre DMD y Koopman HP. Sin campañas aplicables SHALL mostrar un aviso. Solo lectura.

#### Scenario: Campaña sin modos
- **GIVEN** una campaña LightGBM sin `zona/modos.parquet` ni `zona/hp_modos.parquet`
- **WHEN** se arma el selector
- **THEN** no aparece

#### Scenario: Familia única
- **GIVEN** un `modos.parquet` con `familia = dmd` y `semilla = 0` en todas las filas
- **WHEN** se arman los filtros
- **THEN** no se muestran familia ni semilla

#### Scenario: Familia múltiple
- **GIVEN** un `modos.parquet` con dos valores de `familia`
- **WHEN** se arman los filtros
- **THEN** se muestra el filtro de familia

#### Scenario: Campaña con meteo
- **GIVEN** una campaña con `zona/modos.parquet` y `entradas = ["meteo"]` en `zona/params.json`
- **WHEN** se arma el selector de Dinámica o el de Diagnóstico → DMD
- **THEN** aparece, con sus `entradas`, `h` y `dim_estado` de `params.json`

#### Scenario: Solo calendario o sin entradas
- **GIVEN** una campaña con `entradas = ["calendario"]` o `entradas = []`
- **WHEN** se arma el selector
- **THEN** aparece

#### Scenario: Campaña de 009
- **GIVEN** una campaña cuyo `zona/params.json` no trae `entradas`
- **WHEN** se arma el selector
- **THEN** aparece, con `entradas` vacías y `dim_estado` = 6·h

#### Scenario: Params ilegible
- **GIVEN** una campaña con `zona/params.json` ilegible
- **WHEN** se arma el selector
- **THEN** aparece y se trata como sin entradas

#### Scenario: Koopman HP con tres semillas
- **GIVEN** una campaña `koopman_hp` con `hp_modos.parquet` de 3 semillas y dos cortes
- **WHEN** se arma el selector de Espectro
- **THEN** se ofrecen semilla, corte y momento, y no se ofrece familia

#### Scenario: Corte único
- **GIVEN** un `hp_modos.parquet` con un solo corte
- **WHEN** se arma el selector
- **THEN** no se ofrece el filtro de corte

#### Scenario: Apertura en el corte final
- **GIVEN** un `hp_modos.parquet` con cortes 0, 10, 20 y 30
- **WHEN** se abre Espectro o Estabilidad por primera vez
- **THEN** el corte elegido es 30 y su momento es `30`

#### Scenario: Koopman `@x5`
- **GIVEN** `rl-khp-ridge@x5`
- **WHEN** se arma el selector de Espectro
- **THEN** los modos son los del combo `x5_sigmoide` y no se ofrece elegir combo

### Requirement: Bandas y modo elegido
Cada modo SHALL asignarse a una banda por el período `2π/|ángulo de λ|` (Im ≥ 0): diario 22–26 h, semidiario 11–13 h, lento > 72 h o λ real; el resto SHALL ir a "otras". Los modos de una banda en una ventana SHALL ordenarse por |λ| descendente y el filtro elige uno (defecto 1). El número SHALL ser un orden y no una identidad: no se empareja entre ventanas ni réplicas. Todo modo con |λ| > 1 SHALL marcarse siempre. Una ventana sin modos en la banda SHALL quedar vacía, sin error.

#### Scenario: Bordes de banda
- **GIVEN** modos con período 21.9, 22, 26, 26.1, 11, 13 y 72.1 h y un λ real positivo
- **WHEN** se asignan las bandas
- **THEN** 22 y 26 son diario, 11 y 13 son semidiario, 72.1 y el real son lento, y 21.9 y 26.1 son otras

#### Scenario: Orden en la banda
- **GIVEN** tres modos diarios con |λ| 0.90, 0.99 y 0.95
- **WHEN** se elige el modo 1, 2 y 3
- **THEN** corresponden a 0.99, 0.95 y 0.90

#### Scenario: Inestable
- **GIVEN** un modo con |λ| = 1.01
- **WHEN** se grafica
- **THEN** aparece marcado en cualquier banda y ventana

### Requirement: Resumen de DMD
Resumen SHALL mostrar una tabla con las campañas elegidas en columnas (esta página compara) y un selector de qué campañas comparar (clave fija, defecto: todas las aptas; sin ninguna, un aviso). Las cifras SHALL ser las de la ventana `test` (el modelo final), sin medianas ni promedios entre ventanas. Filas: entradas (`ninguna`, `meteo`, `calendario` o `meteo + calendario`), `h`, `dim_estado`, configuración elegida (`h`, `r`, control, con o sin pesos), modo 1 diario (|λ|, vida media y período), número de modos diarios, número de modos con |λ| > 1, número de condición de la matriz de modos y energía GEC/resto. Además SHALL mostrar el rango mín–máx de |λ| del modo 1 diario en las 36 ventanas valid, como referencia de estabilidad.

#### Scenario: Dos campañas
- **GIVEN** las campañas `dmd-sin-pesos` y `dmd-con-pesos`
- **WHEN** se abre Resumen
- **THEN** hay una columna por campaña y sus filas se calculan con `modos.parquet`, `modos_temporada.parquet`, `configs.json` y `operadores.npz`, con las cifras de la ventana `test`

#### Scenario: Rango en valid
- **GIVEN** el modo 1 diario con |λ| 0.90, 0.99 y 0.95 en tres ventanas valid y 0.97 en el test
- **WHEN** se abre Resumen
- **THEN** |λ| vale 0.97 y el rango mín–máx vale 0.90–0.99

#### Scenario: Filas de entradas
- **GIVEN** una campaña 009, una con `entradas = ["meteo", "calendario"]` y `h = 48`, `dim_estado = 408`
- **WHEN** se abre Resumen
- **THEN** la primera muestra `ninguna` y `dim_estado` = 6·h; la segunda, `meteo + calendario`, `h` = 48 y `dim_estado` = 408

#### Scenario: Selector de campañas
- **GIVEN** 8 campañas aptas
- **WHEN** se dejan solo 3 en el selector
- **THEN** la tabla tiene 3 columnas; sin ninguna, se muestra un aviso

### Requirement: Espectro

Espectro SHALL graficar los λ de la ventana elegida en el plano complejo con el círculo unitario, color por banda y los λ con |λ| > 1 marcados. En `2023-01`, `2025-01` y `test` SHALL mostrar en gris los λ de las réplicas del bootstrap (`replica ≥ 1`) cuando la fuente sea `modos.parquet`. Con `hp_modos.parquet` SHALL graficar λ = r·e^{iθ} de la semilla, corte y momento elegidos, solo con θ ≥ 0, y NO SHALL mostrar bootstrap. En ambos casos, si el modo no trae columnas `peso_<slug>`, SHALL avisar que no hay peso por serie.

#### Scenario: Con bootstrap
- **WHEN** se elige la ventana `test` de una campaña DMD
- **THEN** se ven los λ de las 100 réplicas en gris y los del ajuste original por banda

#### Scenario: Sin bootstrap
- **WHEN** se elige la ventana `2023-02` de una campaña DMD
- **THEN** se ven solo los λ del ajuste original

#### Scenario: Koopman HP
- **GIVEN** una campaña con `hp_modos.parquet`
- **WHEN** se abre Espectro en la ventana `test`
- **THEN** se ven sus λ por banda, sin réplicas, y el aviso de que no hay peso por serie

### Requirement: Estabilidad

Estabilidad SHALL graficar, por ventana, |λ| y el período del modo elegido de la banda. Con `modos.parquet`, en `2023-01`, `2025-01` y `test` SHALL agregar p5–p95 del bootstrap, aplicando la misma regla de banda y el mismo k a cada réplica; una réplica sin ese modo se omite y la página muestra el n usado. Con `hp_modos.parquet` SHALL graficar además la vida media `ln(0,5)/ln(r)` del modo elegido por ventana, sin bootstrap y sin comparación de forma Φ, avisando que la forma por serie no aplica. Un `r ≥ 1` SHALL dejar la vida media en vacío.

#### Scenario: Banda de bootstrap
- **GIVEN** réplicas con |λ| del modo 1 diario conocidos
- **WHEN** se calcula la banda
- **THEN** p5 y p95 salen de las réplicas que tienen ese modo y el n es su cantidad

#### Scenario: Koopman HP
- **GIVEN** una campaña con `hp_modos.parquet` y semilla, corte y momento elegidos
- **WHEN** se abre Estabilidad
- **THEN** se ven |λ|, período y vida media por ventana, sin barras de bootstrap ni bloque de Φ

### Requirement: Familias de modos

La página Familias SHALL seguir cada modo entre ventanas por su forma Φ: en DMD/DMDc, `Φ = U_r·W` de `eig(K)` (`operadores.npz`, alineada con `ordered_indices`, solo Im ≥ 0, cada columna a norma 1) y Φ SHALL ser la del estado completo (incluida la meteo si la hay); en `rl-khp-*`, `Φ = V_r·W[:64]` de `eig(A)` (las 64 primeras coordenadas de cada autovector son el bloque `V_rᵀ x` del estado aumentado y `V_r` las proyecta a las series; semilla 0 y corte final, desde el precálculo de redes). NO SHALL usarse el orden por |λ|. Entre ventanas consecutivas (2023-01 … 2025-12, `test`) SHALL calcular la similitud `|⟨Φa,Φb⟩|` de todos contra todos y emparejar 1 a 1 maximizando la similitud (`linear_sum_assignment`); un par con similitud ≥ umbral SHALL continuar la familia y uno bajo el umbral SHALL empezar otra. La persistencia de una familia SHALL ser su nº de ventanas. Filtros: campaña (barra lateral), umbral 0,8 / 0,9 / 0,95 (defecto 0,9), persistencia mínima 3 / 5 / 10 / 20 / 30 / 37 (defecto 30) y |λ| medio ≥ 0,85 (defecto). Si ninguna familia supera los filtros, SHALL mostrarse un aviso con la persistencia máxima encontrada (la mayor persistencia antes de aplicar la persistencia mínima), sin error. Mapa: familias en filas, de la más lenta a la más rápida, ventanas en columnas, color |λ| y vacío si no existe, con el período en el hover. Detalle: selector de familia con etiqueta `F<n> · período · serie dominante`, donde `n` SHALL asignarse sobre la lista completa del umbral elegido (antes de los filtros), ordenada por persistencia descendente y luego |λ| medio descendente, de modo que no cambie al mover persistencia ni |λ| medio; |λ| y período por ventana; peso por serie (|Φ|² de las 6 filas de MP en `t`; la meteo no tiene peso); y forma (parte real de Φ con la fase alineada a su mayor componente, escala relativa común). La forma SHALL separar el bloque de MP (reshape (`h`, 6), bloque de `t` primero, 6 curvas de 0 a `h−1` h atrás) y, si la campaña tiene meteo, el bloque de meteo (reshape (24, 5), 5 curvas de 0 a 23 h atrás); sin meteo SHALL quedar igual que antes. Solo lectura, con caché; scipy se declara en el extra `dashboard` (ya está en la imagen).

#### Scenario: Modo que se mantiene
- **GIVEN** un modo con la misma forma en todas las ventanas
- **WHEN** se arman las familias con cualquier umbral
- **THEN** es una sola familia con persistencia igual al nº de ventanas

#### Scenario: Modo que cambia de forma
- **GIVEN** un modo cuya forma cambia en una ventana con similitud 0,85 respecto de la anterior
- **WHEN** el umbral es 0,8 y luego 0,9
- **THEN** con 0,8 sigue la misma familia y con 0,9 la familia se corta y empieza otra

#### Scenario: Emparejamiento 1 a 1
- **GIVEN** dos ventanas consecutivas
- **WHEN** se emparejan sus modos
- **THEN** cada modo de una ventana tiene a lo más un par en la otra

#### Scenario: Fase de la forma
- **GIVEN** un modo y el mismo modo multiplicado por `e^{iθ}`
- **WHEN** se calcula la forma
- **THEN** las curvas son iguales

#### Scenario: Etiqueta estable
- **GIVEN** una familia con etiqueta `F2` bajo un umbral
- **WHEN** se mueven la persistencia mínima o el |λ| medio mínimo
- **THEN** la familia, si sigue visible, conserva `F2`

#### Scenario: Sin familias tras los filtros
- **WHEN** ninguna familia cumple persistencia y |λ| medio
- **THEN** la página muestra un aviso con la persistencia máxima encontrada, sin error

#### Scenario: Forma con meteo
- **GIVEN** una campaña con `h = 96` y 5 series de meteo (`dim_estado` = 696)
- **WHEN** se calcula la forma de un modo
- **THEN** hay 6 curvas de MP de 96 puntos y 5 de meteo de 24 puntos, con la misma escala relativa

#### Scenario: Forma sin meteo
- **GIVEN** una campaña 009 con `h = 72`
- **WHEN** se calcula la forma
- **THEN** hay 6 curvas de 72 puntos, como antes

#### Scenario: Koopman HP en Familias
- **GIVEN** `rl-khp-ridge` precalculado (semilla 0, corte final)
- **WHEN** se abre Familias
- **THEN** los pares, ventanas y formas se leen del precálculo (`Φ = V_r·W[:64]` de `eig(A)`) y se muestran las cadenas de familias con peso por serie

#### Scenario: Familia corta visible con persistencia 3
- **GIVEN** una familia con persistencia 3 y |λ| medio ≥ 0,85
- **WHEN** la persistencia mínima es 3
- **THEN** la familia aparece en el mapa; con persistencia mínima 5 o más, no supera el filtro

### Requirement: Energía y método

Energía y método SHALL mostrar, por ventana, la energía GEC y la del resto del modo elegido, el número de condición de la matriz de modos y el reparto de energía por banda (%). La condición SHALL leerse del precálculo (`condicion.json`, calculada con `eig(K)` de cada ventana de `operadores.npz`, alineada con `modos.parquet` mediante `sinca.train.modos.ordered_indices`; en `rl-khp-*` con `eig(A)` de la ventana y semilla 0, y en `rl-ae-*` con la `A` latente y semilla 0). NO SHALL haber bootstrap de energía ni de importancia. En las campañas DMD/DMDc con calendario SHALL mostrar además el empuje del calendario, leído del precálculo (`empuje.parquet`): por ventana (36 valid y `test`), la razón `‖B̃·c_t‖ / ‖Ã·x̃_t‖` en el estado reducido, con mediana y p5–p95 sobre las horas usables del tramo `valid` (el `test` en la 37ª), con `c_t` en z-score y la meteo reimputada con el `fit` de cada ventana. En `rl-khp-*` y `rl-ae-*` NO SHALL ofrecerse empuje del calendario. Sin calendario en DMD/DMDc SHALL mostrar un aviso. Una ventana sin horas usables SHALL quedar vacía, sin error.

#### Scenario: Reparto
- **GIVEN** energías de modos repartidas en las bandas diario, semidiario, lento y otras
- **WHEN** se calcula el reparto
- **THEN** suma 100 % por ventana

#### Scenario: Condición
- **GIVEN** un `K` diagonalizable con autovectores ortogonales
- **WHEN** se calcula la condición
- **THEN** vale 1

#### Scenario: Empuje del calendario
- **GIVEN** `Ã = 0` y `B̃c_t` de norma 1 en las horas de una ventana
- **WHEN** se calcula la razón
- **THEN** es muy grande (o infinita) y mediana y p5–p95 se calculan sobre las horas finitas; con `B̃ = 0` la razón es 0

#### Scenario: Campaña sin calendario
- **GIVEN** una campaña DMD/DMDc con `entradas = []` o `["meteo"]`
- **WHEN** se abre Energía y método
- **THEN** el empuje del calendario muestra un aviso y el resto de la página se ve igual

#### Scenario: Red sin empuje
- **GIVEN** `rl-khp-ridge` o `rl-ae-mlp` precalculado
- **WHEN** se abre Energía y método
- **THEN** no se ofrece empuje del calendario y se ve energía, condición y reparto

### Requirement: Importancia DMD
La pestaña DMD de Diagnóstico SHALL mostrar el SHAP lineal exacto de la predicción del test, leído del precálculo (`shap.npz`). El script SHALL calcularlo con el `K`, `B` y la base de la ventana `test` (`operadores.npz`) y los estados de las horas del test (`validated/`, regla estricta de D28; con meteo, la meteo imputada que guardó el job en `zona/meteo_test.parquet` sin llamar a la imputación; si la campaña no la trae (011), reimputada con el código del job: `ventana_data`, `fit` = train del test). Los grupos SHALL ser: MP, serie × retardo (0–5, 6–23, 24–47, 48–71, 72–95, 96–119 y 120–143 h; los que no existen con `h` menor se recortan); meteo, uno por serie sumando sus `m` retardos (`retardos_meteo` de `zona/params.json`; 24 si falta); y calendario, hora, día de la semana, feriado y GEC (`B̃·c` del rollout de 24 h). El valor base es el estado 0 y `c` = 0 en z-score (la media del train de la ventana), de modo que Σ SHAP + media de la serie = `y_pred`, tanto el recalculado (`dmdc.predict_range`) como el `predictions.parquet` del job. SHALL mostrar el % por salida y los µg/m³, un heatmap salida × entrada (%, con las columnas de meteo y calendario si la campaña las tiene), barras por retardo y la tabla de aporte propio frente a las otras 5 series, ambas solo sobre MP y con el % sobre el total de la salida, y una nota de una línea con las diferencias frente a LightGBM. Un caption SHALL dar el reparto MP / meteo / calendario. Si `media`/`desv` (o `cmedia`/`cdesv`) de `validated/` no calzan con `operadores.npz` (tolerancia 1e-6), el script NO SHALL escribir el SHAP y SHALL informarlo; la página SHALL mostrar el error de precálculo faltante. La página NO SHALL calcular al abrirse. NO SHALL haber SHAP de LightGBM, de AE+DMD ni de campañas log1p.

#### Scenario: Suma exacta
- **GIVEN** la ventana `test` de una campaña DMD, con o sin meteo y calendario
- **WHEN** se suman los SHAP de todos los grupos y la media del train de la serie
- **THEN** el resultado iguala `y_pred` del test (`dmdc.predict_range`; tolerancia numérica ≈ 1e-6) en cada hora usable y salida

#### Scenario: Suma exacta frente al job
- **GIVEN** la ventana `test` de una campaña DMD y el `predictions.parquet` de cada serie (tramo `test`) escrito por el job
- **WHEN** se suman los SHAP de todos los grupos y la media del train de la serie, y se comparan por `timestamp` con el `y_pred` del job
- **THEN** el conjunto de horas es el mismo en ambos sentidos (por serie, las horas del SHAP con target finito son exactamente las filas del job: ninguna del job falta en el SHAP y ninguna del SHAP con target falta en el job) y los valores coinciden (atol 1e-6 µg/m³ con datos sintéticos; en las campañas reales, 1e-4 µg/m³ por diferencias de BLAS). Esto cubre la meteo reimputada, que la guardia de calce (`media`/`desv`) no ve

#### Scenario: Suma exacta con el SHAP leído
- **GIVEN** el `shap.npz` de una campaña, leído por el dashboard
- **WHEN** se suman los SHAP de todos los grupos y la media
- **THEN** el resultado iguala `predicho` y el `y_pred` del job, igual que el cálculo directo

#### Scenario: Porcentaje por salida
- **GIVEN** los aportes absolutos de una salida
- **WHEN** se normalizan
- **THEN** suman 100 % sumando todos los grupos (MP, meteo y calendario)

#### Scenario: Grupos de retardo
- **GIVEN** `h = 72`, `h = 96`, `h = 48`, `h = 144` y `h = 24`
- **WHEN** se agrupan los retardos
- **THEN** quedan 4 grupos (0–5, 6–23, 24–47, 48–71 h), 5 (suma 72–95 h), 3 (0–5, 6–23, 24–47 h), 7 (suma 72–95, 96–119 y 120–143 h) y 2 (0–5 y 6–23 h)

#### Scenario: Grupos con meteo y calendario
- **GIVEN** una campaña con meteo (5 series) y calendario
- **WHEN** se arman los grupos
- **THEN** hay los de MP, 5 de meteo (uno por serie) y 4 de calendario (hora, día de la semana, feriado, GEC)

#### Scenario: Datos locales distintos
- **GIVEN** un `validated/` cuya media de MP del train difiere de `operadores.npz`
- **WHEN** corre el script de precálculo
- **THEN** no escribe `shap.npz`, informa el motivo y la pestaña muestra el error de precálculo faltante

#### Scenario: Meteo guardada
- **GIVEN** una campaña con `zona/meteo_test.parquet`
- **WHEN** corre el script de precálculo
- **THEN** el SHAP usa esa meteo, no llama a la imputación y la suma exacta se cumple contra `predictions.parquet` del job

#### Scenario: Campaña de 011
- **GIVEN** una campaña sin `zona/meteo_test.parquet` ni `retardos_meteo`
- **WHEN** corre el script de precálculo
- **THEN** la meteo se reimputa con el código del job y los retardos de meteo son 24, con el mismo resultado que antes de este change

#### Scenario: Meteo con 48 retardos
- **GIVEN** una campaña con `retardos_meteo` = 48
- **WHEN** se arman los grupos de meteo
- **THEN** hay uno por serie sumando sus 48 retardos y la suma exacta se cumple

### Requirement: Cobertura de las páginas DMD

Las páginas de Dinámica SHALL ofrecer todo modelo visible que tenga la fuente de la página, sin excluir por transformación: Resumen pide `zona/modos.parquet` (solo DMD/DMDc); Energía y Familias aceptan `zona/modos.parquet` y, en `rl-khp-*` y `rl-ae-*`, el precálculo de redes (`data/precalc/<clave>/`); Familias NO SHALL incluir `rl-ae-*` (motivo `AE: sin V_r, sin Φ por serie`) y Energía SÍ los incluye en el latente; Espectro y Estabilidad aceptan `zona/modos.parquet`, `zona/hp_modos.parquet` o `zona/operadores.npz` (los autovalores de la `A` de AE); Linealidad acepta `zona/hp_linealidad.parquet` o, para las DMD/DMDc, `data/comparacion/rho-dmd-offline.parquet`. Diagnóstico → DMD SHALL ofrecer las que tengan además `zona/operadores.npz` y no sean log1p; Diagnóstico → Redes SHALL ofrecer los `rl-khp-*` y `rl-ae-*` con `zona/redes/`. Las campañas fuera de cada una SHALL listarse con su motivo (`sin modos DMD: modelo <x>`, `sin modos Koopman HP: modelo <x>`, `sin hp_linealidad: modelo <x>`, `log1p: Σ SHAP + media ≠ y_pred (expm1)`, `sin operadores`, `AE: sin V_r, sin Φ por serie`). Una campaña log1p SHALL mostrar en las páginas de Dinámica un aviso de que sus modos y operadores están en espacio log1p y no se comparan con los de su homóloga.

#### Scenario: Campaña log en las páginas de Dinámica
- **GIVEN** una campaña con `modos.parquet` y `params.transformacion = "log1p"`
- **WHEN** se arma el selector de Resumen, Espectro, Estabilidad, Familias y Energía
- **THEN** aparece, con el aviso del espacio log1p

#### Scenario: Campaña log en Diagnóstico → DMD
- **GIVEN** la misma campaña
- **WHEN** se arma el selector de Diagnóstico → DMD
- **THEN** no aparece y su motivo es `log1p: Σ SHAP + media ≠ y_pred (expm1)`

#### Scenario: AE en Espectro
- **GIVEN** `rl-ae-mlp` con `operadores.npz`
- **WHEN** se abre Espectro
- **THEN** aparece y muestra los autovalores de su `A`

#### Scenario: AE en Energía
- **GIVEN** `rl-ae-mlp` con el precálculo de redes
- **WHEN** se abre Energía
- **THEN** aparece y muestra la energía en el latente

#### Scenario: AE en Familias
- **GIVEN** `rl-ae-mlp`
- **WHEN** se abre Familias
- **THEN** figura fuera con `AE: sin V_r, sin Φ por serie`

#### Scenario: Koopman en Energía y Familias
- **GIVEN** `rl-khp-ridge` (y `@x5`) con el precálculo de redes
- **WHEN** se abren Energía y Familias
- **THEN** aparecen y leen su precálculo en formato DMD

### Requirement: Las páginas DMD leen el precálculo

Resumen, Espectro y Estabilidad con `modos.parquet` SHALL leer SHAP, empuje, condición, formas, emparejamientos, estabilidad, energía, reparto, espectro y resumen de `data/precalc/<campaña>/` (DMD), sin calcularlos al abrirse la página. En `rl-khp-*` y `rl-ae-*`, Familias y Energía y la pestaña Redes de Diagnóstico SHALL leer su precálculo (`data/precalc/<clave>/`) escrito por `scripts/precalc_redes.py`, sin calcularlo al abrirse. Una página NO SHALL leer `operadores.npz` de DMD ni llamar a la imputación de meteo. Si falta un archivo, SHALL mostrar un error con el comando exacto de `scripts/precalc_dmd.py` o `scripts/precalc_redes.py` según corresponda y no calcular. Si `fuentes.json` indica que una fuente cambió, SHALL mostrar un aviso con las fuentes y el comando con `--forzar`, y seguir mostrando lo guardado. Las cifras SHALL ser las que daba el cálculo directo. Las páginas con `hp_modos.parquet`, `hp_linealidad.parquet` y `hp_corte.parquet` SHALL leer esos archivos del run `zona` directamente, sin precálculo, porque los escribe el job y son livianos.

#### Scenario: Falta el precálculo
- **GIVEN** una campaña sin `data/precalc/<campaña>/shap.npz`
- **WHEN** se abre Diagnóstico → DMD
- **THEN** se muestra un error con `precalc_dmd.py <campaña>` y no se calcula

#### Scenario: Falta el precálculo de redes
- **GIVEN** un `rl-*` sin `data/precalc/<clave>/energia.parquet`
- **WHEN** se abre Energía
- **THEN** se muestra un error con `precalc_redes.py <clave>` y no se calcula

#### Scenario: Fuente cambiada
- **GIVEN** un `operadores.npz` con otra fecha de modificación que la de `fuentes.json`
- **WHEN** se abre una página de esa campaña
- **THEN** se muestra un aviso con `--forzar` y la página sigue mostrando lo guardado

#### Scenario: Sin cálculo al abrir
- **GIVEN** el precálculo completo de una campaña
- **WHEN** se abre cada página de Dinámica
- **THEN** no se llama a `dmd_shap.cargar`, `empuje.calcular`, `modes.condicion` ni a la imputación de meteo

#### Scenario: Igual que el cálculo directo
- **GIVEN** el precálculo de una campaña y el cálculo directo con las mismas fuentes
- **WHEN** se comparan SHAP, empuje, condición y resumen
- **THEN** coinciden (atol 1e-6)

#### Scenario: Koopman HP sin precálculo
- **GIVEN** una campaña `koopman_hp` sin `data/precalc/<campaña>/`
- **WHEN** se abre Espectro, Estabilidad o Linealidad
- **THEN** la página carga desde `zona/hp_*.parquet`, sin error de precálculo

### Requirement: Las campañas con transformación no entran al SHAP
`listar_dmd` NO SHALL excluir por `params.transformacion`: las campañas log1p con `modos.parquet` SHALL entrar a las páginas DMD (con el aviso del espacio log1p). La pestaña DMD de Diagnóstico y el precálculo del SHAP SHALL excluir las campañas cuyo `zona/params.json` traiga `params.transformacion = "log1p"`, porque Σ SHAP + media = `y_pred` no vale con `expm1`. Sin ese archivo o sin ese campo NO SHALL filtrar. `listar` (Modelos) NO SHALL cambiar y las campañas log SHALL cargar ahí con la salida principal.

#### Scenario: Campaña log
- **WHEN** una campaña tiene `modos.parquet` y `params.transformacion = "log1p"`
- **THEN** `listar_dmd` la incluye, la pestaña de SHAP no, y `listar` sí

#### Scenario: Campaña sin transformación
- **WHEN** una campaña DMD no trae `transformacion`
- **THEN** `listar_dmd` y la pestaña de SHAP la incluyen como antes

### Requirement: Sección Dinámica

El menú SHALL mostrar la sección `Dinámica` (antes `DMD`) con las páginas Resumen, Espectro, Estabilidad, Familias, Energía y Linealidad, en ese orden. La barra lateral de la sección SHALL titularse `Dinámica`. Los títulos de las páginas NO SHALL cambiar.

#### Scenario: Menú
- **WHEN** se abre el dashboard
- **THEN** el menú muestra `Dinámica` con las seis páginas y no muestra `DMD`

#### Scenario: Páginas previas
- **WHEN** se abre Resumen, Espectro, Estabilidad, Familias o Energía
- **THEN** se comportan como antes del change

