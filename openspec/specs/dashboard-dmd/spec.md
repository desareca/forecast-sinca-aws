# dashboard-dmd Specification

## Purpose
TBD - created by archiving change dashboard-dmd. Update Purpose after archive.
## Requirements
### Requirement: Selector y filtros de DMD
La barra lateral de DMD SHALL ofrecer una sola campaña a la vez, tomada de las carpetas de `data/training/` que cumplan las reglas de D26 (`metricas.parquet` y `resumen.json`, sin descartes ni estado `FALLIDA`) y además tengan `zona/modos.parquet`. SHALL omitir las campañas cuyo `zona/params.json` declare `meteo` en `entradas`: el dashboard DMD asume un estado de 6 series × h. Una campaña sin `entradas`, sin `zona/params.json` o con el archivo ilegible SHALL mantenerse. La misma regla SHALL aplicar a Diagnóstico → DMD. SHALL ofrecer la banda (diario, semidiario, lento) y el modo de esa banda (defecto 1). SHALL ofrecer familia y semilla solo si `modos.parquet` trae más de un valor. Espectro SHALL ofrecer además la ventana (las 37). Las claves SHALL ser fijas para que persistan entre páginas. Sin campañas aplicables SHALL mostrar un aviso. Solo lectura.

#### Scenario: Campaña sin modos
- **GIVEN** una campaña LightGBM sin `zona/modos.parquet`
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
- **WHEN** se arma el selector de DMD o el de Diagnóstico → DMD
- **THEN** no aparece, y sí aparece en las páginas de Modelos

#### Scenario: Solo calendario o sin entradas
- **GIVEN** una campaña con `entradas = ["calendario"]` o `entradas = []`
- **WHEN** se arma el selector
- **THEN** aparece

#### Scenario: Campaña de 009
- **GIVEN** una campaña cuyo `zona/params.json` no trae `entradas`
- **WHEN** se arma el selector
- **THEN** aparece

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
Resumen SHALL mostrar una tabla con las campañas aptas en columnas (esta página compara). Las cifras SHALL ser las de la ventana `test` (el modelo final), sin medianas ni promedios entre ventanas. Filas: configuración elegida (`h`, `r`, control, con o sin pesos), modo 1 diario (|λ|, vida media y período), número de modos diarios, número de modos con |λ| > 1, número de condición de la matriz de modos y energía GEC/resto. Además SHALL mostrar el rango mín–máx de |λ| del modo 1 diario en las 36 ventanas valid, como referencia de estabilidad.

#### Scenario: Dos campañas
- **GIVEN** las campañas `dmd-sin-pesos` y `dmd-con-pesos`
- **WHEN** se abre Resumen
- **THEN** hay una columna por campaña y sus filas se calculan con `modos.parquet`, `modos_temporada.parquet`, `configs.json` y `operadores.npz`, con las cifras de la ventana `test`

#### Scenario: Rango en valid
- **GIVEN** el modo 1 diario con |λ| 0.90, 0.99 y 0.95 en tres ventanas valid y 0.97 en el test
- **WHEN** se abre Resumen
- **THEN** |λ| vale 0.97 y el rango mín–máx vale 0.90–0.99

### Requirement: Espectro
Espectro SHALL graficar los λ de la ventana elegida en el plano complejo con el círculo unitario, color por banda y los λ con |λ| > 1 marcados. En `2023-01`, `2025-01` y `test` SHALL mostrar en gris los λ de las réplicas del bootstrap (`replica ≥ 1`).

#### Scenario: Con bootstrap
- **WHEN** se elige la ventana `test`
- **THEN** se ven los λ de las 100 réplicas en gris y los del ajuste original por banda

#### Scenario: Sin bootstrap
- **WHEN** se elige la ventana `2023-02`
- **THEN** se ven solo los λ del ajuste original

### Requirement: Estabilidad
Estabilidad SHALL graficar, por ventana, |λ| y el período del modo elegido de la banda. En `2023-01`, `2025-01` y `test` SHALL agregar p5–p95 del bootstrap, aplicando la misma regla de banda y el mismo k a cada réplica; una réplica sin ese modo se omite y la página muestra el n usado.

#### Scenario: Banda de bootstrap
- **GIVEN** réplicas con |λ| del modo 1 diario conocidos
- **WHEN** se calcula la banda
- **THEN** p5 y p95 salen de las réplicas que tienen ese modo y el n es su cantidad

### Requirement: Familias de modos
La página Familias SHALL seguir cada modo entre ventanas por su forma Φ = U_r·W de `eig(K)` (`operadores.npz`, alineada con `ordered_indices`, solo Im ≥ 0, cada columna a norma 1), sin usar el orden por |λ|. Entre ventanas consecutivas (2023-01 … 2025-12, `test`) SHALL calcular la similitud `|⟨Φa,Φb⟩|` de todos contra todos y emparejar 1 a 1 maximizando la similitud (`linear_sum_assignment`); un par con similitud ≥ umbral SHALL continuar la familia y uno bajo el umbral SHALL empezar otra. La persistencia de una familia SHALL ser su nº de ventanas. Filtros: campaña (barra lateral), umbral 0,8 / 0,9 / 0,95 (defecto 0,9), persistencia mínima 10 / 20 / 30 / 37 (defecto 30) y |λ| medio ≥ 0,85 (defecto). Mapa: familias en filas, de la más lenta a la más rápida, ventanas en columnas, color |λ| y vacío si no existe, con el período en el hover. Detalle: selector de familia con etiqueta `F<n> · período · serie dominante`, donde `n` SHALL asignarse sobre la lista completa del umbral elegido (antes de los filtros), ordenada por persistencia descendente y luego |λ| medio descendente, de modo que no cambie al mover persistencia ni |λ| medio; |λ| y período por ventana; peso por serie (|Φ|² de las 6 filas de `t`); y forma (parte real de Φ con la fase alineada a su mayor componente, reshape (72, 6) con el bloque de `t` primero, 6 curvas de 0 a 71 h atrás, escala relativa). Solo lectura, con caché; scipy se declara en el extra `dashboard` (ya está en la imagen).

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
- **THEN** las 6 curvas son iguales

#### Scenario: Etiqueta estable
- **GIVEN** una familia con etiqueta `F2` bajo un umbral
- **WHEN** se mueven la persistencia mínima o el |λ| medio mínimo
- **THEN** la familia, si sigue visible, conserva `F2`

#### Scenario: Sin familias tras los filtros
- **WHEN** ninguna familia cumple persistencia y |λ| medio
- **THEN** la página muestra un aviso, sin error

### Requirement: Energía y método
Energía y método SHALL mostrar, por ventana, la energía GEC y la del resto del modo elegido, el número de condición de la matriz de modos y el reparto de energía por banda (%). La condición SHALL calcularse en local con `eig(K)` de cada ventana (`operadores.npz`), alineada con `modos.parquet` mediante `sinca.train.modos.ordered_indices`. NO SHALL haber bootstrap de energía ni de importancia.

#### Scenario: Reparto
- **GIVEN** energías de modos repartidas en las bandas diario, semidiario, lento y otras
- **WHEN** se calcula el reparto
- **THEN** suma 100 % por ventana

#### Scenario: Condición
- **GIVEN** un `K` diagonalizable con autovectores ortogonales
- **WHEN** se calcula la condición
- **THEN** vale 1

### Requirement: Importancia DMD
La pestaña DMD de Diagnóstico SHALL calcular el SHAP lineal exacto de la predicción del test con el `K` y la base de la ventana `test` (`operadores.npz`) y los estados de las horas del test (`validated/`, regla estricta de D28). Los grupos SHALL ser serie × retardo; el valor base es el estado 0 en z-score (la media del train de la ventana), de modo que Σ SHAP + media de la serie = `y_pred`. SHALL mostrar el % por salida y los µg/m³, un heatmap salida × entrada (%), barras por retardo (0–5, 6–23, 24–47, 48–71 h), la tabla de aporte propio frente a las otras 5 series y una nota de una línea con las diferencias frente a LightGBM. El cálculo SHALL ser al vuelo con caché. NO SHALL haber SHAP de LightGBM ni de AE+DMD.

#### Scenario: Suma exacta
- **GIVEN** la ventana `test` de una campaña DMD
- **WHEN** se suman los SHAP de todos los grupos y la media del train de la serie
- **THEN** el resultado iguala `y_pred` del test (tolerancia numérica ≈ 1e-6) en cada hora usable y salida

#### Scenario: Porcentaje por salida
- **GIVEN** los aportes absolutos de una salida
- **WHEN** se normalizan
- **THEN** suman 100 %

#### Scenario: Grupos de retardo
- **GIVEN** `h = 72`
- **WHEN** se agrupan los retardos
- **THEN** quedan 4 grupos: 0–5, 6–23, 24–47 y 48–71 h

