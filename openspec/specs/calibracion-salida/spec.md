# calibracion-salida Specification

## Purpose
TBD - created by archiving change calibracion-salida. Update Purpose after archive.
## Requirements
### Requirement: Fórmula de calibración
El sistema SHALL calcular, por serie y sobre el promedio de 24 h en µg/m³, `a` y `b` por mínimos cuadrados con pesos `w = 1 + α·max(0, y − umbral)` (α = 0,02; umbral 50 para MP2.5 y 150 para MP10) con la fórmula cerrada `b = Σw(ŷ−ŷw)(y−yw) / Σw(ŷ−ŷw)²` y `a = yw − b·ŷw`, ignorando las filas con `y` o `ŷ` no finitos. La salida calibrada SHALL ser `max(0, a + b·ŷ)`. Sin filas, o con `ŷ` constante, SHALL devolver `a = 0` y `b = 1`.

#### Scenario: Coincide con mínimos cuadrados ponderados
- **WHEN** se calibran datos sintéticos `y = 3 + 0,8·ŷ + ruido` con pesos de α = 0,02
- **THEN** `a` y `b` coinciden (1e-9) con la solución de `numpy.linalg.lstsq` sobre las filas multiplicadas por √w

#### Scenario: Salida no negativa
- **WHEN** `a + b·ŷ` da un valor negativo
- **THEN** la salida calibrada es 0

#### Scenario: Caso degenerado
- **WHEN** `ŷ` es constante o no hay filas finitas
- **THEN** `a` = 0 y `b` = 1

### Requirement: Actualización suave y acotada
La actualización por época SHALL dejar `a = 0` y `b = 1` las primeras 3 épocas; después SHALL aplicar `x ← (1−ρ)·x + ρ·x_ajustado` con ρ = 0,3 y SHALL acotar `b` a [0,5; 2].

#### Scenario: Primeras épocas
- **WHEN** se piden `a` y `b` en las épocas 1 a 3
- **THEN** devuelve `a = 0` y `b = 1` aunque el ajuste dé otro valor

#### Scenario: Cota de b
- **WHEN** el ajuste da `b = 3` y el `b` vigente es 1
- **THEN** el `b` nuevo es 2 como máximo

### Requirement: Bloques apartados
El sistema SHALL apartar del train de cada ventana bloques de 2 semanas completas por cada ciclo de 14 semanas (~14 % del train). Los pares cuyo estado o cuyo horizonte de 24 h toquen un bloque SHALL quedar fuera del ajuste de la red; `a` y `b` SHALL calcularse solo con las filas de los bloques. Por ventana SHALL registrarse el % real de pares de train perdidos, el número de filas de calibración y los días con episodio (`y` > umbral) por serie dentro de los bloques. Un modelo calibrado SHALL rechazar `transformacion = "log1p"`.

#### Scenario: Sin fuga
- **WHEN** se arma el ajuste de una ventana sintética con bloques
- **THEN** ningún par de entrenamiento tiene `[t−h+1, t+24]` cruzando un bloque, y las filas de calibración son solo las de los bloques

#### Scenario: Registro de lo perdido
- **WHEN** se apartan bloques en una ventana sintética con episodios conocidos
- **THEN** el registro trae el % de pares perdidos igual al calculado a mano y los días con episodio por serie dentro de los bloques

#### Scenario: log1p
- **WHEN** la campaña trae `calibracion` y `transformacion = "log1p"`
- **THEN** el runner termina con error que menciona `params.calibracion` y no lee datos

### Requirement: Param `calibracion`
Los modelos `dmd_entradas`, `ae_dmd` y `koopman_hp` SHALL aceptar `params.calibracion` (`{modo, alpha, control}`; `modo` ∈ {`final`, `epoca`}; `alpha` = 0,02 por defecto; `control` bool, por defecto false, solo con `epoca`). `dmd_entradas` SHALL aceptar solo `final`; `epoca` SHALL aceptarse solo con `beta > 0` en `ae_dmd` y con `fase = busqueda` en `koopman_hp`. Ausente SHALL dar el mismo resultado que antes. Un valor inválido SHALL rechazarse antes de leer datos con un error que nombre `params.calibracion`. Importar `sinca.train.config` NO SHALL importar `torch`.

#### Scenario: Defaults
- **WHEN** la campaña no trae `calibracion`
- **THEN** red, predicciones y salidas son idénticas a las de antes (test de regresión)

#### Scenario: Param inválido
- **WHEN** `dmd_entradas` trae `modo = "epoca"`, o `ae_dmd` con `beta = 0` trae `modo = "epoca"`, o `control = true` con `modo = "final"`
- **THEN** el runner termina con error que menciona `params.calibracion`

### Requirement: Grupo 1, calibración al final
Con `modo = "final"` el sistema SHALL entrenar la red (en `ae_dmd` y `koopman_hp`, sin los bloques apartados) sin tocar su pérdida, calcular `a` y `b` por serie una vez y entregar la salida calibrada como predicción. En `dmd_entradas`, `a` y `b` SHALL calcularse con todo el train. Cada job SHALL entregar también la salida sin calibrar de la misma red, y `calibracion.json` con `a`, `b`, `n` y `alpha` por ventana, semilla y serie (en `koopman_hp`, por corte). En `ae_dmd` y `koopman_hp` los `a` y `b` SHALL guardarse también en la meta de las redes guardadas.

#### Scenario: Salida calibrada y sin calibrar
- **WHEN** corre una campaña Grupo 1 sintética
- **THEN** hay predicciones calibradas y sin calibrar de la misma red, y la calibrada difiere de la otra donde `b ≠ 1` o `a ≠ 0`

#### Scenario: a y b guardados
- **WHEN** termina la campaña
- **THEN** `calibracion.json` trae `a` y `b` finitos para cada ventana, semilla y serie, y la red cargada devuelve los mismos `a` y `b`

### Requirement: Grupo 2, calibración por época
Con `modo = "epoca"` el término de predicción de la pérdida SHALL ser `β·Σw·(ȳ − ŷ_cal)²` normalizado por `Σw` y la varianza de la serie, con `ŷ` el promedio de los pasos decodificados del entrenamiento en µg/m³ y `ŷ_cal = a + b·ŷ`. `a` y `b` SHALL ser constantes dentro de la época y la red NO SHALL modificarlos. Al final de cada época SHALL recalcularse con la fórmula cerrada sobre los bloques, con la actualización suave y con `ŷ` del promedio de los 24 pasos (el de la predicción, sin gradiente). La parada temprana y la elección de época (en `koopman_hp`, de corte) SHALL usar el `rmse_pond` de valid con `ŷ_cal`. Con `control = true` SHALL usarse la misma pérdida y los mismos bloques con `a = 0` y `b = 1` fijos, y la elección sobre el `rmse_pond` sin calibrar.

#### Scenario: a y b sin gradiente
- **WHEN** se hace un paso de entrenamiento con `modo = "epoca"`
- **THEN** `a` y `b` no cambian dentro de la época y el gradiente llega solo a los pesos de la red

#### Scenario: Control
- **WHEN** corre con `control = true`
- **THEN** `a` = 0 y `b` = 1 en todas las épocas, y con los mismos datos y semilla la pérdida iguala la del modo `epoca` en la época 1

#### Scenario: Elección de época
- **WHEN** el `rmse_pond` calibrado de valid es mínimo en la época 7
- **THEN** la red restaurada y sus `a` y `b` son los de la época 7

### Requirement: Campañas y análisis
Las campañas SHALL llamarse `cal-dmdc`, `cal-ae-b0`, `cal-khp-lc` y `cal-khp-rid-c` (Grupo 1) y `calep-ae-b05`, `calep-ae-b05-ctl`, `calep-khp-lc` y `calep-khp-lc-ctl` (Grupo 2). El análisis SHALL leer la regla de D65 sobre filas comunes en valid con el intervalo por bloques de semanas de la diferencia, mostrar `rmse_pond` y F1 primero, incluir las referencias sin calibrar, informar test, y SHALL fallar si falta una campaña o `verificacion.json` tiene faltantes. Para el Grupo 1 SHALL evaluar y mostrar los criterios de D65 para seguir al Grupo 2, sin exigir mejora de la regla: (a1) `rmse_pond` calibrado de `cal-dmdc` dentro de 1 % del local (17,3) con las mismas filas de valid; (a2) informar si `a`, `b` bajan `rmse_pond` frente a la `alternativa` en AE y Koopman (no decide); (b) `alternativa` dentro de 1,02 × `rmse_pond` y −0,03 de F1 de la original.

#### Scenario: Criterios para seguir
- **WHEN** `cal-dmdc` da `rmse_pond` calibrado 17,4 con las filas del análisis local (referencia 17,3), la `alternativa` de cada campaña está dentro de 1,02 × `rmse_pond` y −0,03 de F1 de la original, y un AE no baja `rmse_pond` frente a su `alternativa`
- **THEN** la tabla marca (a1) sí y (b) sí, informa (a2) como "no baja" sin que eso cambie el resultado, aunque la regla (i) / (ii) no se cumpla

#### Scenario: DMDc no reproduce el local
- **WHEN** `cal-dmdc` da `rmse_pond` calibrado 17,8 con las mismas filas (referencia 17,3)
- **THEN** la tabla marca (a1) no y la lectura dice "parada"

#### Scenario: Reentrenar degrada
- **WHEN** la `alternativa` de una campaña da `rmse_pond` 1,05 × la original
- **THEN** la tabla marca (b) no y la lectura dice "parada"

#### Scenario: Regla de D65
- **WHEN** una campaña calibrada da `rmse_pond` 0,97 × ref y F1 = ref − 0,02 contra su referencia
- **THEN** la tabla marca (i) sí y la lectura dice "mejora"

#### Scenario: Campaña faltante
- **WHEN** falta una campaña o su `verificacion.json` lista faltantes
- **THEN** el análisis termina con error que nombra la campaña

