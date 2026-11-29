# dmd Specification

## Purpose
TBD - created by archiving change dmd. Update Purpose after archive.
## Requirements
### Requirement: Frame multiserie con interpolación y máscara
El frame de `zona` SHALL tener la grilla horaria completa de las 6 series de MP (columnas por slug) y, por serie, el target `mean(MP(t+1 … t+24))` calculado solo con datos reales. Un hueco de hasta 4 h consecutivas SHALL interpolarse linealmente, con una máscara que marque lo interpolado; un hueco de más de 4 h SHALL quedar sin interpolar (ni siquiera sus primeras 4 h). La interpolación SHALL alimentar solo el estado del DMD, nunca el target ni las métricas.

#### Scenario: Hueco corto
- **WHEN** faltan 3 horas seguidas en una serie
- **THEN** el estado las trae interpoladas, la máscara las marca y el target no cambia

#### Scenario: Hueco largo
- **WHEN** faltan 5 horas seguidas en una serie
- **THEN** las 5 quedan sin valor en el estado y ningún estado que las incluya se usa

### Requirement: Z-score con el train de cada ventana
Cada ventana SHALL normalizar las 6 series con la media y la desviación de los datos reales de su propio `train`. NO SHALL usarse ningún dato de `valid` ni de `test` para estimarlas.

#### Scenario: Sin fuga
- **WHEN** se cambian los valores de `valid` de una ventana
- **THEN** la media, la desviación y el operador `K` de esa ventana no cambian

### Requirement: Ajuste DMD con retardos
El DMD SHALL ajustar `x_{t+1} = K·x_t`, con `x_t` el apilado de las 6 series normalizadas en `t, t−1, …, t−h+1` (dimensión `6·h`), reducido por SVD a rango `r` (con tope en la dimensión del estado). Solo SHALL usar los pares `(x_t, x_{t+1})` con ambos estados completos y `t+1` dentro del `train` de la ventana. Los controles SHALL ser: `exacto` (K tal como sale del SVD truncado); `recorte` (los autovalores con módulo > 1 se llevan a módulo 1 y se rearma K); `ridge` con `λ = ε·σ₁²` y `ε` ∈ {1e-4, 1e-2}.

#### Scenario: Sistema sintético
- **WHEN** se ajusta con `r` igual al rango y sin ruido una serie generada por un sistema lineal conocido
- **THEN** los autovalores del `K` ajustado coinciden con los del sistema

#### Scenario: Recorte
- **WHEN** el ajuste exacto tiene un autovalor de módulo 1.2
- **THEN** con `recorte` ese autovalor tiene módulo 1 y su ángulo no cambia

#### Scenario: Tope de rango
- **WHEN** `r` supera la dimensión del estado
- **THEN** el ajuste usa la dimensión del estado como rango

### Requirement: Pesos opcionales
Con pesos, el ajuste SHALL ser de mínimos cuadrados ponderados: cada par `(x_t, x_{t+1})` lleva `w = max` de los `w` de `rmse_pond` (D17) de las 6 series en `t+1`, calculados en µg/m³ con umbral 50 (MP2.5) y 150 (MP10). Sin pesos, `w = 1`.

#### Scenario: Par con episodio
- **WHEN** en `t+1` una serie de MP2.5 vale 80 µg/m³ y las demás no superan su umbral
- **THEN** el par pesa `1 + (80 − 50) = 31`

### Requirement: Rollout de 24 pasos
La predicción en `t` SHALL partir del estado `x_t`, aplicar `K` 24 veces y devolver el promedio de los 24 valores desnormalizados de cada serie, una predicción por hora. El estado inicial SHALL exigir la fila `t` observada (no interpolada) en las 6 series; los retardos pueden ir interpolados. Si `x_t` no se puede usar (fila `t` no observada en alguna serie, o un hueco de más de 4 h en el estado), la fila NO SHALL tener predicción ni evaluarse; las filas sin target tampoco se evalúan. Esta regla vale solo para el estado inicial: los pares de ajuste del `train` aceptan valores interpolados en cualquier posición del estado.

#### Scenario: Promedio de 24 pasos
- **WHEN** `K` es la identidad
- **THEN** la predicción de cada serie es el valor de esa serie en `t`

#### Scenario: Estado con hueco largo
- **WHEN** el estado de `t` incluye una hora de un hueco de más de 4 h
- **THEN** no hay predicción en `t`

#### Scenario: Fila `t` interpolada
- **WHEN** en `t` una de las 6 series está interpolada (dentro de un hueco de ≤ 4 h)
- **THEN** no hay predicción en `t`, aunque el estado completo sea finito

#### Scenario: Retardo interpolado
- **WHEN** `t` está observada en las 6 series y un retardo `t−2` de una serie está interpolado
- **THEN** hay predicción en `t`

#### Scenario: Par de ajuste con interpolado
- **WHEN** un par del `train` tiene la fila `t` interpolada en una serie
- **THEN** el par se usa en el ajuste

### Requirement: Búsqueda y selección común
La búsqueda SHALL probar 48 configuraciones: `h` ∈ {24, 48, 72} × `r` ∈ {16, 32, 64, 128} × control ∈ {exacto, recorte, ridge 1e-4, ridge 1e-2}, en las 36 ventanas `valid`. La configuración elegida SHALL ser una sola para las 6 series: la de menor media de `rmse_pond` sobre las 6 series y las 36 ventanas (las ventanas o series sin filas evaluadas no entran en la media). Con ella se repasan las 36 ventanas (`train` y `valid`) y se ajusta el modelo del test con 2024-2025 (D15).

#### Scenario: Elegida única
- **WHEN** termina la búsqueda
- **THEN** las 6 series usan la misma configuración y su puntaje es el menor de las 48

#### Scenario: Ventana sin filas
- **WHEN** una serie no tiene filas evaluables en una ventana
- **THEN** esa celda no entra en la media de la configuración

#### Scenario: Modelo del test
- **WHEN** se ajusta el modelo del test
- **THEN** no usa pares con `t+1` posterior a 2025-12-31 menos el corte de 24 h

