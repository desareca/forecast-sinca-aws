# dashboard-meteo Specification

## Purpose
TBD - created by archiving change explora-meteo. Update Purpose after archive.
## Requirements
### Requirement: Completitud mensual de meteo
La página Meteo SHALL mostrar un mapa de calor de la completitud mensual por (estación, variable) de meteo SINCA sobre el rango completo (primer a último `timestamp` de los datos validados). Una serie sin ningún dato SHALL aparecer con 0 % en todos los meses. `monthly_completeness` SHALL aceptar variables y un rango fijo opcionales sin cambiar su resultado por defecto.

#### Scenario: Serie sin datos
- **GIVEN** una serie de meteo sin ningún valor en el rango
- **WHEN** se calcula la completitud mensual con rango fijo
- **THEN** aparece con 0 % en todos los meses

#### Scenario: Resultado por defecto
- **WHEN** se llama a `monthly_completeness` sin variables ni rango
- **THEN** el resultado es el de antes (solo MP, cada serie dentro de su tramo)

### Requirement: Huecos de meteo de más de 4 horas
La página Meteo SHALL listar los huecos de más de 4 horas por (estación, variable), con inicio, fin y horas, y un resumen por serie con cantidad, horas totales y hueco mayor. Un hueco de 4 horas o menos NO SHALL contarse. `target_gaps` SHALL aceptar `top=None` y un rango fijo, y separar las corridas de horas sin depender de la resolución del `datetime`.

#### Scenario: Cuatro y cinco horas
- **GIVEN** una serie con un hueco de 4 h y otro de 5 h
- **WHEN** se calculan los huecos de meteo
- **THEN** solo aparece el de 5 h, con su inicio, fin y 5 horas

#### Scenario: Borde del rango
- **GIVEN** una serie que empieza 10 h después del inicio del rango
- **WHEN** se calculan los huecos con el rango fijo
- **THEN** el borde inicial aparece como un hueco de 10 h

### Requirement: Estado completo por ventana
La página Meteo SHALL mostrar, por ventana (36 valid y el test), el porcentaje de horas con estado completo: la hora `t` es completa si cada serie elegida tiene valor en `t-23 … t`, con los huecos internos de hasta 4 h interpolados. Las series SHALL ser las de la matriz de meteo del DMDc (`ZonaFrame.meteo`). El denominador SHALL ser todas las horas del tramo; una hora fuera de los datos cuenta como incompleta. Se SHALL poder medir en la evaluación (valid o test) y en el train de cada ventana.

#### Scenario: Hueco de 5 horas
- **GIVEN** una serie con un hueco de 5 h dentro de una ventana
- **WHEN** se calcula el estado completo
- **THEN** quedan 28 horas sin estado completo

#### Scenario: Hueco de 4 horas
- **GIVEN** una serie con un hueco de 4 h dentro de una ventana
- **WHEN** se calcula el estado completo
- **THEN** no queda ninguna hora sin estado completo

#### Scenario: Conjunto de series
- **GIVEN** dos series con huecos en horas distintas
- **WHEN** se elige el conjunto de ambas
- **THEN** una hora es completa solo si lo es en las dos, y quitar una serie no baja el porcentaje

### Requirement: Estado completo con MP
La página Meteo SHALL ofrecer un check "Con MP (h)", con `h` en 48, 72 o 96, que combine la meteo elegida con la máscara de MP de la regla estricta de D28: la hora `t` es usable si las 6 series de MP tienen valor (interpolado ≤ 4 h) en `t-h+1 … t` y la fila `t` está observada en las 6 sin interpolar. Con el check, el porcentaje por ventana y el heatmap serie × ventana SHALL medir el estado del DMDc completo (meteo y MP). Sin el check, SHALL medir solo la meteo.

#### Scenario: Hora de MP interpolada
- **GIVEN** una hora `t` con la meteo completa, el estado de MP finito y una serie de MP interpolada en `t`
- **WHEN** se calcula el estado completo con MP
- **THEN** `t` no cuenta como completa

#### Scenario: Hueco de MP de 5 horas
- **GIVEN** un hueco de 5 h en una serie de MP y `h = 48`
- **WHEN** se calcula el estado completo con MP
- **THEN** quedan sin estado las 5 horas del hueco y las 47 siguientes

#### Scenario: Sin el check
- **GIVEN** una hora con la meteo completa y MP con un hueco de 5 h
- **WHEN** se calcula sin el check
- **THEN** la hora cuenta como completa

### Requirement: Selector de series
La página Meteo SHALL ofrecer un selector con `Todas`, `Sin Nielol|rhum` y `Elegir` (multiselección para quitar de a una serie), y el estado completo SHALL graficarse como barras por ventana (con línea de referencia en 60 %) y heatmap serie × ventana. Un conjunto vacío SHALL mostrar un aviso, no un error.

#### Scenario: Sin Nielol|rhum
- **WHEN** el operador elige `Sin Nielol|rhum`
- **THEN** el estado completo se calcula con las otras 8 series

#### Scenario: Conjunto vacío
- **WHEN** el operador quita todas las series
- **THEN** la página muestra un aviso y no lanza error

### Requirement: Con imputación
La página Meteo SHALL ofrecer un check "Con imputación" en Completitud mensual y otro, independiente, en Estado completo, apagados por defecto. En Completitud, el check SHALL calcular la completitud mensual con los valores imputados de `pres`, `temp`, `wspd` y `rhum` (`rain` y `glob` sin cambio). En Estado completo, SHALL medir el estado con los mismos selectores, el mismo check "Con MP (h)" y las mismas 9 series de la regla B, con la meteo imputada (y luego interpolada ≤ 4 h); el título SHALL indicar si es con o sin imputación. La imputación usa todo el historial para sus ajustes.

#### Scenario: Antes y después
- **GIVEN** series con un hueco de 10 h que la imputación rellena
- **WHEN** el operador activa "Con imputación" en Estado completo
- **THEN** el % de horas completas sube o queda igual, nunca baja, y sin el check coincide con el de antes

#### Scenario: Series del estado
- **WHEN** se activa el check
- **THEN** las series del estado siguen siendo las 9 de la regla B

#### Scenario: Completitud con imputación
- **WHEN** se activa "Con imputación" en Completitud
- **THEN** los meses con huecos de 5 h o más rellenados suben, y `rain` y `glob` no cambian

### Requirement: Calidad de la imputación
La página Meteo SHALL mostrar la tabla de error de la imputación en huecos artificiales (variable, método, largo, horas, cobertura, RMSE, MAE, sesgo y RMSE de la interpolación lineal en las mismas horas) con filtros por variable y por largo, y la tabla de ajustes de la vecina (vecina, horas, `r`, pendiente, intercepto, offset, si se usa). La página NO SHALL decidir qué series entran al estado.

#### Scenario: Tabla de error
- **WHEN** se abre la sección
- **THEN** la tabla muestra una fila por variable, método y largo, con los huecos de más de 48 h incluidos

#### Scenario: Filtros
- **WHEN** el operador elige una variable y un largo
- **THEN** la tabla muestra solo esas filas

### Requirement: Solo lectura y sin cambios al modelo
La página y sus cálculos SHALL leer `data/validated/` sin escribir ni modificar `train/`.

#### Scenario: Smoke
- **WHEN** corre el smoke test de páginas
- **THEN** Meteo renderiza sin error con el fixture y, si existe, con `data/validated/` real

