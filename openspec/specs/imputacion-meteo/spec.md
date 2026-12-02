# imputacion-meteo Specification

## Purpose
TBD - created by archiving change explora-meteo. Update Purpose after archive.
## Requirements
### Requirement: Imputación de huecos de meteo
`features/imputacion.py` SHALL ofrecer `imputar_meteo`, que rellena los huecos internos (con valor observado a ambos lados) de `pres`, `temp`, `wspd` y `rhum` de cada estación y devuelve los valores, una máscara `imputado`, el método de cada hora imputada y la tabla de ajustes. Los huecos de 4 h o menos NO SHALL imputarse (los interpola `interpolate_gaps`). Los huecos de borde NO SHALL imputarse. Los métodos con vecina SHALL cubrir huecos de 5 a 720 h; el perfil y el punto de rocío, de 5 a 48 h; los más largos NO SHALL imputarse. MP, `rain` y `glob` NO SHALL imputarse, ningún valor observado SHALL cambiar y un valor imputado NO SHALL usarse como dato para imputar otro (salvo como borde del perfil de `temp`). El módulo NO SHALL importar `train/` ni `dashboard/`.

#### Scenario: Largos máximos
- **GIVEN** huecos de 4, 5, 48, 49, 720 y 721 h en una serie con vecina observada y en otra sin vecina
- **WHEN** se imputa
- **THEN** con vecina se imputan los de 5, 48, 49 y 720 h y no los de 4 ni 721 h; sin vecina solo los de 5 y 48 h (por perfil, donde el método lo permita)

#### Scenario: Valores observados y otras columnas
- **GIVEN** un `ancho` con MP, `rain`, `glob` y las 4 variables con huecos
- **WHEN** se imputa
- **THEN** MP, `rain` y `glob` salen iguales, ningún valor observado cambia y `imputado` es verdadero exactamente en las horas que antes eran NaN y ahora tienen valor

#### Scenario: Hueco de borde
- **GIVEN** una serie que termina con 10 h de NaN
- **WHEN** se imputa
- **THEN** esas horas siguen en NaN

### Requirement: Reglas por variable
`pres` SHALL imputarse solo con la estación vecina y un offset fijo (media de la diferencia en el rango de ajuste). `temp` SHALL imputarse con regresión lineal con la vecina y, en las horas en que la vecina falta, con el perfil horario de los 7 días previos ajustado a los bordes (desvío lineal entre los desvíos de ambos bordes). `wspd` SHALL imputarse con el perfil horario de los 7 días previos y con la vecina (regresión) solo si la correlación con ella es ≥ 0,7 en el rango de ajuste. `rhum` SHALL imputarse interpolando el punto de rocío y recalculando la humedad con la `temp` observada de cada hora, acotada a 0–100, y solo en las horas con `temp` observada. El perfil SHALL usar solo valores observados y exigir al menos 3 días con dato en cada hora.

#### Scenario: Presión con vecina
- **GIVEN** `pres` de una estación igual a la vecina menos 3 hPa y un hueco de 10 h
- **WHEN** se imputa
- **THEN** el valor imputado es el de la vecina menos 3 en cada hora; si la vecina falta en una hora, esa hora queda sin imputar

#### Scenario: Temperatura con regresión
- **GIVEN** `temp` = 2·vecina + 1 y un hueco de 12 h
- **WHEN** se imputa
- **THEN** el valor imputado coincide con la recta

#### Scenario: Temperatura sin vecina
- **GIVEN** un ciclo diario con un corrimiento de nivel en el hueco y sin vecina
- **WHEN** se imputa
- **THEN** el perfil ajustado a los bordes recupera la serie con error cercano a 0

#### Scenario: Viento
- **GIVEN** una vecina con `r` < 0,7 y otra con `r` ≥ 0,7
- **WHEN** se imputa `wspd`
- **THEN** con la primera se usa el perfil y con la segunda la vecina

#### Scenario: Humedad
- **GIVEN** `Td` constante, `temp` observada y un hueco de `rhum` de 10 h
- **WHEN** se imputa
- **THEN** `rhum` se recupera; si en una hora falta la `temp` observada, esa hora queda NaN

### Requirement: Rango de ajuste
`imputar_meteo` SHALL aceptar `fit = (ini, fin)` y usar solo las horas de ese rango para ajustar la vecina, el offset, la regresión y la correlación; con `fit = None` SHALL usar todo el historial. El perfil y el ajuste de bordes NO SHALL depender de `fit` ni usar datos posteriores al hueco, salvo el valor del borde derecho.

#### Scenario: Datos fuera del rango
- **GIVEN** `fit` limitado a un rango
- **WHEN** se cambian valores fuera del rango
- **THEN** los ajustes (offset, pendiente, intercepto, `r`) no cambian

### Requirement: Calidad en huecos artificiales
`dashboard/calc/meteo_imputacion.py` SHALL medir el error de cada método borrando tramos observados y rellenándolos: huecos de 5–12, 13–24, 25–48, 49–168 y 169–720 h, con semilla fija, en rondas donde los huecos de una serie quedan a 8 días o más entre sí, los de series distintas no se solapan y no se borra más de 10 % de las horas observadas de una serie. La tabla SHALL dar, por variable, método y largo (más un total), el número de horas imputadas, la cobertura, RMSE, MAE y sesgo, y el RMSE de la interpolación lineal en las mismas horas. Un método que no cubre un tramo SHALL salir con `n = 0`. MP nunca se evalúa.

#### Scenario: Reproducible
- **WHEN** se generan los huecos artificiales dos veces con la misma semilla
- **THEN** son idénticos y cumplen las restricciones

#### Scenario: Imputación perfecta
- **GIVEN** una serie que un método reproduce exactamente
- **WHEN** se evalúa
- **THEN** su RMSE, MAE y sesgo son 0

#### Scenario: Hueco largo sin perfil
- **WHEN** se evalúa el perfil en el tramo 49–168 h
- **THEN** la fila sale con `n = 0` y sin errores

### Requirement: Modo causal
`imputar_meteo` SHALL aceptar `causal` (apagado por defecto). Con `causal` apagado el comportamiento SHALL ser el de hoy. Con `causal` encendido y el método `vecina`, SHALL imputar cada hora faltante de la serie que tenga una vecina elegida con dato observado en esa hora, sin exigir que el hueco cierre ni que tenga borde a ambos lados (también el hueco abierto al final y el inicial) y sin largo mínimo, hasta 720 h (`max_horas_vecina`) contadas desde la primera hora del hueco hasta la hora imputada; las horas siguientes del mismo hueco SHALL quedar sin imputar. El inicio del hueco SHALL ser la primera hora faltante de la serie observada (sin contar lo imputado). El valor y la disponibilidad de la hora `t` NO SHALL depender de datos posteriores a `t`, y MP, `rain`, `glob` y los valores observados NO SHALL cambiar.

#### Scenario: Apagado
- **WHEN** se imputa con `causal` apagado
- **THEN** el resultado es idéntico al anterior (huecos internos de 5 a 720 h)

#### Scenario: Hueco corto y abierto
- **GIVEN** un hueco de 2 h y una serie que termina con 10 h faltantes, con la vecina observada
- **WHEN** se imputa con `causal`
- **THEN** las 2 h y las 10 h finales se imputan

#### Scenario: Hueco inicial
- **GIVEN** una serie que empieza con 20 h faltantes y la vecina observada
- **WHEN** se imputa con `causal`
- **THEN** esas 20 h se imputan

#### Scenario: Tope contado desde el inicio
- **GIVEN** un hueco de 800 h con la vecina observada
- **WHEN** se imputa con `causal`
- **THEN** se imputan las primeras 720 h y las 80 siguientes quedan sin imputar

#### Scenario: Truncar no cambia el pasado
- **WHEN** se imputa una serie completa y la misma serie cortada en `t`, con el mismo `fit`
- **THEN** valores y marcas `imputado` coinciden hasta `t`

