## ADDED Requirements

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
