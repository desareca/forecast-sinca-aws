## MODIFIED Requirements

### Requirement: Diagnóstico

Diagnóstico SHALL tener tres pestañas: LightGBM, DMD y Redes. LightGBM SHALL conservar sin cambios su comportamiento: listar solo las campañas con `diagnostico.json` y mostrar cada bloque solo si el json lo trae (importancia de variables en % por serie con campañas lado a lado, features excluidas con su cobertura y la tabla de configuraciones ordenada por puntaje con la elegida marcada, filtrable por serie). DMD SHALL listar solo las campañas DMD/DMDc con `zona/operadores.npz` y mostrar la importancia por SHAP lineal (requirement `Importancia DMD` de `dashboard-dmd`). Redes SHALL listar los modelos `rl-khp-*` (con `@x5`) y `rl-ae-*` visibles y mostrar su atribución por gradientes integrados (requirement `Diagnóstico › Redes` de `diagnostico-redes`). Una pestaña sin campañas aplicables SHALL avisarlo sin error.

#### Scenario: Persistencia
- **GIVEN** la persistencia seleccionada sin `diagnostico.json`
- **WHEN** se abre la pestaña LightGBM
- **THEN** no aparece en la página y no hay error

#### Scenario: Importancia en porcentaje
- **GIVEN** una importancia cruda de 3 variables con 50, 30 y 20
- **WHEN** se normaliza
- **THEN** suman 100 % por serie

#### Scenario: Pestaña DMD
- **GIVEN** una campaña DMD con `zona/operadores.npz`
- **WHEN** se abre la pestaña DMD
- **THEN** muestra su importancia SHAP y la pestaña LightGBM no cambia

#### Scenario: Sin campañas DMD
- **GIVEN** solo campañas LightGBM seleccionadas
- **WHEN** se abre la pestaña DMD
- **THEN** avisa que no hay campañas DMD y no lanza excepción

#### Scenario: Pestaña Redes
- **GIVEN** `rl-khp-ridge@x5` seleccionado
- **WHEN** se abre la pestaña Redes
- **THEN** muestra su atribución desde el precálculo y las otras dos pestañas no cambian
