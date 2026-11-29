## MODIFIED Requirements

### Requirement: Diagnóstico
Diagnóstico SHALL tener dos pestañas: LightGBM y DMD. LightGBM SHALL conservar sin cambios su comportamiento: listar solo las campañas con `diagnostico.json` y mostrar cada bloque solo si el json lo trae (importancia de variables en % por serie con campañas lado a lado, features excluidas con su cobertura y la tabla de configuraciones ordenada por puntaje con la elegida marcada, filtrable por serie). DMD SHALL listar solo las campañas con `zona/operadores.npz` y mostrar la importancia por SHAP lineal (requirement `Importancia DMD` de `dashboard-fase4`). Una pestaña sin campañas aplicables SHALL avisarlo sin error.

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
