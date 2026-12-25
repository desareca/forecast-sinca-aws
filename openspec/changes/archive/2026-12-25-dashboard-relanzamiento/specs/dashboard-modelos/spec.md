## MODIFIED Requirements

### Requirement: Cobertura con motivo

Cada sección (Modelos, Dinámica, Diagnóstico → DMD, AE) SHALL tener una regla de pertenencia y SHALL repartir cada modelo visible entre los incluidos y los excluidos. Los excluidos SHALL listarse en la barra lateral, en un expander "Fuera de esta sección", con el motivo en una línea. Los modelos ocultos y las campañas descartadas (D24) NO SHALL listarse. En Modelos NO SHALL excluirse ningún modelo visible: no hay regla P5, ni exclusión de `*-ctl` ni de `@bc`.

#### Scenario: Partición completa
- **GIVEN** los 20 modelos visibles
- **WHEN** se calcula la cobertura de cada sección
- **THEN** incluidos + excluidos = 20, sin repetidos

#### Scenario: Motivo visible
- **GIVEN** `lightgbm-a` y la sección Dinámica
- **WHEN** se abre una página de Dinámica
- **THEN** el expander lista el modelo con `sin modos DMD: modelo lightgbm_a`

#### Scenario: Oculto
- **GIVEN** `cal-khp-lc` fuera de la lista de visibles
- **WHEN** se abre cualquier sección
- **THEN** no aparece ni figura en "Fuera de esta sección"

### Requirement: Descriptivo de campañas y grupos

Cada opción de los selectores de Modelos, Dinámica y AE SHALL mostrar el nombre del modelo sin el sufijo `-AAAAMMDD-HHMM`, `@x5` si corresponde, y un descriptivo (modelo, entradas y variante) leído de `campaign.json` y `zona/params.json`; el valor interno SHALL seguir siendo la campaña con su sufijo de alterna. Los grupos SHALL ser las familias (`AE`, `Koopman`, `DMD`, `DMDc`, `Referencias`, según `campaign.json.modelo`), sin fecha ni calibración. La calibración elegida (`sin calibrar`, `V0` o `V2+V4+V1`) SHALL ir en la etiqueta de cada modelo con selector, en las tablas y los gráficos de Modelos y Calibración (`<nombre>[@x5] · <calibración>`); los modelos sin selector llevan solo el nombre. NO SHALL haber un mapa manual de fechas. Un campo ausente o desconocido SHALL omitir esa parte, sin error.

#### Scenario: Modelo con calibración
- **GIVEN** `rl-ae-mlp` con el selector en V0
- **WHEN** se arma su etiqueta
- **THEN** muestra `rl-ae-mlp · V0` junto al descriptivo

#### Scenario: Etiqueta en tablas y gráficos
- **GIVEN** `rl-khp-modal` en V2+V4+V1
- **WHEN** aparece en una tabla o en la leyenda de un gráfico
- **THEN** se llama `rl-khp-modal · V2+V4+V1`

#### Scenario: Grupos por familia
- **GIVEN** los 20 modelos visibles
- **WHEN** se arma el selector de grupos
- **THEN** hay cinco grupos sin fecha: `AE` (3), `Koopman` (4), `DMD` (2), `DMDc` (8) y `Referencias` (3)

#### Scenario: Sin campaign.json
- **GIVEN** una carpeta sin `campaign.json`
- **WHEN** se arma su opción
- **THEN** se muestra solo el nombre

### Requirement: Ventanas

Ventanas SHALL graficar, por modelo, una línea sobre las 36 ventanas valid con la banda GEC, filtrable por serie (o promedio) y por métrica, y una tabla con las 5 ventanas de mayor error (en sesgo, por valor absoluto). Las líneas SHALL ir unidas aunque falten ventanas (`connectgaps`), sin dejar solo puntos.

#### Scenario: Mayor error
- **GIVEN** una serie con errores conocidos por ventana
- **WHEN** se piden las 5 de mayor error
- **THEN** salen ordenadas de mayor a menor

#### Scenario: Ventana faltante
- **GIVEN** un modelo sin la ventana 2023-01 (sin filas de valid, D49)
- **WHEN** se grafica
- **THEN** la línea une la ventana anterior con la siguiente

## REMOVED Requirements

### Requirement: Selector de campañas
**Reason**: reemplazado por el selector de modelos visibles de `dashboard-relanzamiento` (sin filtro `Calibrados` ni preselección del baseline por carpeta).
**Migration**: ver los requisitos `Lista de modelos visibles` y `Selector de calibración` de `dashboard-relanzamiento`.

### Requirement: Variantes `@bc` como campañas
**Reason**: `@bc` ya no se muestra (la corrección de sesgo de `dmda-meteo-log` queda fuera).
**Migration**: ninguna.

### Requirement: Variante `@v241` como campaña
**Reason**: las alternas (`@v0`, `@v241`, `@x5`, `@x5v0`, `@x5v241`) se eligen con el selector de calibración, no como campañas aparte.
**Migration**: ver `Selector de calibración` de `dashboard-relanzamiento`.

### Requirement: Nota de campañas Koopman de búsqueda
**Reason**: las campañas de búsqueda salen del dashboard.
**Migration**: ninguna.

### Requirement: Nota de AE calibrada por ensamble
**Reason**: `cal-ae-b0` sale del dashboard.
**Migration**: ninguna.
