## MODIFIED Requirements

### Requirement: Selector de campañas

La barra lateral de Modelos SHALL ofrecer un multiselect con las carpetas de `data/training/` que tengan `metricas.parquet` y `resumen.json`, excluyendo las campañas descartadas (campaña o algún run, D24) y las de estado `FALLIDA`. El estado SHALL leerse de `resumen.json` o, si falta, derivarse de `corridas`. La lectura SHALL aceptar `resumen.json` doble codificado. Por defecto SHALL preseleccionar `persistencia-20261127-2352`, `lightgbm-a-20261128-1127` y `lightgbm-b-20261128-1128` si existen. La selección SHALL persistir entre las páginas de Modelos. SHALL ofrecer un filtro `Calibrados` con tres opciones: `Sí` (por defecto, todas), `No` (sin las calibradas) y `Solo` (solo las calibradas), que SHALL aplicarse a las campañas visibles de la sección y persistir entre páginas. Una campaña SHALL contarse como calibrada si es una base con `params.calibracion` sin `control`, o si es `<campaña>@v241`; los controles y alternas NO SHALL contarse como calibradas.

#### Scenario: Campaña descartada
- **GIVEN** una campaña con `descartes.json` que la descarta
- **WHEN** se arma el selector
- **THEN** no aparece

#### Scenario: Sin resumen
- **GIVEN** una carpeta con `metricas.parquet` pero sin `resumen.json`
- **WHEN** se arma el selector
- **THEN** no aparece

#### Scenario: Estado derivado
- **GIVEN** un `resumen.json` sin `estado` y con una corrida `FAILED` y las demás `SUCCEEDED`
- **WHEN** se lee el estado
- **THEN** es `PARCIAL`

#### Scenario: Doble codificado
- **GIVEN** un `resumen.json` que es un string JSON con el documento dentro
- **WHEN** se lee
- **THEN** se obtienen las corridas igual que en un `resumen.json` normal

#### Scenario: Filtro Solo
- **GIVEN** el filtro `Calibrados` en `Solo` y una selección con `cal-khp-rid-c`, su `@v241` y persistencia
- **WHEN** se arma el multiselect
- **THEN** solo aparecen las calibradas

#### Scenario: Filtro No
- **GIVEN** el filtro `Calibrados` en `No`
- **WHEN** se arma el multiselect
- **THEN** las calibradas no aparecen y el resto sí

### Requirement: Descriptivo de campañas y grupos

Cada opción del selector de campañas de Modelos, Dinámica y AE SHALL mostrar el nombre sin el sufijo `-AAAAMMDD-HHMM` y un descriptivo (modelo, entradas y variante) leído de `campaign.json` y `zona/params.json`; el valor de la opción SHALL seguir siendo el nombre completo. El descriptivo SHALL agregar `calibrada V0` con `params.calibracion.modo = "final"`, `calibrada por época` con `"epoca"`, y `control` con `params.calibracion.control = true`; `@v241` SHALL agregar `V2+V4+V1`; `@bc` de una campaña calibrada SHALL agregar `sin calibrar`, y el `@bc` de las demás, `corrección σ²/2`. Cada grupo SHALL mostrar la fecha y el descriptivo de las familias que contiene con su cantidad. NO SHALL haber un mapa manual de fechas. Un campo ausente o desconocido SHALL omitir esa parte, sin error.

#### Scenario: Campaña AE con búsqueda GEC
- **GIVEN** `campaign.json` con `modelo = "ae_dmd"`, `encoder = "mlp"`, `beta = 0.5`, `entradas = ["meteo"]` y `busqueda = "gec"`
- **WHEN** se arma la opción del selector
- **THEN** muestra `AE MLP · β 0,5 · meteo · búsqueda GEC` junto al nombre

#### Scenario: Grupo con dos changes
- **GIVEN** el grupo `2026-12-07` con 4 campañas `ae-dmd-gec` y 3 con `log1p`
- **WHEN** se arma el selector de grupos
- **THEN** la opción muestra la fecha y las dos familias con 4 y 3

#### Scenario: Sin campaign.json
- **GIVEN** una carpeta sin `campaign.json`
- **WHEN** se arma su opción
- **THEN** se muestra solo el nombre

#### Scenario: Calibrada V0
- **GIVEN** `cal-dmdc` con `params.calibracion = {"modo": "final"}`
- **WHEN** se arma su opción
- **THEN** el descriptivo termina en `calibrada V0`

#### Scenario: Variante V2+V4+V1
- **GIVEN** `cal-khp-rid-c@v241`
- **WHEN** se arma su opción
- **THEN** el descriptivo termina en `calibrada V0 · V2+V4+V1`

#### Scenario: Alternativa sin calibrar
- **GIVEN** `cal-ae-b0@bc`
- **WHEN** se arma su opción
- **THEN** el descriptivo termina en `sin calibrar` y no en `corrección σ²/2`

### Requirement: Cobertura con motivo

Cada sección (Modelos, Dinámica, Diagnóstico → DMD, AE) SHALL tener una regla de pertenencia y SHALL repartir toda campaña no descartada y no `FALLIDA` entre las incluidas y las excluidas. Las excluidas SHALL listarse en la barra lateral, en un expander "Fuera de esta sección", con el motivo en una línea. Las campañas descartadas (D24) NO SHALL listarse. En Modelos NO SHALL excluirse ninguna campaña por `modelo = "koopman_hp"` ni por `fase = "busqueda"`; SHALL excluirse con motivo las campañas `*-ctl` y las alternas `@bc` de las campañas calibradas.

#### Scenario: Partición completa
- **GIVEN** un conjunto de campañas de todos los modelos
- **WHEN** se calcula la cobertura de cada sección
- **THEN** incluidas + excluidas = las campañas no descartadas y no `FALLIDA`, sin repetidas

#### Scenario: Motivo visible
- **GIVEN** una campaña LightGBM y la sección Dinámica
- **WHEN** se abre una página de Dinámica
- **THEN** el expander lista la campaña con `sin modos DMD: modelo lightgbm_b`

#### Scenario: Koopman de búsqueda
- **GIVEN** `khp-mlp-lc` (`koopman_hp`, `fase = busqueda`)
- **WHEN** se arma el selector de Modelos
- **THEN** aparece

#### Scenario: Control
- **GIVEN** `calep-khp-lc-ctl`
- **WHEN** se arma el selector de Modelos
- **THEN** no aparece y su motivo es `control de calibración`

### Requirement: Variantes `@bc` como campañas

El selector de Modelos SHALL ofrecer `<campaña>@bc` para toda campaña con `predictions_bc.parquet` y `metrics_bc.json` en todos sus runs, salvo que la campaña esté calibrada, en cuyo caso queda solo en Calibración. El estado SHALL ser el de la campaña base. Todas las páginas de Modelos con predicciones o tabla SHALL aceptarlas, en horas comunes y en todas. En "todas" las métricas SHALL calcularse con las predicciones alternas, no con `metricas.parquet`. Una campaña sin esas salidas NO SHALL ofrecer la variante.

#### Scenario: Campaña log
- **GIVEN** una campaña con `predictions_bc.parquet` y `metrics_bc.json` en sus 6 runs
- **WHEN** se arma el selector
- **THEN** aparecen la campaña y `<campaña>@bc`

#### Scenario: Sin salida alterna
- **GIVEN** una campaña sin `predictions_bc.parquet`
- **WHEN** se arma el selector
- **THEN** no aparece `@bc`

#### Scenario: @bc sola en todas las horas
- **WHEN** se elige solo `<campaña>@bc` con base "todas"
- **THEN** la tabla se calcula con sus predicciones alternas y no falla por falta de `metricas.parquet`

#### Scenario: Alterna de una calibrada
- **GIVEN** `cal-ae-b0` con `predictions_bc.parquet` y `metrics_bc.json`
- **WHEN** se arma el selector de Modelos
- **THEN** `cal-ae-b0@bc` no aparece y figura fuera con motivo

## ADDED Requirements

### Requirement: Variante `@v241` como campaña

El selector de Modelos SHALL ofrecer `<campaña>@v241` para toda campaña con `predictions_v241.parquet` en todos sus runs. El estado SHALL ser el de la campaña base y NO SHALL exigir `metricas.parquet` ni `resumen.json` propios. Todas las páginas de Modelos SHALL aceptarla, en horas comunes y en todas, calculando las métricas con sus predicciones. La clave de caché SHALL incluir el `mtime` de `predictions_v241.parquet`.

#### Scenario: Campaña del Grupo 1
- **GIVEN** `cal-khp-lc` con `predictions_v241.parquet` en sus 6 runs
- **WHEN** se arma el selector
- **THEN** aparecen `cal-khp-lc` y `cal-khp-lc@v241`

#### Scenario: Sin la variante
- **GIVEN** una campaña sin `predictions_v241.parquet`
- **WHEN** se arma el selector
- **THEN** no aparece su `@v241`

### Requirement: Nota de campañas Koopman de búsqueda

Las páginas de Modelos SHALL mostrar una nota cuando la selección incluya una campaña `koopman_hp` con `fase = busqueda`: "Koopman de búsqueda: valid de 12 ventanas, usado para elegir la configuración; comparar sobre todo en test".

#### Scenario: Selección con búsqueda
- **GIVEN** una selección con `khp-mlp-lc`
- **WHEN** se abre Resumen, Ventanas, Test, Época o Episodios
- **THEN** aparece la nota

#### Scenario: Sin búsqueda
- **GIVEN** una selección solo con persistencia
- **WHEN** se abre Resumen
- **THEN** no aparece la nota

### Requirement: Nota de AE calibrada por ensamble

Las páginas de Modelos SHALL mostrar la nota `AE · V2+V4+V1 ajustado sobre el promedio de semillas (no por semilla)` cuando la selección incluya `cal-ae-b0@v241`.

#### Scenario: Selección con AE V2+V4+V1
- **GIVEN** una selección con `cal-ae-b0@v241`
- **WHEN** se abre Resumen, Ventanas, Test, Época o Episodios
- **THEN** aparece la nota del ajuste sobre el promedio de semillas

#### Scenario: Sin AE V2+V4+V1
- **GIVEN** una selección sin `cal-ae-b0@v241`
- **WHEN** se abre Resumen
- **THEN** la nota no aparece
