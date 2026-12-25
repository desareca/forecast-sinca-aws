## MODIFIED Requirements

### Requirement: Selector y filtros de DMD

La barra lateral de Dinámica SHALL ofrecer una sola campaña a la vez, tomada de los modelos visibles del dashboard (lista de `config/dashboard-modelos.json`; Dinámica no ofrece selector de calibración) que tengan `zona/modos.parquet`, `zona/hp_modos.parquet` o, en los `rl-ae-*`, `zona/operadores.npz`. `@x5` SHALL ser una entrada propia: la misma campaña con el combo `x5_sigmoide`. NO SHALL omitir campañas por sus entradas: las campañas con meteo, con calendario, sin entradas y las de 009 SHALL aparecer. `entradas`, `h` y `dim_estado` SHALL leerse de `zona/params.json`; sin `entradas` la campaña se trata como 009 (`dim_estado` = 6·h) y con el archivo ausente o ilegible SHALL mantenerse. La misma regla SHALL aplicar a Diagnóstico → DMD (con `zona/operadores.npz`). SHALL ofrecer la banda (diario, semidiario, lento) y el modo de esa banda (defecto 1). SHALL ofrecer familia y semilla solo si `modos.parquet` trae más de un valor. Con `hp_modos.parquet` NO SHALL ofrecer familia y SÍ semilla, corte y momento, estos dos últimos solo si traen más de un valor; Espectro y Estabilidad SHALL abrir en el corte final (el mayor) y su momento, no en `Corte 0 / inicio`. Con `operadores.npz` de AE NO SHALL ofrecer familia, corte ni momento y SÍ semilla. Espectro SHALL ofrecer además la ventana. Las claves SHALL ser fijas para que persistan entre páginas y distintas entre DMD y Koopman HP. Sin campañas aplicables SHALL mostrar un aviso. Solo lectura.

#### Scenario: Campaña sin modos
- **GIVEN** una campaña LightGBM sin `zona/modos.parquet` ni `zona/hp_modos.parquet`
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
- **WHEN** se arma el selector de Dinámica o el de Diagnóstico → DMD
- **THEN** aparece, con sus `entradas`, `h` y `dim_estado` de `params.json`

#### Scenario: Solo calendario o sin entradas
- **GIVEN** una campaña con `entradas = ["calendario"]` o `entradas = []`
- **WHEN** se arma el selector
- **THEN** aparece

#### Scenario: Campaña de 009
- **GIVEN** una campaña cuyo `zona/params.json` no trae `entradas`
- **WHEN** se arma el selector
- **THEN** aparece, con `entradas` vacías y `dim_estado` = 6·h

#### Scenario: Params ilegible
- **GIVEN** una campaña con `zona/params.json` ilegible
- **WHEN** se arma el selector
- **THEN** aparece y se trata como sin entradas

#### Scenario: Koopman HP con tres semillas
- **GIVEN** una campaña `koopman_hp` con `hp_modos.parquet` de 3 semillas y dos cortes
- **WHEN** se arma el selector de Espectro
- **THEN** se ofrecen semilla, corte y momento, y no se ofrece familia

#### Scenario: Corte único
- **GIVEN** un `hp_modos.parquet` con un solo corte
- **WHEN** se arma el selector
- **THEN** no se ofrece el filtro de corte

#### Scenario: Apertura en el corte final
- **GIVEN** un `hp_modos.parquet` con cortes 0, 10, 20 y 30
- **WHEN** se abre Espectro o Estabilidad por primera vez
- **THEN** el corte elegido es 30 y su momento es `30`

#### Scenario: Koopman `@x5`
- **GIVEN** `rl-khp-ridge@x5`
- **WHEN** se arma el selector de Espectro
- **THEN** los modos son los del combo `x5_sigmoide` y no se ofrece elegir combo

### Requirement: Cobertura de las páginas DMD

Las páginas de Dinámica SHALL ofrecer todo modelo visible que tenga la fuente de la página, sin excluir por transformación: Resumen, Energía y Familias piden `zona/modos.parquet` (solo DMD/DMDc); Espectro y Estabilidad aceptan `zona/modos.parquet`, `zona/hp_modos.parquet` o `zona/operadores.npz` (los autovalores de la `A` de AE); Linealidad acepta `zona/hp_linealidad.parquet` o, para las DMD/DMDc, `data/comparacion/rho-dmd-offline.parquet`. Diagnóstico → DMD SHALL ofrecer las que tengan además `zona/operadores.npz` y no sean log1p. Las campañas fuera de cada una SHALL listarse con su motivo (`sin modos DMD: modelo <x>`, `sin modos Koopman HP: modelo <x>`, `sin hp_linealidad: modelo <x>`, `log1p: Σ SHAP + media ≠ y_pred (expm1)`, `sin operadores`). Una campaña log1p SHALL mostrar en las páginas de Dinámica un aviso de que sus modos y operadores están en espacio log1p y no se comparan con los de su homóloga. Energía y Familias SHALL avisar que Koopman HP no trae peso por serie ni Φ.

#### Scenario: Campaña log en las páginas de Dinámica
- **GIVEN** una campaña con `modos.parquet` y `params.transformacion = "log1p"`
- **WHEN** se arma el selector de Resumen, Espectro, Estabilidad, Familias y Energía
- **THEN** aparece, con el aviso del espacio log1p

#### Scenario: Campaña log en Diagnóstico → DMD
- **GIVEN** la misma campaña
- **WHEN** se arma el selector de Diagnóstico → DMD
- **THEN** no aparece y su motivo es `log1p: Σ SHAP + media ≠ y_pred (expm1)`

#### Scenario: AE en Espectro
- **GIVEN** `rl-ae-mlp` con `operadores.npz`
- **WHEN** se abre Espectro
- **THEN** aparece y muestra los autovalores de su `A`

#### Scenario: AE en Energía
- **GIVEN** `rl-ae-mlp`
- **WHEN** se abre Energía
- **THEN** figura fuera con `sin modos DMD: modelo ae_dmd`

#### Scenario: Koopman en Energía
- **GIVEN** una campaña `koopman_hp`
- **WHEN** se abre Energía
- **THEN** figura fuera con su motivo y el aviso de que no trae peso por serie
