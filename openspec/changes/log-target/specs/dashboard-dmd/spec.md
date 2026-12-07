## ADDED Requirements

### Requirement: Las campañas con transformación no entran a las páginas DMD
`listar_dmd` SHALL excluir las campañas cuyo `zona/params.json` traiga `params.transformacion = "log1p"`, porque Σ SHAP + media = `y_pred` no vale con `expm1`. Sin ese archivo o sin ese campo NO SHALL filtrar. `listar` (Modelos) NO SHALL cambiar y las campañas log SHALL cargar ahí con la salida principal.

#### Scenario: Campaña log
- **WHEN** una campaña tiene `modos.parquet` y `params.transformacion = "log1p"`
- **THEN** `listar_dmd` no la incluye y `listar` sí

#### Scenario: Campaña sin transformación
- **WHEN** una campaña DMD no trae `transformacion`
- **THEN** `listar_dmd` la incluye como antes
