## MODIFIED Requirements

### Requirement: Selector y filtros de DMD
La barra lateral de DMD SHALL ofrecer una sola campaña a la vez, tomada de las carpetas de `data/training/` que cumplan las reglas de D26 (`metricas.parquet` y `resumen.json`, sin descartes ni estado `FALLIDA`) y además tengan `zona/modos.parquet`. SHALL omitir las campañas cuyo `zona/params.json` declare `meteo` en `entradas`: el dashboard DMD asume un estado de 6 series × h. Una campaña sin `entradas`, sin `zona/params.json` o con el archivo ilegible SHALL mantenerse. La misma regla SHALL aplicar a Diagnóstico → DMD. SHALL ofrecer la banda (diario, semidiario, lento) y el modo de esa banda (defecto 1). SHALL ofrecer familia y semilla solo si `modos.parquet` trae más de un valor. Espectro SHALL ofrecer además la ventana (las 37). Las claves SHALL ser fijas para que persistan entre páginas. Sin campañas aplicables SHALL mostrar un aviso. Solo lectura.

#### Scenario: Campaña sin modos
- **GIVEN** una campaña LightGBM sin `zona/modos.parquet`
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
- **WHEN** se arma el selector de DMD o el de Diagnóstico → DMD
- **THEN** no aparece, y sí aparece en las páginas de Modelos

#### Scenario: Solo calendario o sin entradas
- **GIVEN** una campaña con `entradas = ["calendario"]` o `entradas = []`
- **WHEN** se arma el selector
- **THEN** aparece

#### Scenario: Campaña de 009
- **GIVEN** una campaña cuyo `zona/params.json` no trae `entradas`
- **WHEN** se arma el selector
- **THEN** aparece
