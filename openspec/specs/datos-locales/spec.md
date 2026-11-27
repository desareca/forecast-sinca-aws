# datos-locales Specification

## Purpose
TBD - created by archiving change dashboard-datos. Update Purpose after archive.
## Requirements
### Requirement: Copia local de datos validados y en cuarentena
`scripts/pull_data.py` SHALL copiar tal cual todo `validated/` y `quarantine/` (incluido `reason.json`) del origen (`--src`, por defecto `s3://sinca-data`) al destino (`--dest`, por defecto `data/`), sin tocar `raw/`. SHALL ser solo lectura sobre el origen y repetible: copiar de nuevo no cambia el resultado.

#### Scenario: Copia de las dos capas
- **WHEN** el origen tiene archivos en `raw/`, `validated/` y `quarantine/`
- **THEN** el destino tiene todos los de `validated/` y `quarantine/`, con el mismo contenido, y ninguno de `raw/`

#### Scenario: Repetir el pull
- **WHEN** se corre dos veces seguidas sobre el mismo origen
- **THEN** el destino queda idéntico, sin archivos duplicados ni faltantes

#### Scenario: Origen sin datos validados
- **WHEN** `validated/` está vacío en el origen
- **THEN** el script sale con exit 1 y no escribe `.pull.json`

### Requirement: Marca del pull
El script SHALL escribir `<dest>/.pull.json` con la hora del pull, el origen, el número de archivos y la última fecha validada por estación, e imprimir un resumen de una línea.

#### Scenario: Contenido de la marca
- **WHEN** termina un pull con datos hasta fechas distintas por estación
- **THEN** `.pull.json` trae `pulled_at`, `src`, `files` y `last_validated_date` con una fecha por cada estación
